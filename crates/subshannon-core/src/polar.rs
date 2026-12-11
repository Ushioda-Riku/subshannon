/// Fixed-Point i16 Polar Source Coding (Slepian-Wolf Syndrome) + SCL List Decoder.
/// Supports N = 256, 512, 1024 bits, zero floating-point in decode loop, 100% deterministic.

use crate::orbgrand::crc32c;

pub const LLR_MAX: i16 = 1024;

/// Natural-order Arikan butterfly transform u = x * F^{\otimes n} (involution: G_N^{-1} = G_N).
pub fn polar_transform_bits(bits: &mut [u8]) {
    let n = bits.len();
    debug_assert!(n.is_power_of_two());
    let mut step = 1usize;
    while step < n {
        let stride = step << 1;
        let mut base = 0usize;
        while base < n {
            for j in 0..step {
                bits[base + j] ^= bits[base + j + step];
            }
            base += stride;
        }
        step = stride;
    }
}

/// Beta-expansion reliability order (beta = 2^{1/4} ≈ 1.189207115).
/// Returns indices sorted by ASCENDING reliability (highest conditional entropy first -> syndrome set F).
pub fn polar_syndrome_order(n: usize) -> Vec<usize> {
    let stages = n.trailing_zeros() as usize;
    let beta: f64 = 2.0f64.powf(0.25);
    let mut scores: Vec<(usize, u64)> = (0..n)
        .map(|i| {
            let mut w = 0.0f64;
            for k in 0..stages {
                if ((i >> k) & 1) != 0 {
                    w += beta.powi(k as i32);
                }
            }
            // Fixed integer scaling for deterministic tie-breaking
            (i, (w * 1_000_000.0).round() as u64)
        })
        .collect();
    scores.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    scores.into_iter().map(|(i, _)| i).collect()
}

/// Encode source block `x_bytes` (length N/8) into `m_bits` Slepian-Wolf syndrome bits.
pub fn polar_encode_syndrome(x_bytes: &[u8], m_bits: usize) -> (Vec<u8>, u32) {
    let n = x_bytes.len() * 8;
    debug_assert!(n.is_power_of_two());
    let mut u = vec![0u8; n];
    for i in 0..n {
        u[i] = (x_bytes[i >> 3] >> (i & 7)) & 1;
    }
    polar_transform_bits(&mut u);
    let order = polar_syndrome_order(n);
    let m = m_bits.min(n);
    let mut syn_bytes = vec![0u8; m.div_ceil(8)];
    for k in 0..m {
        if u[order[k]] != 0 {
            syn_bytes[k >> 3] |= 1u8 << (k & 7);
        }
    }
    (syn_bytes, crc32c(x_bytes))
}

#[inline(always)]
fn f_i16(a: i16, b: i16) -> i16 {
    let aa = a.wrapping_abs();
    let ab = b.wrapping_abs();
    let mn = if aa < ab { aa } else { ab };
    let sign = (a ^ b) >> 15;
    (mn ^ sign).wrapping_sub(sign)
}

#[inline(always)]
fn g_i16(a: i16, b: i16, u: u8) -> i16 {
    let s = if u == 0 { b + a } else { b - a };
    s.clamp(-LLR_MAX, LLR_MAX)
}

#[inline(always)]
fn pm_update(pm: u32, llr: i16, u: u8) -> u32 {
    let hard = u8::from(llr < 0);
    if hard != u {
        pm + (llr.unsigned_abs() as u32)
    } else {
        pm
    }
}

/// Recursive fixed-point i16 SCL decoder returning CRC-verified exact block if present in list of size `list_size`.
pub fn polar_decode_scl(
    initial_llrs: &[i16],
    syn_bytes: &[u8],
    m_bits: usize,
    expected_crc: u32,
    list_size: usize,
) -> Option<Vec<u8>> {
    let n = initial_llrs.len();
    debug_assert!(n.is_power_of_two());
    let order = polar_syndrome_order(n);
    let m = m_bits.min(n);

    let mut is_syn = vec![false; n];
    let mut syn_val = vec![0u8; n];
    for k in 0..m {
        let idx = order[k];
        is_syn[idx] = true;
        syn_val[idx] = (syn_bytes[k >> 3] >> (k & 7)) & 1;
    }

    // Clean, bug-free stack-per-path SCL implementation (exact fork tracking across all levels)
    #[derive(Clone)]
    struct FullPath {
        pm: u32,
        u: Vec<u8>,
        llr_stack: Vec<Vec<i16>>,
        beta_left_stack: Vec<Vec<u8>>,
    }

    fn scl_step(
        paths: &mut Vec<FullPath>,
        is_syn: &[bool],
        syn_val: &[u8],
        offset: usize,
        len: usize,
        list_size: usize,
    ) -> Vec<Vec<u8>> {
        if len == 1 {
            if is_syn[offset] {
                let bit = syn_val[offset];
                let mut betas = Vec::with_capacity(paths.len());
                for p in paths.iter_mut() {
                    let llr = p.llr_stack.last().unwrap()[0];
                    p.pm = pm_update(p.pm, llr, bit);
                    p.u[offset] = bit;
                    betas.push(vec![bit]);
                }
                return betas;
            } else {
                let mut cands: Vec<(u32, usize, u8)> = Vec::with_capacity(paths.len() * 2);
                for (i, p) in paths.iter().enumerate() {
                    let llr = p.llr_stack.last().unwrap()[0];
                    cands.push((pm_update(p.pm, llr, 0), i, 0));
                    cands.push((pm_update(p.pm, llr, 1), i, 1));
                }
                cands.sort_unstable();
                cands.truncate(list_size);
                let mut next = Vec::with_capacity(cands.len());
                let mut betas = Vec::with_capacity(cands.len());
                for (pm, idx, bit) in cands {
                    let mut np = paths[idx].clone();
                    np.pm = pm;
                    np.u[offset] = bit;
                    next.push(np);
                    betas.push(vec![bit]);
                }
                *paths = next;
                return betas;
            }
        }

        let half = len >> 1;
        // Push left child LLRs onto each path's stack
        for p in paths.iter_mut() {
            let parent = p.llr_stack.last().unwrap();
            let left: Vec<i16> = (0..half).map(|j| f_i16(parent[j], parent[j + half])).collect();
            p.llr_stack.push(left);
        }
        let left_betas = scl_step(paths, is_syn, syn_val, offset, half, list_size);

        // Pop left LLRs, save left_beta on stack, push right child LLRs via g
        for (p, lb) in paths.iter_mut().zip(left_betas.into_iter()) {
            p.llr_stack.pop();
            let parent = p.llr_stack.last().unwrap();
            let right: Vec<i16> = (0..half)
                .map(|j| g_i16(parent[j], parent[j + half], lb[j]))
                .collect();
            p.beta_left_stack.push(lb);
            p.llr_stack.push(right);
        }
        let right_betas = scl_step(paths, is_syn, syn_val, offset + half, half, list_size);

        // Pop right LLRs & left_beta, combine: beta = [lb ^ rb, rb]
        let mut combined = Vec::with_capacity(paths.len());
        for (p, rb) in paths.iter_mut().zip(right_betas.into_iter()) {
            p.llr_stack.pop();
            let lb = p.beta_left_stack.pop().unwrap();
            let mut out = vec![0u8; len];
            for j in 0..half {
                out[j] = lb[j] ^ rb[j];
                out[j + half] = rb[j];
            }
            combined.push(out);
        }
        combined
    }

    let mut paths = vec![FullPath {
        pm: 0,
        u: vec![0u8; n],
        llr_stack: vec![initial_llrs.to_vec()],
        beta_left_stack: Vec::new(),
    }];

    let final_betas = scl_step(&mut paths, &is_syn, &syn_val, 0, n, list_size);
    // Paths are already sorted or sort by PM ascending
    let mut order_p: Vec<(u32, usize)> = paths
        .iter()
        .enumerate()
        .map(|(i, p)| (p.pm, i))
        .collect();
    order_p.sort_unstable();

    for (_, p_idx) in order_p {
        let bits = &final_betas[p_idx];
        let mut bytes = vec![0u8; n / 8];
        for i in 0..n {
            if bits[i] != 0 {
                bytes[i >> 3] |= 1u8 << (i & 7);
            }
        }
        if crc32c(&bytes) == expected_crc {
            return Some(bytes);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polar_involution_and_scl_slepian_wolf() {
        let orig = b"SubShannon Polar Slepian-Wolf 32"; // 32 bytes = 256 bits
        assert_eq!(orig.len(), 32);
        // Corrupt 8 bits (~3.1% bit error rate) -> H2(0.031) ~ 0.20, syndrome m = 88 bits (11 bytes!)
        let mut noisy = *orig;
        for &bit_pos in &[3usize, 29, 55, 102, 144, 179, 201, 240] {
            noisy[bit_pos >> 3] ^= 1u8 << (bit_pos & 7);
        }
        let (syn, crc) = polar_encode_syndrome(orig, 96); // 12 bytes syndrome vs 32 bytes raw!
        let mut llrs = vec![0i16; 256];
        for i in 0..256 {
            let bit = (noisy[i >> 3] >> (i & 7)) & 1;
            llrs[i] = if bit == 0 { 56 } else { -56 }; // p ≈ 0.03 -> Q4 LLR ≈ 56
        }
        let rec = polar_decode_scl(&llrs, &syn, 96, crc, 16).expect("Polar SCL should recover exact block");
        assert_eq!(rec.as_slice(), orig);
    }
}
