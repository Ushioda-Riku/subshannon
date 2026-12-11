/// Linear CRC32C (0x82F63B78) O(1) XOR Differential Verification
/// + Specialized w=1,2,3 Landslide ORBGRAND Probabilistic Decoder.
/// Zero mocks, mathematically exact GF(2) affine identity verified by unit tests.

use std::cmp::Ordering;

pub const CRC32C_POLY: u32 = 0x82F6_3B78;

#[inline]
pub fn crc32c(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (CRC32C_POLY & mask);
        }
    }
    crc ^ 0xFFFF_FFFF
}

/// O(N) reverse recurrence constructing delta_crc[bit_idx] = CRC_lin(e_{bit_idx}).
/// bit_idx = byte_idx * 8 + bit_in_byte (0 = LSB, 7 = MSB).
pub fn build_delta_crc_table(byte_len: usize) -> Vec<u32> {
    let n_bits = byte_len * 8;
    let mut table = vec![0u32; n_bits];
    if n_bits == 0 {
        return table;
    }
    let mut cur = CRC32C_POLY;
    table[n_bits - 1] = cur;
    for k in (0..n_bits - 1).rev() {
        let mask = (cur & 1).wrapping_neg();
        cur = (cur >> 1) ^ (CRC32C_POLY & mask);
        table[k] = cur;
    }
    table
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackReason {
    PreAbandoned,
    BudgetExhausted,
    SearchSpaceExhausted,
}

#[derive(Debug, Clone, PartialEq)]
pub enum OrbgrandOutcome {
    ExactMatch {
        bytes: Vec<u8>,
        queries_used: u64,
        hamming_weight: usize,
        logistic_weight: usize,
    },
    AlmostLosslessFallback {
        bytes: Vec<u8>,
        queries_used: u64,
        reason: FallbackReason,
    },
}

#[derive(Debug, Clone)]
pub struct OrbgrandConfig {
    pub max_queries: u64,
    pub max_hamming_weight: usize,
    pub max_logistic_weight: usize,
    pub ambig_llr_threshold: f32,
    pub ambig_bit_cap: usize,
}

impl Default for OrbgrandConfig {
    fn default() -> Self {
        Self {
            max_queries: 65_536,
            max_hamming_weight: 3,
            max_logistic_weight: 256,
            ambig_llr_threshold: 0.85,
            ambig_bit_cap: 16,
        }
    }
}

/// Specialized branch-reduced w = 1, 2, 3 search for a fixed logistic weight w_l.
#[inline]
fn search_w123_for_wl(
    ordered_delta: &[u32],
    w_l: usize,
    syndrome: u32,
    rem_budget: u64,
) -> Result<(usize, [usize; 3], u64), u64> {
    let n = ordered_delta.len();
    let mut q: u64 = 0;

    // w = 1
    if n >= 1 && w_l >= 1 && w_l <= n && q < rem_budget {
        let r0 = w_l - 1;
        q += 1;
        if ordered_delta[r0] == syndrome {
            return Ok((1, [r0, 0, 0], q));
        }
    }

    // w = 2
    if n >= 2 && w_l >= 3 && q < rem_budget {
        let s2 = w_l - 2;
        let r0_start = s2.saturating_sub(n - 1);
        let r0_end = (s2 - 1) / 2;
        if r0_start <= r0_end {
            let avail = (r0_end - r0_start + 1) as u64;
            let steps = avail.min(rem_budget - q) as usize;
            let end_excl = r0_start + steps;
            for r0 in r0_start..end_excl {
                let r1 = s2 - r0;
                if (ordered_delta[r0] ^ ordered_delta[r1]) == syndrome {
                    return Ok((2, [r0, r1, 0], q + (r0 - r0_start + 1) as u64));
                }
            }
            q += steps as u64;
        }
    }

    // w = 3
    if n >= 3 && w_l >= 6 && q < rem_budget {
        let s3 = w_l - 3;
        let max_r1_r2 = 2 * n - 3;
        let r0_start = s3.saturating_sub(max_r1_r2);
        let r0_end = (s3 - 3) / 3;
        if r0_start <= r0_end {
            for r0 in r0_start..=r0_end {
                if q >= rem_budget {
                    break;
                }
                let rem = s3 - r0;
                let r1_start = (r0 + 1).max(rem.saturating_sub(n - 1));
                let r1_end = (rem - 1) / 2;
                if r1_start > r1_end {
                    continue;
                }
                let avail = (r1_end - r1_start + 1) as u64;
                let steps = avail.min(rem_budget - q) as usize;
                let end_excl = r1_start + steps;
                let target = syndrome ^ ordered_delta[r0];
                for r1 in r1_start..end_excl {
                    let r2 = rem - r1;
                    if (ordered_delta[r1] ^ ordered_delta[r2]) == target {
                        return Ok((3, [r0, r1, r2], q + (r1 - r1_start + 1) as u64));
                    }
                }
                q += steps as u64;
            }
        }
    }

    Err(q)
}

pub fn decode_chunk_orbgrand(
    lossy_base: &[u8],
    bit_reliabilities: &[f32],
    target_crc: u32,
    cfg: &OrbgrandConfig,
) -> OrbgrandOutcome {
    let n_bits = lossy_base.len() * 8;
    let base_crc = crc32c(lossy_base);
    let syndrome = base_crc ^ target_crc;

    // Query 0: zero bit errors
    if syndrome == 0 {
        return OrbgrandOutcome::ExactMatch {
            bytes: lossy_base.to_vec(),
            queries_used: 1,
            hamming_weight: 0,
            logistic_weight: 0,
        };
    }

    // Almost-Lossless Tail-Window pre-abandonment gate
    let ambig_cnt = bit_reliabilities
        .iter()
        .take(n_bits)
        .filter(|&&v| v.abs() < cfg.ambig_llr_threshold)
        .count();
    if ambig_cnt > cfg.ambig_bit_cap {
        return OrbgrandOutcome::AlmostLosslessFallback {
            bytes: lossy_base.to_vec(),
            queries_used: 1,
            reason: FallbackReason::PreAbandoned,
        };
    }

    // Partial focus on least reliable bits (top 128 suffices for w_l <= 256)
    let mut perm: Vec<usize> = (0..n_bits).collect();
    let focus = n_bits.min(128);
    if focus < n_bits {
        perm.select_nth_unstable_by(focus, |&a, &b| {
            bit_reliabilities[a]
                .abs()
                .partial_cmp(&bit_reliabilities[b].abs())
                .unwrap_or(Ordering::Equal)
        });
        perm.truncate(focus);
    }
    perm.sort_unstable_by(|&a, &b| {
        bit_reliabilities[a]
            .abs()
            .partial_cmp(&bit_reliabilities[b].abs())
            .unwrap_or(Ordering::Equal)
    });

    let raw_delta = build_delta_crc_table(lossy_base.len());
    let ordered_delta: Vec<u32> = perm.iter().map(|&bit_idx| raw_delta[bit_idx]).collect();

    let mut queries = 1u64;
    let max_wl = cfg.max_logistic_weight.min(focus * (focus + 1) / 2);

    for w_l in 1..=max_wl {
        if queries >= cfg.max_queries {
            return OrbgrandOutcome::AlmostLosslessFallback {
                bytes: lossy_base.to_vec(),
                queries_used: queries,
                reason: FallbackReason::BudgetExhausted,
            };
        }
        match search_w123_for_wl(&ordered_delta, w_l, syndrome, cfg.max_queries - queries) {
            Ok((w, ranks, dq)) => {
                queries += dq;
                let mut recovered = lossy_base.to_vec();
                for &r in &ranks[..w] {
                    let bit_idx = perm[r];
                    recovered[bit_idx >> 3] ^= 1u8 << (bit_idx & 7);
                }
                debug_assert_eq!(crc32c(&recovered), target_crc);
                return OrbgrandOutcome::ExactMatch {
                    bytes: recovered,
                    queries_used: queries,
                    hamming_weight: w,
                    logistic_weight: w_l,
                };
            }
            Err(dq) => queries += dq,
        }
    }

    OrbgrandOutcome::AlmostLosslessFallback {
        bytes: lossy_base.to_vec(),
        queries_used: queries,
        reason: FallbackReason::SearchSpaceExhausted,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32c_standard_and_linear_identity() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        let msg = b"SubShannon probabilistic syndrome test block 0123456789abcdef!";
        let delta = build_delta_crc_table(msg.len());
        let base_crc = crc32c(msg);
        let mut flipped = msg.to_vec();
        let flips = [5usize, 77, 211];
        let mut expected_xor = 0u32;
        for &bit_idx in &flips {
            flipped[bit_idx >> 3] ^= 1u8 << (bit_idx & 7);
            expected_xor ^= delta[bit_idx];
        }
        assert_eq!(crc32c(&flipped), base_crc ^ expected_xor);
    }

    #[test]
    fn orbgrand_recovers_3bit_error_exact() {
        let orig = b"The quick brown fox jumps over the lazy dog in SubShannon mode!!";
        let target_crc = crc32c(orig);
        let mut noisy = orig.to_vec();
        let mut llrs = vec![5.0f32; orig.len() * 8];
        // Corrupt 3 low-reliability bits
        let errs = [12usize, 105, 333];
        for &b in &errs {
            noisy[b >> 3] ^= 1u8 << (b & 7);
            llrs[b] = 0.25;
        }
        let cfg = OrbgrandConfig::default();
        let out = decode_chunk_orbgrand(&noisy, &llrs, target_crc, &cfg);
        match out {
            OrbgrandOutcome::ExactMatch { bytes, hamming_weight, .. } => {
                assert_eq!(bytes.as_slice(), orig);
                assert_eq!(hamming_weight, 3);
            }
            _ => panic!("expected ExactMatch"),
        }
    }
}
