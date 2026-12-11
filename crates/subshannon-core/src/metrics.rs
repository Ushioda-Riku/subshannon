use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DataMetrics {
    pub raw_bytes: usize,
    pub h0_bits_per_byte: f64,
    pub h0_total_bytes: f64,
    pub h1_bits_per_byte: f64,
    pub h1_total_bytes: f64,
    pub blake3_hex: String,
}

pub fn compute_metrics(data: &[u8]) -> DataMetrics {
    let n = data.len();
    let hash = blake3::hash(data);
    if n == 0 {
        return DataMetrics {
            raw_bytes: 0,
            h0_bits_per_byte: 0.0,
            h0_total_bytes: 0.0,
            h1_bits_per_byte: 0.0,
            h1_total_bytes: 0.0,
            blake3_hex: hash.to_hex().to_string(),
        };
    }

    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let nf = n as f64;
    let mut h0 = 0.0f64;
    for &c in &counts {
        if c > 0 {
            let p = (c as f64) / nf;
            h0 -= p * p.log2();
        }
    }

    // Order-1 conditional entropy H(X_t | X_{t-1})
    let mut h1 = h0;
    if n >= 2 {
        let mut pair_counts = vec![0u32; 256 * 256];
        let mut ctx_counts = [0u64; 256];
        for w in data.windows(2) {
            let prev = w[0] as usize;
            let curr = w[1] as usize;
            pair_counts[(prev << 8) | curr] += 1;
            ctx_counts[prev] += 1;
        }
        let n_pairs = (n - 1) as f64;
        let mut cond_h = 0.0f64;
        for prev in 0..256 {
            let cc = ctx_counts[prev];
            if cc == 0 {
                continue;
            }
            let p_ctx = (cc as f64) / n_pairs;
            let ccf = cc as f64;
            let mut sub_h = 0.0f64;
            let base = prev << 8;
            for curr in 0..256 {
                let pc = pair_counts[base | curr] as u64;
                if pc > 0 {
                    let p_cond = (pc as f64) / ccf;
                    sub_h -= p_cond * p_cond.log2();
                }
            }
            cond_h += p_ctx * sub_h;
        }
        h1 = cond_h;
    }

    DataMetrics {
        raw_bytes: n,
        h0_bits_per_byte: h0,
        h0_total_bytes: (h0 * nf) / 8.0,
        h1_bits_per_byte: h1,
        h1_total_bytes: (h1 * nf) / 8.0,
        blake3_hex: hash.to_hex().to_string(),
    }
}

pub fn byte_match_ratio(a: &[u8], b: &[u8]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let max_len = a.len().max(b.len());
    let min_len = a.len().min(b.len());
    let mut matches = 0usize;
    for i in 0..min_len {
        if a[i] == b[i] {
            matches += 1;
        }
    }
    (matches as f64) / (max_len as f64)
}

pub fn bit_match_ratio(a: &[u8], b: &[u8]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let max_bits = a.len().max(b.len()) * 8;
    let min_len = a.len().min(b.len());
    let mut diff_bits = (a.len().abs_diff(b.len()) * 8) as u64;
    for i in 0..min_len {
        diff_bits += (a[i] ^ b[i]).count_ones() as u64;
    }
    1.0 - (diff_bits as f64) / (max_bits as f64)
}

/// Computes domain-appropriate perceptual / numerical fidelity metric (PSNR/SNR/SQNR in dB).
/// Returns None for non-signal formats or if incompatible.
pub fn compute_quality_db(original: &[u8], recovered: &[u8]) -> Option<f64> {
    if blake3::hash(original) == blake3::hash(recovered) && original.len() == recovered.len() {
        return Some(f64::INFINITY);
    }
    // 1. PNG RGB PSNR
    if original.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10])
        && recovered.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10])
    {
        let img_a = image::load_from_memory(original).ok()?.to_rgb8();
        let img_b = image::load_from_memory(recovered).ok()?.to_rgb8();
        if img_a.dimensions() != img_b.dimensions() {
            return None;
        }
        let mut mse = 0.0f64;
        let a = img_a.as_raw();
        let b = img_b.as_raw();
        for i in 0..a.len() {
            let d = (a[i] as f64) - (b[i] as f64);
            mse += d * d;
        }
        mse /= a.len().max(1) as f64;
        if mse <= 1e-12 {
            return Some(99.9);
        }
        return Some(10.0 * ((255.0 * 255.0) / mse).log10());
    }
    // 2. WAV 16-bit PCM SNR
    if original.len() >= 44
        && recovered.len() >= 44
        && &original[0..4] == b"RIFF"
        && &recovered[0..4] == b"RIFF"
    {
        let n = (original.len().min(recovered.len()) - 44) / 2;
        if n == 0 {
            return None;
        }
        let mut sig_pow = 0.0f64;
        let mut err_pow = 0.0f64;
        for i in 0..n {
            let off = 44 + i * 2;
            let sa = i16::from_le_bytes([original[off], original[off + 1]]) as f64;
            let sb = i16::from_le_bytes([recovered[off], recovered[off + 1]]) as f64;
            sig_pow += sa * sa;
            let d = sa - sb;
            err_pow += d * d;
        }
        if err_pow <= 1e-12 {
            return Some(99.9);
        }
        return Some(10.0 * (sig_pow.max(1.0) / err_pow).log10());
    }
    // 3. Float32 SQNR (when both are same 4-byte aligned length and valid f32)
    if original.len() == recovered.len() && original.len() >= 512 && (original.len() % 4) == 0 {
        let n = original.len() / 4;
        let mut sig_pow = 0.0f64;
        let mut err_pow = 0.0f64;
        for i in 0..n {
            let fa = f32::from_le_bytes(original[i * 4..i * 4 + 4].try_into().ok()?) as f64;
            let fb = f32::from_le_bytes(recovered[i * 4..i * 4 + 4].try_into().ok()?) as f64;
            if !fa.is_finite() || !fb.is_finite() {
                return None;
            }
            sig_pow += fa * fa;
            let d = fa - fb;
            err_pow += d * d;
        }
        if err_pow <= 1e-18 {
            return Some(99.9);
        }
        return Some(10.0 * (sig_pow.max(1e-12) / err_pow).log10());
    }
    None
}
