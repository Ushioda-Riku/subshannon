//! Loop 8: Generic Binary Automatic Record-Stride & Per-Lane Delta Byte-Plane Transpose (`binary.rs`)
//!
//! Eliminates passive fallback on structured binary dumps (database pages, sensor packets,
//! vertex/index buffers, fixed-width records) by automatically detecting the optimal record stride
//! `S in {2, 4, 8, 12, 16, 24, 32}` and per-lane 1st-order delta mask using Shannon entropy.

fn entropy_from_counts(counts: &[u32; 256], n: usize) -> f64 {
    if n == 0 {
        return 8.0;
    }
    let inv = 1.0 / (n as f64);
    let mut h = 0.0;
    for &c in counts {
        if c > 0 {
            let p = (c as f64) * inv;
            h -= p * p.log2();
        }
    }
    h
}

fn entropy_slice(data: &[u8]) -> f64 {
    let mut c = [0u32; 256];
    for &b in data {
        c[b as usize] += 1;
    }
    entropy_from_counts(&c, data.len())
}

fn entropy_delta1(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 8.0;
    }
    let mut c = [0u32; 256];
    let mut prev = 0u8;
    for &b in data {
        c[b.wrapping_sub(prev) as usize] += 1;
        prev = b;
    }
    entropy_from_counts(&c, data.len())
}

/// Detects the optimal record stride `S` and per-lane delta bitmask on a sample prefix.
/// Returns `Some((stride, delta_mask))` iff entropy drops by at least `0.20` bits/byte.
pub fn detect_best_stride(data: &[u8]) -> Option<(usize, u32)> {
    let n = data.len().min(32_768);
    if n < 512 {
        return None;
    }
    let sample = &data[..n];
    let h_base = entropy_slice(sample).min(entropy_delta1(sample));

    let mut best_s = 1usize;
    let mut best_mask = 0u32;
    let mut best_score = h_base;

    for &s in &[2usize, 4, 8, 12, 16, 24, 32] {
        let rows = n / s;
        if rows < 32 {
            continue;
        }
        let mut mask = 0u32;
        let mut sum_h = 0.0;
        for c in 0..s {
            let mut raw_cnt = [0u32; 256];
            let mut del_cnt = [0u32; 256];
            let mut prev = 0u8;
            for r in 0..rows {
                let b = sample[r * s + c];
                raw_cnt[b as usize] += 1;
                del_cnt[b.wrapping_sub(prev) as usize] += 1;
                prev = b;
            }
            let hr = entropy_from_counts(&raw_cnt, rows);
            let hd = entropy_from_counts(&del_cnt, rows);
            if hd + 0.05 < hr {
                mask |= 1u32 << c;
                sum_h += hd;
            } else {
                sum_h += hr;
            }
        }
        let mut avg_h = sum_h / (s as f64);
        if best_s > 1 && (s % best_s) == 0 {
            avg_h += 0.15; // Harmonic penalty against redundant multiples
        }
        if avg_h < best_score {
            best_score = avg_h;
            best_s = s;
            best_mask = mask;
        }
    }

    if best_s > 1 && (h_base - best_score) >= 0.20 {
        Some((best_s, best_mask))
    } else {
        None
    }
}

/// Forward record-stride byte-plane transpose with per-lane delta coding.
pub fn binary_stride_forward(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let (s, mask) = detect_best_stride(data)?;
    let rows = data.len() / s;
    let tail_start = rows * s;

    let mut out = Vec::with_capacity(data.len());
    for c in 0..s {
        let use_delta = ((mask >> c) & 1) != 0;
        let mut prev = 0u8;
        for r in 0..rows {
            let b = data[r * s + c];
            if use_delta {
                out.push(b.wrapping_sub(prev));
                prev = b;
            } else {
                out.push(b);
            }
        }
    }
    out.extend_from_slice(&data[tail_start..]);

    let mut meta = Vec::with_capacity(5);
    meta.push(s as u8);
    meta.extend_from_slice(&mask.to_le_bytes());
    Some((meta, out))
}

/// Exact inverse of `binary_stride_forward`.
pub fn binary_stride_inverse(meta: &[u8], data: &[u8]) -> Result<Vec<u8>, String> {
    if meta.len() < 5 {
        return Err("BinaryStride meta too short".to_string());
    }
    let s = meta[0] as usize;
    if s < 2 || s > 32 {
        return Err(format!("BinaryStride invalid stride {}", s));
    }
    let mask = u32::from_le_bytes(meta[1..5].try_into().unwrap());
    let rows = data.len() / s;
    let tail_start = rows * s;

    let mut out = vec![0u8; data.len()];
    for c in 0..s {
        let use_delta = ((mask >> c) & 1) != 0;
        let lane = &data[c * rows..(c + 1) * rows];
        let mut prev = 0u8;
        for r in 0..rows {
            let v = if use_delta {
                prev = prev.wrapping_add(lane[r]);
                prev
            } else {
                lane[r]
            };
            out[r * s + c] = v;
        }
    }
    out[tail_start..].copy_from_slice(&data[tail_start..]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_binary_stride_detection_and_roundtrip() {
        // Synthetic 16-byte structured binary records (monotonic timestamp + sensor ID + values) + 5-byte tail
        let mut raw = Vec::with_capacity(16 * 500 + 5);
        for i in 0u32..500 {
            raw.extend_from_slice(&(1_700_000_000u32 + i * 10).to_le_bytes());
            raw.extend_from_slice(&(i as u16 % 4).to_le_bytes());
            raw.extend_from_slice(&((i * 3) as u16).to_le_bytes());
            raw.extend_from_slice(&((i * 7 + 100) as u32).to_le_bytes());
            raw.extend_from_slice(&[0x10, 0x20, (i & 0xFF) as u8, 0xFF]);
        }
        raw.extend_from_slice(&[1, 2, 3, 4, 5]);

        let (meta, transformed) = binary_stride_forward(&raw).expect("should detect stride");
        assert!(meta[0] >= 2);
        let restored = binary_stride_inverse(&meta, &transformed).unwrap();
        assert_eq!(restored, raw);
    }
}
