//! Loop 4: Pure-Rust Reversible `YCoCg-R` + 3-Level Integer `CDF 5/3` Lifting Wavelet
//!
//! Replaces the Linux-only `libwebp` FFI stub with a 100% cross-platform, zero-dependency
//! Pure-Rust codec supporting BOTH:
//! - `Mode::Budget` (perceptual deadzone-quantized wavelet base, decoded back to PPM/RGB)
//! - `Mode::Progressive` (Base prefix + Exact Wavelet Residual tail -> 100% SHA-256 bit-exact!)
//!
//! Works for arbitrary odd/even dimensions `W, H >= 1` using exact integer arithmetic (`i32`,
//! zero intermediate clamping).

use crate::rangecoder::{BitLevelResidualModel, RangeDecoder, RangeEncoder};

const WVL_MAGIC: &[u8; 4] = b"WVL4";

#[inline(always)]
fn rgb_to_ycocg_r(r: u8, g: u8, b: u8) -> (i32, i32, i32) {
    let r = r as i32;
    let g = g as i32;
    let b = b as i32;
    let co = r - b;
    let t = b + (co >> 1);
    let cg = g - t;
    let y = t + (cg >> 1);
    (y, co, cg)
}

#[inline(always)]
fn ycocg_r_to_rgb(y: i32, co: i32, cg: i32) -> (u8, u8, u8) {
    let t = y - (cg >> 1);
    let g = cg + t;
    let b = t - (co >> 1);
    let r = b + co;
    (r.clamp(0, 255) as u8, g.clamp(0, 255) as u8, b.clamp(0, 255) as u8)
}

/// 1D forward integer CDF 5/3 lifting (in-place split into `[low_len | high_len]`).
fn lift53_1d_fwd(line: &mut [i32], scratch: &mut Vec<i32>) {
    let n = line.len();
    if n < 2 {
        return;
    }
    let low_len = (n + 1) >> 1;
    let high_len = n >> 1;
    scratch.clear();
    scratch.resize(n, 0);
    for i in 0..low_len {
        scratch[i] = line[2 * i];
    }
    for i in 0..high_len {
        scratch[low_len + i] = line[2 * i + 1];
    }
    let (low, high) = scratch.split_at_mut(low_len);
    for i in 0..high_len {
        let left = low[i];
        let right = low[(i + 1).min(low_len - 1)];
        high[i] -= (left + right) >> 1;
    }
    for i in 0..low_len {
        let left = high[i.saturating_sub(1)];
        let right = high[i.min(high_len - 1)];
        low[i] += (left + right + 2) >> 2;
    }
    line.copy_from_slice(&scratch[..n]);
}

/// Exact inverse of `lift53_1d_fwd`.
fn lift53_1d_inv(line: &mut [i32], scratch: &mut Vec<i32>) {
    let n = line.len();
    if n < 2 {
        return;
    }
    let low_len = (n + 1) >> 1;
    let high_len = n >> 1;
    scratch.clear();
    scratch.extend_from_slice(line);
    let (low, high) = scratch.split_at_mut(low_len);
    for i in 0..low_len {
        let left = high[i.saturating_sub(1)];
        let right = high[i.min(high_len - 1)];
        low[i] -= (left + right + 2) >> 2;
    }
    for i in 0..high_len {
        let left = low[i];
        let right = low[(i + 1).min(low_len - 1)];
        high[i] += (left + right) >> 1;
    }
    for i in 0..low_len {
        line[2 * i] = low[i];
    }
    for i in 0..high_len {
        line[2 * i + 1] = high[i];
    }
}

/// Multi-level 2D forward CDF 5/3 wavelet transform (returns level dimensions stack).
fn dwt2d_fwd(plane: &mut [i32], w: usize, h: usize, levels: usize) -> Vec<(usize, usize)> {
    let mut stack = Vec::with_capacity(levels);
    let mut cw = w;
    let mut ch = h;
    let mut scratch = Vec::with_capacity(w.max(h));
    let mut col_buf = Vec::with_capacity(h);

    for _ in 0..levels {
        if cw < 2 && ch < 2 {
            break;
        }
        stack.push((cw, ch));
        // Rows
        if cw >= 2 {
            for y in 0..ch {
                let row = &mut plane[y * w..y * w + cw];
                lift53_1d_fwd(row, &mut scratch);
            }
        }
        // Cols
        if ch >= 2 {
            for x in 0..cw {
                col_buf.clear();
                for y in 0..ch {
                    col_buf.push(plane[y * w + x]);
                }
                lift53_1d_fwd(&mut col_buf, &mut scratch);
                for y in 0..ch {
                    plane[y * w + x] = col_buf[y];
                }
            }
        }
        cw = (cw + 1) >> 1;
        ch = (ch + 1) >> 1;
    }
    stack
}

/// Exact inverse of `dwt2d_fwd`.
fn dwt2d_inv(plane: &mut [i32], w: usize, h: usize, stack: &[(usize, usize)]) {
    let mut scratch = Vec::with_capacity(w.max(h));
    let mut col_buf = Vec::with_capacity(h);
    for &(cw, ch) in stack.iter().rev() {
        // Cols first (exact reverse of forward)
        if ch >= 2 {
            for x in 0..cw {
                col_buf.clear();
                for y in 0..ch {
                    col_buf.push(plane[y * w + x]);
                }
                lift53_1d_inv(&mut col_buf, &mut scratch);
                for y in 0..ch {
                    plane[y * w + x] = col_buf[y];
                }
            }
        }
        // Rows
        if cw >= 2 {
            for y in 0..ch {
                let row = &mut plane[y * w..y * w + cw];
                lift53_1d_inv(row, &mut scratch);
            }
        }
    }
}

/// Computes subband quantization step for pixel `(x, y)` in a 3-level DWT pyramid.
#[inline(always)]
fn subband_qstep(x: usize, y: usize, stack: &[(usize, usize)], base_q: i32, is_chroma: bool) -> i32 {
    for (lvl, &(cw, ch)) in stack.iter().enumerate() {
        let lw = (cw + 1) >> 1;
        let lh = (ch + 1) >> 1;
        if x >= lw || y >= lh {
            let scale = match lvl {
                0 => if x >= lw && y >= lh { 4 } else { 3 },
                1 => 2,
                _ => 1,
            };
            let mut q = (base_q * scale).max(1);
            if is_chroma {
                q = ((q * 3) / 2).max(1);
            }
            return q;
        }
    }
    let ll_q = (base_q / 3).max(1);
    if is_chroma { (ll_q * 3 / 2).max(1) } else { ll_q }
}

#[inline(always)]
fn deadzone_quant(c: i32, q: i32) -> (i32, i32) {
    if q <= 1 {
        return (c, c);
    }
    let idx = c / q;
    let deq = idx * q;
    (idx, deq)
}

#[inline(always)]
fn sign_state(v: i32) -> usize {
    if v < 0 { 0 } else if v == 0 { 1 } else { 2 }
}

fn encode_plane_i32(vals: &[i32], w: usize, h: usize) -> Vec<u8> {
    let mut enc = RangeEncoder::new(w * h);
    let mut mdl = BitLevelResidualModel::new();
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let v = vals[row + x];
            let left = if x > 0 { vals[row + x - 1] } else { 0 };
            let up = if y > 0 { vals[row - w + x] } else { 0 };
            let energy = ((left.abs() + up.abs()) >> 1).min(255) as usize;
            let ectx = if energy == 0 { 0 } else { (32 - (energy as u32).leading_zeros()) as usize };
            let sctx = sign_state(left) * 3 + sign_state(up);
            mdl.encode_residual_2d(&mut enc, v, ectx.min(15), sctx);
        }
    }
    enc.finish()
}

fn decode_plane_i32(bytes: &[u8], w: usize, h: usize) -> Vec<i32> {
    let mut dec = RangeDecoder::new(bytes);
    let mut mdl = BitLevelResidualModel::new();
    let mut out = vec![0i32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let left = if x > 0 { out[row + x - 1] } else { 0 };
            let up = if y > 0 { out[row - w + x] } else { 0 };
            let energy = ((left.abs() + up.abs()) >> 1).min(255) as usize;
            let ectx = if energy == 0 { 0 } else { (32 - (energy as u32).leading_zeros()) as usize };
            let sctx = sign_state(left) * 3 + sign_state(up);
            out[row + x] = mdl.decode_residual_2d(&mut dec, ectx.min(15), sctx);
        }
    }
    out
}

/// Encodes RGB24 into Pure-Rust Wavelet Base (+ optional Exact Residual if `include_residual == true`).
/// Layout: `[WVL4][w:u32][h:u32][levels:u8][base_q:u8][has_res:u8][base_len:u32][base_stream][res_stream]`
pub fn wavelet_encode_rgb(rgb: &[u8], w: usize, h: usize, quality: f32, include_residual: bool) -> Result<Vec<u8>, String> {
    let n = w * h;
    if rgb.len() != n * 3 || w == 0 || h == 0 {
        return Err("Wavelet invalid RGB dimensions".to_string());
    }
    let levels = 3usize;
    let q_clamped = quality.clamp(1.0, 100.0);
    // Map quality 100 -> base_q=1, quality 75 -> 4, quality 35 -> 12, quality 10 -> 28
    let base_q = (((100.0 - q_clamped) * 0.30).round() as i32).clamp(1, 32);

    let mut py = vec![0i32; n];
    let mut pco = vec![0i32; n];
    let mut pcg = vec![0i32; n];
    for i in 0..n {
        let (y, co, cg) = rgb_to_ycocg_r(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]);
        py[i] = y;
        pco[i] = co;
        pcg[i] = cg;
    }

    let stack = dwt2d_fwd(&mut py, w, h, levels);
    let _ = dwt2d_fwd(&mut pco, w, h, levels);
    let _ = dwt2d_fwd(&mut pcg, w, h, levels);

    let mut qy = vec![0i32; n];
    let mut qco = vec![0i32; n];
    let mut qcg = vec![0i32; n];
    let mut ry = if include_residual { vec![0i32; n] } else { Vec::new() };
    let mut rco = if include_residual { vec![0i32; n] } else { Vec::new() };
    let mut rcg = if include_residual { vec![0i32; n] } else { Vec::new() };

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let q_luma = subband_qstep(x, y, &stack, base_q, false);
            let q_chr = subband_qstep(x, y, &stack, base_q, true);
            let (iy, dy) = deadzone_quant(py[idx], q_luma);
            let (ico, dco) = deadzone_quant(pco[idx], q_chr);
            let (icg, dcg) = deadzone_quant(pcg[idx], q_chr);
            qy[idx] = iy;
            qco[idx] = ico;
            qcg[idx] = icg;
            if include_residual {
                ry[idx] = py[idx] - dy;
                rco[idx] = pco[idx] - dco;
                rcg[idx] = pcg[idx] - dcg;
            }
        }
    }

    let (by, bco, bcg) = std::thread::scope(|sc| {
        let hy = sc.spawn(|| encode_plane_i32(&qy, w, h));
        let hco = sc.spawn(|| encode_plane_i32(&qco, w, h));
        let hcg = sc.spawn(|| encode_plane_i32(&qcg, w, h));
        (hy.join().unwrap(), hco.join().unwrap(), hcg.join().unwrap())
    });

    let mut base_blob = Vec::with_capacity(12 + by.len() + bco.len() + bcg.len());
    base_blob.extend_from_slice(&(by.len() as u32).to_le_bytes());
    base_blob.extend_from_slice(&(bco.len() as u32).to_le_bytes());
    base_blob.extend_from_slice(&(bcg.len() as u32).to_le_bytes());
    base_blob.extend_from_slice(&by);
    base_blob.extend_from_slice(&bco);
    base_blob.extend_from_slice(&bcg);

    let mut out = Vec::with_capacity(19 + base_blob.len() * if include_residual { 2 } else { 1 });
    out.extend_from_slice(WVL_MAGIC);
    out.extend_from_slice(&(w as u32).to_le_bytes());
    out.extend_from_slice(&(h as u32).to_le_bytes());
    out.push(levels as u8);
    out.push(base_q as u8);
    out.push(include_residual as u8);
    out.extend_from_slice(&(base_blob.len() as u32).to_le_bytes());
    out.extend_from_slice(&base_blob);

    if include_residual {
        let (ey, eco, ecg) = std::thread::scope(|sc| {
            let hy = sc.spawn(|| encode_plane_i32(&ry, w, h));
            let hco = sc.spawn(|| encode_plane_i32(&rco, w, h));
            let hcg = sc.spawn(|| encode_plane_i32(&rcg, w, h));
            (hy.join().unwrap(), hco.join().unwrap(), hcg.join().unwrap())
        });
        out.extend_from_slice(&(ey.len() as u32).to_le_bytes());
        out.extend_from_slice(&(eco.len() as u32).to_le_bytes());
        out.extend_from_slice(&(ecg.len() as u32).to_le_bytes());
        out.extend_from_slice(&ey);
        out.extend_from_slice(&eco);
        out.extend_from_slice(&ecg);
    }

    Ok(out)
}

/// Decodes Pure-Rust Wavelet stream back to `(w, h, rgb24)`.
/// If `base_only == true`, decodes ONLY the prefix Base layer (O(1) skip of residual tail!).
pub fn wavelet_decode_rgb(data: &[u8], base_only: bool) -> Result<(usize, usize, Vec<u8>), String> {
    if data.len() < 19 || &data[0..4] != WVL_MAGIC {
        return Err("Invalid WVL4 magic".to_string());
    }
    let w = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let h = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    let levels = data[12] as usize;
    let base_q = data[13] as i32;
    let has_res = data[14] != 0;
    let base_len = u32::from_le_bytes(data[15..19].try_into().unwrap()) as usize;
    if 19 + base_len > data.len() || base_len < 12 {
        return Err("WVL4 base truncated".to_string());
    }
    let base = &data[19..19 + base_len];
    let ly = u32::from_le_bytes(base[0..4].try_into().unwrap()) as usize;
    let lco = u32::from_le_bytes(base[4..8].try_into().unwrap()) as usize;
    let lcg = u32::from_le_bytes(base[8..12].try_into().unwrap()) as usize;
    if 12 + ly + lco + lcg > base.len() {
        return Err("WVL4 base planes truncated".to_string());
    }
    let by = &base[12..12 + ly];
    let bco = &base[12 + ly..12 + ly + lco];
    let bcg = &base[12 + ly + lco..12 + ly + lco + lcg];

    let (mut py, mut pco, mut pcg) = std::thread::scope(|sc| {
        let hy = sc.spawn(|| decode_plane_i32(by, w, h));
        let hco = sc.spawn(|| decode_plane_i32(bco, w, h));
        let hcg = sc.spawn(|| decode_plane_i32(bcg, w, h));
        (hy.join().unwrap(), hco.join().unwrap(), hcg.join().unwrap())
    });

    // Rebuild DWT level stack
    let mut stack = Vec::with_capacity(levels);
    let mut cw = w;
    let mut ch = h;
    for _ in 0..levels {
        if cw < 2 && ch < 2 {
            break;
        }
        stack.push((cw, ch));
        cw = (cw + 1) >> 1;
        ch = (ch + 1) >> 1;
    }

    // Dequantize
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let q_luma = subband_qstep(x, y, &stack, base_q, false);
            let q_chr = subband_qstep(x, y, &stack, base_q, true);
            py[idx] *= q_luma;
            pco[idx] *= q_chr;
            pcg[idx] *= q_chr;
        }
    }

    // Optionally add Exact Residual tail
    if has_res && !base_only {
        let rpos = 19 + base_len;
        if rpos + 12 > data.len() {
            return Err("WVL4 residual header truncated".to_string());
        }
        let rly = u32::from_le_bytes(data[rpos..rpos + 4].try_into().unwrap()) as usize;
        let rlco = u32::from_le_bytes(data[rpos + 4..rpos + 8].try_into().unwrap()) as usize;
        let rlcg = u32::from_le_bytes(data[rpos + 8..rpos + 12].try_into().unwrap()) as usize;
        let rb = &data[rpos + 12..];
        if rly + rlco + rlcg > rb.len() {
            return Err("WVL4 residual planes truncated".to_string());
        }
        let (ry, rco, rcg) = std::thread::scope(|sc| {
            let hy = sc.spawn(|| decode_plane_i32(&rb[..rly], w, h));
            let hco = sc.spawn(|| decode_plane_i32(&rb[rly..rly + rlco], w, h));
            let hcg = sc.spawn(|| decode_plane_i32(&rb[rly + rlco..rly + rlco + rlcg], w, h));
            (hy.join().unwrap(), hco.join().unwrap(), hcg.join().unwrap())
        });
        for i in 0..w * h {
            py[i] += ry[i];
            pco[i] += rco[i];
            pcg[i] += rcg[i];
        }
    }

    dwt2d_inv(&mut py, w, h, &stack);
    dwt2d_inv(&mut pco, w, h, &stack);
    dwt2d_inv(&mut pcg, w, h, &stack);

    let mut rgb = Vec::with_capacity(w * h * 3);
    for i in 0..w * h {
        let (r, g, b) = ycocg_r_to_rgb(py[i], pco[i], pcg[i]);
        rgb.push(r);
        rgb.push(g);
        rgb.push(b);
    }
    Ok((w, h, rgb))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wavelet_progressive_bit_exact_odd_and_even() {
        for &(w, h) in &[(17usize, 13usize), (32, 24), (1, 1), (3, 5)] {
            let mut rgb = Vec::with_capacity(w * h * 3);
            for y in 0..h {
                for x in 0..w {
                    rgb.push(((x * 19 + y * 7) % 256) as u8);
                    rgb.push(((x * 5 + y * 23 + 40) % 256) as u8);
                    rgb.push(((x * 11 + y * 13 + 90) % 256) as u8);
                }
            }
            let prog = wavelet_encode_rgb(&rgb, w, h, 40.0, true).unwrap();
            let (dw, dh, exact) = wavelet_decode_rgb(&prog, false).unwrap();
            assert_eq!((dw, dh), (w, h));
            assert_eq!(exact, rgb, "Wavelet progressive must be 100% bit-exact for {}x{}", w, h);

            let (bw, bh, base) = wavelet_decode_rgb(&prog, true).unwrap();
            assert_eq!((bw, bh), (w, h));
            assert_eq!(base.len(), rgb.len());
        }
    }
}
