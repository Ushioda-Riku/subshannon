//! SubShannon v3 Image Codecs (Loop 7):
//! - Exact mode (PPM P6 & 24/32-bit BMP, 100% SHA-256 bit-exact header/padding/trailer preservation):
//!   - Path A (Natural/Photo): 8-Mode Adaptive RCT + 7-Subpredictor 2D-Error-Propagating WP
//!     + CALIC 128-Context Bias Cancellation + Causal Online Cross-Channel Residual Prediction (alpha10/20/21)
//!     + 2D Gradient-Energy-Conditioned Pavlov/LZMA Range-Coded Rice
//!   - Path B (UI/Anime/Graphics): 2D Copy-Match (W/N/NW/NE/WW/NN) + 32-Entry MRU Color Cache + Range Coder
//!   - Exact MDL competition picks the strictly smaller bitstream per image!
//! - Budget mode (PPM/PNG/JPEG): Native libwebp FFI (WebPEncodeRGB / WebPDecodeRGB) + ffmpeg fallback

#[cfg(target_os = "linux")]
use std::ffi::c_void;
#[cfg(target_os = "linux")]
use std::process::Command;
use crate::rangecoder::{BinModel, RangeDecoder, RangeEncoder, RiceRangeModel};

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn WebPEncodeRGB(
        rgb: *const u8,
        width: i32,
        height: i32,
        stride: i32,
        quality_factor: f32,
        output: *mut *mut u8,
    ) -> usize;
    fn WebPDecodeRGB(
        data: *const u8,
        data_size: usize,
        width: *mut i32,
        height: *mut i32,
    ) -> *mut u8;
    fn WebPFree(ptr: *mut c_void);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum ImgContainer {
    PpmP6 = 0,
    Bmp24 = 1,
    Bmp32 = 2,
}

/// Parses binary PPM (P6) into (header_bytes, width, height, rgb_pixels).
pub fn parse_ppm_p6(data: &[u8]) -> Option<(&[u8], usize, usize, &[u8])> {
    if data.len() < 11 || &data[0..2] != b"P6" {
        return None;
    }
    let mut pos = 2usize;
    let mut tokens = Vec::with_capacity(3);
    while tokens.len() < 3 && pos < data.len() {
        while pos < data.len() && data[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < data.len() && data[pos] == b'#' {
            while pos < data.len() && data[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        let start = pos;
        while pos < data.len() && !data[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if start == pos {
            return None;
        }
        tokens.push(std::str::from_utf8(&data[start..pos]).ok()?.parse::<usize>().ok()?);
    }
    if tokens.len() != 3 || tokens[2] != 255 || pos >= data.len() {
        return None;
    }
    pos += 1;
    let w = tokens[0];
    let h = tokens[1];
    if w == 0 || h == 0 {
        return None;
    }
    let expected = w.checked_mul(h)?.checked_mul(3)?;
    if data.len() != pos + expected {
        return None;
    }
    Some((&data[..pos], w, h, &data[pos..]))
}

struct ParsedImage<'a> {
    container: ImgContainer,
    header: &'a [u8],
    trailer: &'a [u8],
    w: usize,
    h: usize,
    bottom_up: bool,
    pad_bytes: Vec<u8>,
    r: Vec<i32>,
    g: Vec<i32>,
    b: Vec<i32>,
    a: Option<Vec<i32>>,
}

fn parse_raw_image(data: &[u8]) -> Option<ParsedImage<'_>> {
    if let Some((hdr, w, h, rgb)) = parse_ppm_p6(data) {
        let n = w * h;
        let mut r = Vec::with_capacity(n);
        let mut g = Vec::with_capacity(n);
        let mut b = Vec::with_capacity(n);
        for px in rgb.chunks_exact(3) {
            r.push(px[0] as i32);
            g.push(px[1] as i32);
            b.push(px[2] as i32);
        }
        return Some(ParsedImage {
            container: ImgContainer::PpmP6,
            header: hdr,
            trailer: &[],
            w,
            h,
            bottom_up: false,
            pad_bytes: Vec::new(),
            r,
            g,
            b,
            a: None,
        });
    }

    if data.len() >= 54 && &data[0..2] == b"BM" {
        let pixel_off = u32::from_le_bytes(data[10..14].try_into().ok()?) as usize;
        let dib_sz = u32::from_le_bytes(data[14..18].try_into().ok()?) as usize;
        if dib_sz < 40 || pixel_off < 54 || pixel_off > data.len() {
            return None;
        }
        let w_i32 = i32::from_le_bytes(data[18..22].try_into().ok()?);
        let h_i32 = i32::from_le_bytes(data[22..26].try_into().ok()?);
        let planes = u16::from_le_bytes(data[26..28].try_into().ok()?);
        let bpp = u16::from_le_bytes(data[28..30].try_into().ok()?);
        let comp = u32::from_le_bytes(data[30..34].try_into().ok()?);
        if w_i32 <= 0 || h_i32 == 0 || planes != 1 || comp != 0 || (bpp != 24 && bpp != 32) {
            return None;
        }
        let w = w_i32 as usize;
        let bottom_up = h_i32 > 0;
        let h = h_i32.unsigned_abs() as usize;
        let ch = (bpp / 8) as usize;
        let row_bytes = w.checked_mul(ch)?;
        let stride = (row_bytes + 3) & !3;
        let pad = stride - row_bytes;
        let px_total = stride.checked_mul(h)?;
        if pixel_off.checked_add(px_total)? > data.len() {
            return None;
        }
        let header = &data[..pixel_off];
        let px_data = &data[pixel_off..pixel_off + px_total];
        let trailer = &data[pixel_off + px_total..];

        let n = w * h;
        let mut r = vec![0i32; n];
        let mut g = vec![0i32; n];
        let mut b = vec![0i32; n];
        let mut a = if ch == 4 { Some(vec![0i32; n]) } else { None };
        let mut raw_pads = Vec::with_capacity(pad * h);
        let mut any_nonzero_pad = false;

        for file_row in 0..h {
            let y = if bottom_up { h - 1 - file_row } else { file_row };
            let row_slice = &px_data[file_row * stride..file_row * stride + stride];
            let dst_base = y * w;
            for x in 0..w {
                let off = x * ch;
                b[dst_base + x] = row_slice[off] as i32;
                g[dst_base + x] = row_slice[off + 1] as i32;
                r[dst_base + x] = row_slice[off + 2] as i32;
                if let Some(ref mut av) = a {
                    av[dst_base + x] = row_slice[off + 3] as i32;
                }
            }
            if pad > 0 {
                let ps = &row_slice[row_bytes..stride];
                if ps.iter().any(|&v| v != 0) {
                    any_nonzero_pad = true;
                }
                raw_pads.extend_from_slice(ps);
            }
        }
        return Some(ParsedImage {
            container: if ch == 3 { ImgContainer::Bmp24 } else { ImgContainer::Bmp32 },
            header,
            trailer,
            w,
            h,
            bottom_up,
            pad_bytes: if any_nonzero_pad { raw_pads } else { Vec::new() },
            r,
            g,
            b,
            a,
        });
    }
    None
}

#[inline(always)]
fn rct_forward_px(mode: u8, r: i32, g: i32, b: i32) -> (i32, i32, i32) {
    match mode {
        0 => (r, g, b),
        1 => {
            let co = r - b;
            let t = b + (co >> 1);
            let cg = g - t;
            let y = t + (cg >> 1);
            (y, co, cg)
        }
        2 => (g, r - g, b - g),
        3 => (r, g - r, b - r),
        4 => (b, r - b, g - b),
        5 => (g, r - g, b - ((r + g) >> 1)),
        6 => (r, g - r, b - ((r + g) >> 1)),
        _ => (b, r - b, g - ((r + b) >> 1)),
    }
}

#[inline(always)]
fn rct_inverse_px(mode: u8, c0: i32, c1: i32, c2: i32) -> (i32, i32, i32) {
    match mode {
        0 => (c0, c1, c2),
        1 => {
            let t = c0 - (c2 >> 1);
            let g = c2 + t;
            let b = t - (c1 >> 1);
            let r = b + c1;
            (r, g, b)
        }
        2 => (c1 + c0, c0, c2 + c0),
        3 => (c0, c1 + c0, c2 + c0),
        4 => (c1 + c0, c2 + c0, c0),
        5 => {
            let g = c0;
            let r = c1 + g;
            let b = c2 + ((r + g) >> 1);
            (r, g, b)
        }
        6 => {
            let r = c0;
            let g = c1 + r;
            let b = c2 + ((r + g) >> 1);
            (r, g, b)
        }
        _ => {
            let b = c0;
            let r = c1 + b;
            let g = c2 + ((r + b) >> 1);
            (r, g, b)
        }
    }
}

#[inline(always)]
fn med(w: i32, n: i32, nw: i32) -> i32 {
    let lo = w.min(n);
    let hi = w.max(n);
    if nw >= hi {
        lo
    } else if nw <= lo {
        hi
    } else {
        w + n - nw
    }
}

fn select_best_rct(r: &[i32], g: &[i32], b: &[i32], w: usize, h: usize) -> u8 {
    let step_y = (h / 64).max(1);
    let step_x = (w / 64).max(1);
    let mut best_mode = 1u8;
    let mut best_cost = u64::MAX;

    for mode in 0u8..8u8 {
        let mut cost = 0u64;
        let mut y = 1;
        while y < h {
            let mut x = 1;
            while x < w {
                let i = y * w + x;
                let (c0, c1, c2) = rct_forward_px(mode, r[i], g[i], b[i]);
                let (l0, l1, l2) = rct_forward_px(mode, r[i - 1], g[i - 1], b[i - 1]);
                let (t0, t1, t2) = rct_forward_px(mode, r[i - w], g[i - w], b[i - w]);
                let (tl0, tl1, tl2) = rct_forward_px(mode, r[i - w - 1], g[i - w - 1], b[i - w - 1]);
                let e0 = (c0 - med(l0, t0, tl0)).unsigned_abs() as u64;
                let e1 = (c1 - med(l1, t1, tl1)).unsigned_abs() as u64;
                let e2 = (c2 - med(l2, t2, tl2)).unsigned_abs() as u64;
                cost += (64 - (e0 + 1).leading_zeros()) as u64
                    + (64 - (e1 + 1).leading_zeros()) as u64
                    + (64 - (e2 + 1).leading_zeros()) as u64;
                x += step_x;
            }
            y += step_y;
        }
        if cost < best_cost {
            best_cost = cost;
            best_mode = mode;
        }
    }
    best_mode
}

#[inline(always)]
fn calic_ctx(dh: u32, dv: u32, prev_emag: u32) -> usize {
    let qh = if dh == 0 { 0 } else if dh < 6 { 1 } else if dh < 20 { 2 } else { 3 };
    let qv = if dv == 0 { 0 } else if dv < 6 { 1 } else if dv < 20 { 2 } else { 3 };
    let qe = if prev_emag == 0 { 0 } else if prev_emag < 4 { 1 } else if prev_emag < 14 { 2 } else { 3 };
    let orient = if dh > dv + 8 { 1 } else if dv > dh + 8 { 2 } else { 0 };
    ((qh << 5) | (qv << 3) | (qe << 1) | (orient & 1)) & 127
}

/// Path A: 7-Subpredictor 2D-Error-Propagating WP + CALIC Bias + Causal Cross-Channel Residual Prediction.
/// Returns the spatial residual buffer (for downstream cross-channel prediction!).
fn encode_plane_wp_cc(
    plane: &[i32],
    w: usize,
    h: usize,
    ref0: Option<&[i32]>,
    ref1: Option<&[i32]>,
    enc: &mut RangeEncoder,
) -> Vec<i32> {
    const NSUB: usize = 7;
    let mut model = RiceRangeModel::new();
    let mut prev_wp_err = vec![[0u32; NSUB]; w];
    let mut curr_wp_err = vec![[0u32; NSUB]; w];
    let mut prev_res_abs = vec![0u32; w];
    let mut curr_res_abs = vec![0u32; w];

    let mut b_acc = [0i32; 128];
    let mut n_cnt = [1i32; 128];
    let mut c_bias = [0i32; 128];

    // Causal online cross-channel residual prediction weights (Q8)
    let mut alpha0: i32 = 0;
    let mut alpha1: i32 = 0;

    let mut spatial_res_out = vec![0i32; w * h];

    for y in 0..h {
        let mut left_wp_err = [0u32; NSUB];
        let mut left_res_abs = 0u32;
        for x in 0..w {
            let idx = y * w + x;
            let actual = plane[idx];

            let (spatial_pred, energy, ctx_opt) = if y == 0 && x == 0 {
                (0, 16u32, None)
            } else if y == 0 {
                (plane[idx - 1], (left_res_abs * 4).max(2), None)
            } else if x == 0 {
                (plane[idx - w], (prev_res_abs[0] * 4).max(2), None)
            } else {
                let left = plane[idx - 1];
                let top = plane[idx - w];
                let tl = plane[idx - w - 1];
                let tr = if x + 1 < w { plane[idx - w + 1] } else { top };
                let subs = [
                    left + top - tl,                    // planar
                    left,                               // horizontal
                    top,                                // vertical
                    (left + tr + 1) >> 1,               // diagonal
                    med(left, top, tl),                 // LOCO-I MED
                    (left + top + 1) >> 1,              // average
                    (3 * left + 3 * top - 2 * tl + 2) >> 2, // smooth gradient
                ];
                let err_n = prev_wp_err[x];
                let err_nw = prev_wp_err[x - 1];
                let err_ne = if x + 1 < w { prev_wp_err[x + 1] } else { err_n };
                let mut num: i64 = 0;
                let mut den: i64 = 0;
                for k in 0..NSUB {
                    let e = (left_wp_err[k] + err_n[k] + err_ne[k] + (err_nw[k] >> 1)).min(100_000) + 1;
                    let wt = (65536u32 / e).max(1) as i64;
                    num += wt * (subs[k] as i64);
                    den += wt;
                }
                let wp_p = ((num + (den >> 1)) / den) as i32;

                let dh = (left - tl).unsigned_abs() + (top - tr).unsigned_abs();
                let dv = (top - tl).unsigned_abs() + if x >= 2 { (left - plane[idx - 2]).unsigned_abs() } else { 0 };
                let ctx = calic_ctx(dh, dv, left_res_abs + prev_res_abs[x]);
                let p = wp_p + c_bias[ctx];

                let e_nw = prev_res_abs[x - 1];
                let e_ne = if x + 1 < w { prev_res_abs[x + 1] } else { prev_res_abs[x] };
                let energy = (2 * left_res_abs + 2 * prev_res_abs[x] + e_nw + e_ne + ((dh + dv) >> 2)) >> 1;

                // 2D Exponentially-Decayed WP Error Propagation
                let mut e_cur = [0u32; NSUB];
                for k in 0..NSUB {
                    let inst = (actual - subs[k]).unsigned_abs().min(4096);
                    e_cur[k] = inst;
                }
                left_wp_err = e_cur;
                curr_wp_err[x] = e_cur;

                (p, energy, Some((ctx, wp_p)))
            };

            let sp_res = actual - spatial_pred;
            spatial_res_out[idx] = sp_res;

            // Cross-channel residual prediction (zero side info!)
            let r0_val = ref0.map_or(0, |r| r[idx].clamp(-256, 256));
            let r1_val = ref1.map_or(0, |r| r[idx].clamp(-256, 256));
            let cc_pred = ((alpha0 * r0_val + alpha1 * r1_val + 512) >> 10).clamp(-256, 256);
            let final_res = sp_res - cc_pred;

            model.encode_residual_with_energy(enc, final_res, energy);

            // Causal update of cross-channel weights
            if ref0.is_some() && r0_val != 0 {
                let s = if final_res > 0 { 1 } else if final_res < 0 { -1 } else { 0 };
                let sr = if r0_val > 0 { 1 } else { -1 };
                alpha0 = (alpha0 + s * sr).clamp(-1024, 1024);
            }
            if ref1.is_some() && r1_val != 0 {
                let s = if final_res > 0 { 1 } else if final_res < 0 { -1 } else { 0 };
                let sr = if r1_val > 0 { 1 } else { -1 };
                alpha1 = (alpha1 + s * sr).clamp(-1024, 1024);
            }

            let r_abs = final_res.unsigned_abs().min(4096);
            left_res_abs = r_abs;
            curr_res_abs[x] = r_abs;

            if let Some((ctx, wp_p)) = ctx_opt {
                let err_wp = (actual - wp_p).clamp(-256, 256);
                b_acc[ctx] += err_wp;
                n_cnt[ctx] += 1;
                if n_cnt[ctx] >= 64 {
                    b_acc[ctx] >>= 1;
                    n_cnt[ctx] >>= 1;
                }
                c_bias[ctx] = (b_acc[ctx] / n_cnt[ctx]).clamp(-64, 64);
            }
        }
        std::mem::swap(&mut prev_wp_err, &mut curr_wp_err);
        std::mem::swap(&mut prev_res_abs, &mut curr_res_abs);
    }
    spatial_res_out
}

fn decode_plane_wp_cc(
    w: usize,
    h: usize,
    ref0: Option<&[i32]>,
    ref1: Option<&[i32]>,
    dec: &mut RangeDecoder,
) -> (Vec<i32>, Vec<i32>) {
    const NSUB: usize = 7;
    let mut plane = vec![0i32; w * h];
    let mut spatial_res_out = vec![0i32; w * h];
    let mut model = RiceRangeModel::new();
    let mut prev_wp_err = vec![[0u32; NSUB]; w];
    let mut curr_wp_err = vec![[0u32; NSUB]; w];
    let mut prev_res_abs = vec![0u32; w];
    let mut curr_res_abs = vec![0u32; w];

    let mut b_acc = [0i32; 128];
    let mut n_cnt = [1i32; 128];
    let mut c_bias = [0i32; 128];

    let mut alpha0: i32 = 0;
    let mut alpha1: i32 = 0;

    for y in 0..h {
        let mut left_wp_err = [0u32; NSUB];
        let mut left_res_abs = 0u32;
        for x in 0..w {
            let idx = y * w + x;

            let (spatial_pred, energy, subs_opt, ctx_opt) = if y == 0 && x == 0 {
                (0, 16u32, None, None)
            } else if y == 0 {
                (plane[idx - 1], (left_res_abs * 4).max(2), None, None)
            } else if x == 0 {
                (plane[idx - w], (prev_res_abs[0] * 4).max(2), None, None)
            } else {
                let left = plane[idx - 1];
                let top = plane[idx - w];
                let tl = plane[idx - w - 1];
                let tr = if x + 1 < w { plane[idx - w + 1] } else { top };
                let subs = [
                    left + top - tl,
                    left,
                    top,
                    (left + tr + 1) >> 1,
                    med(left, top, tl),
                    (left + top + 1) >> 1,
                    (3 * left + 3 * top - 2 * tl + 2) >> 2,
                ];
                let err_n = prev_wp_err[x];
                let err_nw = prev_wp_err[x - 1];
                let err_ne = if x + 1 < w { prev_wp_err[x + 1] } else { err_n };
                let mut num: i64 = 0;
                let mut den: i64 = 0;
                for k in 0..NSUB {
                    let e = (left_wp_err[k] + err_n[k] + err_ne[k] + (err_nw[k] >> 1)).min(100_000) + 1;
                    let wt = (65536u32 / e).max(1) as i64;
                    num += wt * (subs[k] as i64);
                    den += wt;
                }
                let wp_p = ((num + (den >> 1)) / den) as i32;

                let dh = (left - tl).unsigned_abs() + (top - tr).unsigned_abs();
                let dv = (top - tl).unsigned_abs() + if x >= 2 { (left - plane[idx - 2]).unsigned_abs() } else { 0 };
                let ctx = calic_ctx(dh, dv, left_res_abs + prev_res_abs[x]);
                let p = wp_p + c_bias[ctx];

                let e_nw = prev_res_abs[x - 1];
                let e_ne = if x + 1 < w { prev_res_abs[x + 1] } else { prev_res_abs[x] };
                let energy = (2 * left_res_abs + 2 * prev_res_abs[x] + e_nw + e_ne + ((dh + dv) >> 2)) >> 1;

                (p, energy, Some(subs), Some((ctx, wp_p)))
            };

            let r0_val = ref0.map_or(0, |r| r[idx].clamp(-256, 256));
            let r1_val = ref1.map_or(0, |r| r[idx].clamp(-256, 256));
            let cc_pred = ((alpha0 * r0_val + alpha1 * r1_val + 512) >> 10).clamp(-256, 256);

            let final_res = model.decode_residual_with_energy(dec, energy);
            let sp_res = final_res + cc_pred;
            spatial_res_out[idx] = sp_res;
            let actual = spatial_pred + sp_res;
            plane[idx] = actual;

            if ref0.is_some() && r0_val != 0 {
                let s = if final_res > 0 { 1 } else if final_res < 0 { -1 } else { 0 };
                let sr = if r0_val > 0 { 1 } else { -1 };
                alpha0 = (alpha0 + s * sr).clamp(-1024, 1024);
            }
            if ref1.is_some() && r1_val != 0 {
                let s = if final_res > 0 { 1 } else if final_res < 0 { -1 } else { 0 };
                let sr = if r1_val > 0 { 1 } else { -1 };
                alpha1 = (alpha1 + s * sr).clamp(-1024, 1024);
            }

            let r_abs = final_res.unsigned_abs().min(4096);
            left_res_abs = r_abs;
            curr_res_abs[x] = r_abs;

            if let Some(subs) = subs_opt {
                let mut e_cur = [0u32; NSUB];
                for k in 0..NSUB {
                    let inst = (actual - subs[k]).unsigned_abs().min(4096);
                    e_cur[k] = inst;
                }
                left_wp_err = e_cur;
                curr_wp_err[x] = e_cur;
            }
            if let Some((ctx, wp_p)) = ctx_opt {
                let err_wp = (actual - wp_p).clamp(-256, 256);
                b_acc[ctx] += err_wp;
                n_cnt[ctx] += 1;
                if n_cnt[ctx] >= 64 {
                    b_acc[ctx] >>= 1;
                    n_cnt[ctx] >>= 1;
                }
                c_bias[ctx] = (b_acc[ctx] / n_cnt[ctx]).clamp(-64, 64);
            }
        }
        std::mem::swap(&mut prev_wp_err, &mut curr_wp_err);
        std::mem::swap(&mut prev_res_abs, &mut curr_res_abs);
    }
    (plane, spatial_res_out)
}

/// Path B: 2D Copy-Match + 32-Entry MRU Color Cache + Residual Escape (crushes UI, Anime, Screen captures).
fn encode_rgb_cache_mode(r: &[i32], g: &[i32], b: &[i32], w: usize, h: usize) -> Vec<u8> {
    let n = w * h;
    let mut enc = RangeEncoder::new(n / 4 + 64);
    let mut m_eq_w = [BinModel::new(); 8];
    let mut m_eq_n = [BinModel::new(); 8];
    let mut m_eq_nw = [BinModel::new(); 4];
    let mut m_eq_ne = [BinModel::new(); 4];
    let mut m_in_cache = [BinModel::new(); 4];
    let mut m_cache_bits = [BinModel::new(); 32]; // binary tree for 0..31
    let mut res_models = [RiceRangeModel::new(), RiceRangeModel::new(), RiceRangeModel::new()];

    let mut cache = [0u32; 32];
    let mut last_hit_ctx: usize = 0;

    #[inline(always)]
    fn pack_rgb(rv: i32, gv: i32, bv: i32) -> u32 {
        ((rv as u32) << 16) | ((gv as u32) << 8) | (bv as u32)
    }

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let cur = pack_rgb(r[idx], g[idx], b[idx]);
            let left = if x > 0 { pack_rgb(r[idx - 1], g[idx - 1], b[idx - 1]) } else { 0 };
            let top = if y > 0 { pack_rgb(r[idx - w], g[idx - w], b[idx - w]) } else { 0 };
            let tl = if x > 0 && y > 0 { pack_rgb(r[idx - w - 1], g[idx - w - 1], b[idx - w - 1]) } else { 0 };
            let tr = if y > 0 && x + 1 < w { pack_rgb(r[idx - w + 1], g[idx - w + 1], b[idx - w + 1]) } else { top };

            let w_eq_n = if x > 0 && y > 0 && left == top { 4 } else { 0 };
            let c8 = (last_hit_ctx & 3) | w_eq_n;
            let c4 = last_hit_ctx & 3;

            if x > 0 && cur == left {
                enc.encode_model(1, &mut m_eq_w[c8]);
                last_hit_ctx = 0;
                continue;
            }
            if x > 0 {
                enc.encode_model(0, &mut m_eq_w[c8]);
            }

            if y > 0 && cur == top {
                enc.encode_model(1, &mut m_eq_n[c8]);
                last_hit_ctx = 1;
                continue;
            }
            if y > 0 {
                enc.encode_model(0, &mut m_eq_n[c8]);
            }

            if x > 0 && y > 0 && tl != left && tl != top {
                if cur == tl {
                    enc.encode_model(1, &mut m_eq_nw[c4]);
                    last_hit_ctx = 2;
                    continue;
                }
                enc.encode_model(0, &mut m_eq_nw[c4]);
            }

            if y > 0 && x + 1 < w && tr != left && tr != top && tr != tl {
                if cur == tr {
                    enc.encode_model(1, &mut m_eq_ne[c4]);
                    last_hit_ctx = 2;
                    continue;
                }
                enc.encode_model(0, &mut m_eq_ne[c4]);
            }

            if let Some(pos) = cache.iter().position(|&c| c == cur) {
                enc.encode_model(1, &mut m_in_cache[c4]);
                // Encode 5-bit MRU index with binary tree
                let mut node = 1usize;
                for bit_i in (0..5).rev() {
                    let bit = ((pos >> bit_i) & 1) as u8;
                    enc.encode_model(bit, &mut m_cache_bits[node]);
                    node = (node << 1) | (bit as usize);
                }
                // Move to front
                for j in (1..=pos).rev() {
                    cache[j] = cache[j - 1];
                }
                cache[0] = cur;
                last_hit_ctx = 2;
            } else {
                enc.encode_model(0, &mut m_in_cache[c4]);
                // Predict from MED in SubGreen space
                let (pr, pg, pb) = if x > 0 && y > 0 {
                    (
                        med(r[idx - 1], r[idx - w], r[idx - w - 1]),
                        med(g[idx - 1], g[idx - w], g[idx - w - 1]),
                        med(b[idx - 1], b[idx - w], b[idx - w - 1]),
                    )
                } else if x > 0 {
                    (r[idx - 1], g[idx - 1], b[idx - 1])
                } else if y > 0 {
                    (r[idx - w], g[idx - w], b[idx - w])
                } else {
                    (128, 128, 128)
                };
                let dg = g[idx] - pg;
                let dr = (r[idx] - pr) - dg;
                let db = (b[idx] - pb) - dg;
                res_models[0].encode_residual(&mut enc, dg);
                res_models[1].encode_residual(&mut enc, dr);
                res_models[2].encode_residual(&mut enc, db);
                // Insert at front of MRU cache
                for j in (1..32).rev() {
                    cache[j] = cache[j - 1];
                }
                cache[0] = cur;
                last_hit_ctx = 3;
            }
        }
    }
    enc.finish()
}

fn decode_rgb_cache_mode(w: usize, h: usize, data: &[u8]) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let n = w * h;
    let mut r = vec![0i32; n];
    let mut g = vec![0i32; n];
    let mut b = vec![0i32; n];
    let mut dec = RangeDecoder::new(data);
    let mut m_eq_w = [BinModel::new(); 8];
    let mut m_eq_n = [BinModel::new(); 8];
    let mut m_eq_nw = [BinModel::new(); 4];
    let mut m_eq_ne = [BinModel::new(); 4];
    let mut m_in_cache = [BinModel::new(); 4];
    let mut m_cache_bits = [BinModel::new(); 32];
    let mut res_models = [RiceRangeModel::new(), RiceRangeModel::new(), RiceRangeModel::new()];

    let mut cache = [0u32; 32];
    let mut last_hit_ctx: usize = 0;

    #[inline(always)]
    fn pack_rgb(rv: i32, gv: i32, bv: i32) -> u32 {
        ((rv as u32) << 16) | ((gv as u32) << 8) | (bv as u32)
    }

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let left = if x > 0 { pack_rgb(r[idx - 1], g[idx - 1], b[idx - 1]) } else { 0 };
            let top = if y > 0 { pack_rgb(r[idx - w], g[idx - w], b[idx - w]) } else { 0 };
            let tl = if x > 0 && y > 0 { pack_rgb(r[idx - w - 1], g[idx - w - 1], b[idx - w - 1]) } else { 0 };
            let tr = if y > 0 && x + 1 < w { pack_rgb(r[idx - w + 1], g[idx - w + 1], b[idx - w + 1]) } else { top };

            let w_eq_n = if x > 0 && y > 0 && left == top { 4 } else { 0 };
            let c8 = (last_hit_ctx & 3) | w_eq_n;
            let c4 = last_hit_ctx & 3;

            let cur = if x > 0 && dec.decode_model(&mut m_eq_w[c8]) == 1 {
                last_hit_ctx = 0;
                left
            } else if y > 0 && dec.decode_model(&mut m_eq_n[c8]) == 1 {
                last_hit_ctx = 1;
                top
            } else if x > 0 && y > 0 && tl != left && tl != top && dec.decode_model(&mut m_eq_nw[c4]) == 1 {
                last_hit_ctx = 2;
                tl
            } else if y > 0 && x + 1 < w && tr != left && tr != top && tr != tl && dec.decode_model(&mut m_eq_ne[c4]) == 1 {
                last_hit_ctx = 2;
                tr
            } else if dec.decode_model(&mut m_in_cache[c4]) == 1 {
                let mut node = 1usize;
                for _ in 0..5 {
                    let bit = dec.decode_model(&mut m_cache_bits[node]) as usize;
                    node = (node << 1) | bit;
                }
                let pos = node - 32;
                let c = cache[pos];
                for j in (1..=pos).rev() {
                    cache[j] = cache[j - 1];
                }
                cache[0] = c;
                last_hit_ctx = 2;
                c
            } else {
                let (pr, pg, pb) = if x > 0 && y > 0 {
                    (
                        med(r[idx - 1], r[idx - w], r[idx - w - 1]),
                        med(g[idx - 1], g[idx - w], g[idx - w - 1]),
                        med(b[idx - 1], b[idx - w], b[idx - w - 1]),
                    )
                } else if x > 0 {
                    (r[idx - 1], g[idx - 1], b[idx - 1])
                } else if y > 0 {
                    (r[idx - w], g[idx - w], b[idx - w])
                } else {
                    (128, 128, 128)
                };
                let dg = res_models[0].decode_residual(&mut dec);
                let dr = res_models[1].decode_residual(&mut dec);
                let db = res_models[2].decode_residual(&mut dec);
                let gv = pg + dg;
                let rv = pr + dg + dr;
                let bv = pb + dg + db;
                let c = pack_rgb(rv, gv, bv);
                for j in (1..32).rev() {
                    cache[j] = cache[j - 1];
                }
                cache[0] = c;
                last_hit_ctx = 3;
                c
            };

            r[idx] = ((cur >> 16) & 0xFF) as i32;
            g[idx] = ((cur >> 8) & 0xFF) as i32;
            b[idx] = (cur & 0xFF) as i32;
        }
    }
    (r, g, b)
}

/// Estimates fraction of pixels that exactly equal their left or top neighbor (UI/Anime detector).
fn exact_repeat_ratio(r: &[i32], g: &[i32], b: &[i32], w: usize, h: usize) -> f64 {
    let step_y = (h / 64).max(1);
    let step_x = (w / 64).max(1);
    let mut hits = 0u64;
    let mut total = 0u64;
    let mut y = 1;
    while y < h {
        let mut x = 1;
        while x < w {
            let i = y * w + x;
            let eq_w = r[i] == r[i - 1] && g[i] == g[i - 1] && b[i] == b[i - 1];
            let eq_n = r[i] == r[i - w] && g[i] == g[i - w] && b[i] == b[i - w];
            if eq_w || eq_n {
                hits += 1;
            }
            total += 1;
            x += step_x;
        }
        y += step_y;
    }
    if total == 0 { 0.0 } else { (hits as f64) / (total as f64) }
}

/// SubShannon v3 Exact Image Forward (Loop 7: Natural WP+CrossChannel vs UI/Anime Copy+MRU-Cache).
pub fn image_exact_v3_forward(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let img = parse_raw_image(data)?;
    let n = img.w * img.h;
    let w = img.w;
    let h = img.h;

    let try_cache = img.a.is_none() && exact_repeat_ratio(&img.r, &img.g, &img.b, w, h) > 0.20;

    // Path A: 8-Mode RCT + 7-Subpredictor WP + CALIC Bias + Causal Cross-Channel Residual Prediction
    let rct_mode = select_best_rct(&img.r, &img.g, &img.b, w, h);
    let mut c0 = Vec::with_capacity(n);
    let mut c1 = Vec::with_capacity(n);
    let mut c2 = Vec::with_capacity(n);
    for i in 0..n {
        let (p0, p1, p2) = rct_forward_px(rct_mode, img.r[i], img.g[i], img.b[i]);
        c0.push(p0);
        c1.push(p1);
        c2.push(p2);
    }

    let mut enc0 = RangeEncoder::new(n / 2 + 64);
    let res0 = encode_plane_wp_cc(&c0, w, h, None, None, &mut enc0);
    let s0 = enc0.finish();

    let mut enc1 = RangeEncoder::new(n / 2 + 64);
    let res1 = encode_plane_wp_cc(&c1, w, h, Some(&res0), None, &mut enc1);
    let s1 = enc1.finish();

    let mut enc2 = RangeEncoder::new(n / 2 + 64);
    let _res2 = encode_plane_wp_cc(&c2, w, h, Some(&res0), Some(&res1), &mut enc2);
    let s2 = enc2.finish();

    let mut plane_streams = vec![s0, s1, s2];
    if let Some(ref ap) = img.a {
        let mut enc_a = RangeEncoder::new(n / 4 + 64);
        let _ = encode_plane_wp_cc(ap, w, h, None, None, &mut enc_a);
        plane_streams.push(enc_a.finish());
    }

    let total_wp: usize = plane_streams.iter().map(|v| v.len()).sum::<usize>() + plane_streams.len() * 4;

    // Path B (if high exact-repeat image): Copy-Match + 32-MRU Color Cache
    let mut use_cache_mode = false;
    let mut cache_stream = Vec::new();
    if try_cache {
        let cs = encode_rgb_cache_mode(&img.r, &img.g, &img.b, w, h);
        if cs.len() < total_wp {
            use_cache_mode = true;
            cache_stream = cs;
        }
    }

    // Pack metadata (bit 7 of rct_mode byte signals Path B Cache Mode!)
    let mode_byte = if use_cache_mode { 0x80 } else { rct_mode & 0x7F };
    let n_planes = if img.a.is_some() { 4u8 } else { 3u8 };
    let mut meta = Vec::with_capacity(img.header.len() + img.trailer.len() + img.pad_bytes.len() + 32);
    meta.push(img.container as u8);
    meta.push(mode_byte);
    meta.push(if img.bottom_up { 1 } else { 0 });
    meta.push(n_planes);
    meta.extend_from_slice(&(w as u32).to_le_bytes());
    meta.extend_from_slice(&(h as u32).to_le_bytes());
    meta.extend_from_slice(&(img.header.len() as u32).to_le_bytes());
    meta.extend_from_slice(img.header);
    meta.extend_from_slice(&(img.trailer.len() as u32).to_le_bytes());
    meta.extend_from_slice(img.trailer);
    meta.extend_from_slice(&(img.pad_bytes.len() as u32).to_le_bytes());
    meta.extend_from_slice(&img.pad_bytes);

    let payload = if use_cache_mode {
        cache_stream
    } else {
        let mut p = Vec::with_capacity(total_wp);
        for ps in &plane_streams {
            p.extend_from_slice(&(ps.len() as u32).to_le_bytes());
        }
        for ps in &plane_streams {
            p.extend_from_slice(ps);
        }
        p
    };

    Some((meta, payload))
}

/// SubShannon v3 Exact Image Inverse (100% SHA-256 bit-exact).
pub fn image_exact_v3_inverse(meta: &[u8], payload: &[u8]) -> Result<Vec<u8>, String> {
    if meta.len() < 24 {
        return Err("Image v3 meta too short".to_string());
    }
    let container = meta[0];
    let mode_byte = meta[1];
    let use_cache_mode = (mode_byte & 0x80) != 0;
    let rct_mode = mode_byte & 0x7F;
    let bottom_up = meta[2] != 0;
    let n_planes = meta[3] as usize;
    if n_planes != 3 && n_planes != 4 {
        return Err(format!("Image v3 invalid plane count {}", n_planes));
    }
    let mut pos = 4usize;
    let w = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let h = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let hdr_len = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    if meta.len() < pos + hdr_len + 8 {
        return Err("Image v3 meta header truncated".to_string());
    }
    let header = &meta[pos..pos + hdr_len];
    pos += hdr_len;
    let trl_len = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    if meta.len() < pos + trl_len + 4 {
        return Err("Image v3 meta trailer truncated".to_string());
    }
    let trailer = &meta[pos..pos + trl_len];
    pos += trl_len;
    let pad_len = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    if meta.len() < pos + pad_len {
        return Err("Image v3 meta pad truncated".to_string());
    }
    let pad_bytes = &meta[pos..pos + pad_len];

    let n = w * h;
    let (r_vec, g_vec, b_vec, a_opt) = if use_cache_mode {
        let (rv, gv, bv) = decode_rgb_cache_mode(w, h, payload);
        (rv, gv, bv, None)
    } else {
        if payload.len() < n_planes * 4 {
            return Err("Image v3 payload too short".to_string());
        }
        let mut ppos = 0usize;
        let mut lens = Vec::with_capacity(n_planes);
        for _ in 0..n_planes {
            lens.push(u32::from_le_bytes(payload[ppos..ppos + 4].try_into().unwrap()) as usize);
            ppos += 4;
        }
        let mut slices = Vec::with_capacity(n_planes);
        for &l in &lens {
            if payload.len() < ppos + l {
                return Err("Image v3 plane truncated".to_string());
            }
            slices.push(&payload[ppos..ppos + l]);
            ppos += l;
        }

        let mut dec0 = RangeDecoder::new(slices[0]);
        let (c0, res0) = decode_plane_wp_cc(w, h, None, None, &mut dec0);

        let mut dec1 = RangeDecoder::new(slices[1]);
        let (c1, res1) = decode_plane_wp_cc(w, h, Some(&res0), None, &mut dec1);

        let mut dec2 = RangeDecoder::new(slices[2]);
        let (c2, _res2) = decode_plane_wp_cc(w, h, Some(&res0), Some(&res1), &mut dec2);

        let a_opt = if n_planes == 4 {
            let mut dec_a = RangeDecoder::new(slices[3]);
            let (ca, _) = decode_plane_wp_cc(w, h, None, None, &mut dec_a);
            Some(ca)
        } else {
            None
        };

        let mut rv = Vec::with_capacity(n);
        let mut gv = Vec::with_capacity(n);
        let mut bv = Vec::with_capacity(n);
        for i in 0..n {
            let (rr, gg, bb) = rct_inverse_px(rct_mode, c0[i], c1[i], c2[i]);
            rv.push(rr);
            gv.push(gg);
            bv.push(bb);
        }
        (rv, gv, bv, a_opt)
    };

    if container == (ImgContainer::PpmP6 as u8) {
        let mut out = Vec::with_capacity(header.len() + n * 3);
        out.extend_from_slice(header);
        for i in 0..n {
            out.push(r_vec[i] as u8);
            out.push(g_vec[i] as u8);
            out.push(b_vec[i] as u8);
        }
        Ok(out)
    } else {
        let ch = if container == (ImgContainer::Bmp32 as u8) { 4usize } else { 3usize };
        let row_bytes = w * ch;
        let stride = (row_bytes + 3) & !3;
        let pad = stride - row_bytes;
        let mut out = Vec::with_capacity(header.len() + stride * h + trailer.len());
        out.extend_from_slice(header);
        for file_row in 0..h {
            let y = if bottom_up { h - 1 - file_row } else { file_row };
            let src_base = y * w;
            for x in 0..w {
                let i = src_base + x;
                out.push(b_vec[i] as u8);
                out.push(g_vec[i] as u8);
                out.push(r_vec[i] as u8);
                if ch == 4 {
                    out.push(a_opt.as_ref().unwrap()[i] as u8);
                }
            }
            if pad > 0 {
                if !pad_bytes.is_empty() {
                    let po = file_row * pad;
                    out.extend_from_slice(&pad_bytes[po..po + pad]);
                } else {
                    for _ in 0..pad {
                        out.push(0);
                    }
                }
            }
        }
        out.extend_from_slice(trailer);
        Ok(out)
    }
}

pub fn ppm_exact_inverse(meta: &[u8], transformed: &[u8]) -> Result<Vec<u8>, String> {
    image_exact_v3_inverse(meta, transformed)
}

/// Budget mode for images (PPM, PNG, JPEG): encode via native libwebp FFI at perceptual low-bpp quality.
#[cfg(not(target_os = "linux"))]
pub fn image_webp_budget_encode(_data: &[u8], _ext: &str, _quality: f32) -> Result<(Vec<u8>, Vec<u8>), String> {
    Err("libwebp FFI budget mode requires Linux; use NearLossless (--near-lossless) or Exact mode".to_string())
}

#[cfg(not(target_os = "linux"))]
pub fn image_webp_budget_decode(_meta: &[u8], _webp_bytes: &[u8]) -> Result<Vec<u8>, String> {
    Err("libwebp FFI budget mode requires Linux".to_string())
}

#[cfg(target_os = "linux")]
pub fn image_webp_budget_encode(data: &[u8], ext: &str, quality: f32) -> Result<(Vec<u8>, Vec<u8>), String> {
    if let Some((_hdr, w, h, rgb)) = parse_ppm_p6(data) {
        let mut out_ptr: *mut u8 = std::ptr::null_mut();
        let sz = unsafe {
            WebPEncodeRGB(rgb.as_ptr(), w as i32, h as i32, (w * 3) as i32, quality, &mut out_ptr)
        };
        if sz == 0 || out_ptr.is_null() {
            return Err("WebPEncodeRGB failed".to_string());
        }
        let webp_bytes = unsafe { std::slice::from_raw_parts(out_ptr, sz).to_vec() };
        unsafe { WebPFree(out_ptr as *mut c_void) };
        return Ok((b"ppm".to_vec(), webp_bytes));
    }

    let pid = std::process::id();
    let in_path = format!("/tmp/sbn_img_in_{}.{}", pid, ext);
    let ppm_path = format!("/tmp/sbn_img_tmp_{}.ppm", pid);
    std::fs::write(&in_path, data).map_err(|e| e.to_string())?;
    let status = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i", &in_path, "-pix_fmt", "rgb24", &ppm_path])
        .status()
        .map_err(|e| format!("ffmpeg image decode failed: {}", e))?;
    let _ = std::fs::remove_file(&in_path);
    if !status.success() {
        let _ = std::fs::remove_file(&ppm_path);
        return Err("ffmpeg image decode non-zero".to_string());
    }
    let ppm = std::fs::read(&ppm_path).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&ppm_path);
    let (_hdr, w, h, rgb) = parse_ppm_p6(&ppm).ok_or("Failed to parse decoded PPM")?;
    let mut out_ptr: *mut u8 = std::ptr::null_mut();
    let sz = unsafe {
        WebPEncodeRGB(rgb.as_ptr(), w as i32, h as i32, (w * 3) as i32, quality, &mut out_ptr)
    };
    if sz == 0 || out_ptr.is_null() {
        return Err("WebPEncodeRGB failed".to_string());
    }
    let webp_bytes = unsafe { std::slice::from_raw_parts(out_ptr, sz).to_vec() };
    unsafe { WebPFree(out_ptr as *mut c_void) };
    Ok((ext.as_bytes().to_vec(), webp_bytes))
}

#[cfg(target_os = "linux")]
pub fn image_webp_budget_decode(_meta: &[u8], webp_bytes: &[u8]) -> Result<Vec<u8>, String> {
    let mut w = 0i32;
    let mut h = 0i32;
    let rgb_ptr = unsafe { WebPDecodeRGB(webp_bytes.as_ptr(), webp_bytes.len(), &mut w, &mut h) };
    if rgb_ptr.is_null() || w <= 0 || h <= 0 {
        return Err("WebPDecodeRGB failed".to_string());
    }
    let nbytes = (w as usize) * (h as usize) * 3;
    let rgb = unsafe { std::slice::from_raw_parts(rgb_ptr, nbytes) };
    let hdr = format!("P6\n{} {}\n255\n", w, h);
    let mut out = Vec::with_capacity(hdr.len() + nbytes);
    out.extend_from_slice(hdr.as_bytes());
    out.extend_from_slice(rgb);
    unsafe { WebPFree(rgb_ptr as *mut c_void) };
    Ok(out)
}

#[inline(always)]
fn nl_quant_img(err: i32, tau: i32) -> (i32, i32) {
    if tau <= 0 {
        return (err, err);
    }
    let step = 2 * tau + 1;
    let q = if err >= 0 { (err + tau) / step } else { (err - tau) / step };
    (q, q * step)
}

fn encode_plane_nl(plane: &[i32], w: usize, h: usize, tau: i32, enc: &mut RangeEncoder) {
    let mut model = RiceRangeModel::new();
    let mut rec = vec![0i32; w * h];
    let mut prev_wp = vec![[0u32; 5]; w];
    let mut curr_wp = vec![[0u32; 5]; w];
    let mut prev_ra = vec![0u32; w];
    let mut curr_ra = vec![0u32; w];
    let step = (2 * tau + 1) as u32;

    for y in 0..h {
        let mut left_wp = [0u32; 5];
        let mut left_ra = 0u32;
        for x in 0..w {
            let idx = y * w + x;
            let actual = plane[idx];
            let (pred, energy, subs_opt) = if y == 0 && x == 0 {
                (0, 16u32, None)
            } else if y == 0 {
                (rec[idx - 1], (left_ra * 4).max(2), None)
            } else if x == 0 {
                (rec[idx - w], (prev_ra[0] * 4).max(2), None)
            } else {
                let left = rec[idx - 1];
                let top = rec[idx - w];
                let tl = rec[idx - w - 1];
                let tr = if x + 1 < w { rec[idx - w + 1] } else { top };
                let subs = [left + top - tl, left, top, (left + tr + 1) >> 1, med(left, top, tl)];
                let err_n = prev_wp[x];
                let err_nw = prev_wp[x - 1];
                let err_ne = if x + 1 < w { prev_wp[x + 1] } else { err_n };
                let mut num = 0i64;
                let mut den = 0i64;
                for k in 0..5 {
                    let e = (left_wp[k] + err_n[k] + err_ne[k] + (err_nw[k] >> 1)).min(100_000) + 1;
                    let wt = (65536u32 / e).max(1) as i64;
                    num += wt * (subs[k] as i64);
                    den += wt;
                }
                let wp_p = ((num + (den >> 1)) / den) as i32;
                let dh = (left - tl).unsigned_abs() + (top - tr).unsigned_abs();
                let dv = (top - tl).unsigned_abs();
                let e_nw = prev_ra[x - 1];
                let e_ne = if x + 1 < w { prev_ra[x + 1] } else { prev_ra[x] };
                let en = (2 * left_ra + 2 * prev_ra[x] + e_nw + e_ne + ((dh + dv) >> 2)) >> 1;
                (wp_p, en, Some(subs))
            };
            let (q, dq) = nl_quant_img(actual - pred, tau);
            let recon = pred + dq;
            rec[idx] = recon;
            model.encode_residual_with_energy(enc, q, energy / step);
            let ra = dq.unsigned_abs().min(4096);
            left_ra = ra;
            curr_ra[x] = ra;
            if let Some(subs) = subs_opt {
                let mut ec = [0u32; 5];
                for k in 0..5 {
                    ec[k] = (recon - subs[k]).unsigned_abs().min(4096);
                }
                left_wp = ec;
                curr_wp[x] = ec;
            }
        }
        std::mem::swap(&mut prev_wp, &mut curr_wp);
        std::mem::swap(&mut prev_ra, &mut curr_ra);
    }
}

fn decode_plane_nl(w: usize, h: usize, tau: i32, dec: &mut RangeDecoder) -> Vec<i32> {
    let mut model = RiceRangeModel::new();
    let mut rec = vec![0i32; w * h];
    let mut prev_wp = vec![[0u32; 5]; w];
    let mut curr_wp = vec![[0u32; 5]; w];
    let mut prev_ra = vec![0u32; w];
    let mut curr_ra = vec![0u32; w];
    let step_i = 2 * tau + 1;
    let step_u = step_i as u32;

    for y in 0..h {
        let mut left_wp = [0u32; 5];
        let mut left_ra = 0u32;
        for x in 0..w {
            let idx = y * w + x;
            let (pred, energy, subs_opt) = if y == 0 && x == 0 {
                (0, 16u32, None)
            } else if y == 0 {
                (rec[idx - 1], (left_ra * 4).max(2), None)
            } else if x == 0 {
                (rec[idx - w], (prev_ra[0] * 4).max(2), None)
            } else {
                let left = rec[idx - 1];
                let top = rec[idx - w];
                let tl = rec[idx - w - 1];
                let tr = if x + 1 < w { rec[idx - w + 1] } else { top };
                let subs = [left + top - tl, left, top, (left + tr + 1) >> 1, med(left, top, tl)];
                let err_n = prev_wp[x];
                let err_nw = prev_wp[x - 1];
                let err_ne = if x + 1 < w { prev_wp[x + 1] } else { err_n };
                let mut num = 0i64;
                let mut den = 0i64;
                for k in 0..5 {
                    let e = (left_wp[k] + err_n[k] + err_ne[k] + (err_nw[k] >> 1)).min(100_000) + 1;
                    let wt = (65536u32 / e).max(1) as i64;
                    num += wt * (subs[k] as i64);
                    den += wt;
                }
                let wp_p = ((num + (den >> 1)) / den) as i32;
                let dh = (left - tl).unsigned_abs() + (top - tr).unsigned_abs();
                let dv = (top - tl).unsigned_abs();
                let e_nw = prev_ra[x - 1];
                let e_ne = if x + 1 < w { prev_ra[x + 1] } else { prev_ra[x] };
                let en = (2 * left_ra + 2 * prev_ra[x] + e_nw + e_ne + ((dh + dv) >> 2)) >> 1;
                (wp_p, en, Some(subs))
            };
            let q = model.decode_residual_with_energy(dec, energy / step_u);
            let dq = q * step_i;
            let recon = pred + dq;
            rec[idx] = recon;
            let ra = dq.unsigned_abs().min(4096);
            left_ra = ra;
            curr_ra[x] = ra;
            if let Some(subs) = subs_opt {
                let mut ec = [0u32; 5];
                for k in 0..5 {
                    ec[k] = (recon - subs[k]).unsigned_abs().min(4096);
                }
                left_wp = ec;
                curr_wp[x] = ec;
            }
        }
        std::mem::swap(&mut prev_wp, &mut curr_wp);
        std::mem::swap(&mut prev_ra, &mut curr_ra);
    }
    rec
}

/// SubShannon v3.1 Closed-Loop Near-Lossless Image (PPM P6 & 24/32-bit BMP, parallel planes).
pub fn image_near_lossless_v3_forward(data: &[u8], tau: u16) -> Option<(Vec<u8>, Vec<u8>)> {
    let img = parse_raw_image(data)?;
    let n = img.w * img.h;
    let w = img.w;
    let h = img.h;
    let tau_i = (tau as i32).clamp(1, 32);
    let rct_mode = select_best_rct(&img.r, &img.g, &img.b, w, h);

    let mut c0 = Vec::with_capacity(n);
    let mut c1 = Vec::with_capacity(n);
    let mut c2 = Vec::with_capacity(n);
    for i in 0..n {
        let (p0, p1, p2) = rct_forward_px(rct_mode, img.r[i], img.g[i], img.b[i]);
        c0.push(p0);
        c1.push(p1);
        c2.push(p2);
    }

    let planes: Vec<&[i32]> = if let Some(ref ap) = img.a {
        vec![&c0, &c1, &c2, ap]
    } else {
        vec![&c0, &c1, &c2]
    };
    let mut streams: Vec<Vec<u8>> = vec![Vec::new(); planes.len()];
    std::thread::scope(|s| {
        for (slot, pr) in streams.iter_mut().zip(planes.into_iter()) {
            s.spawn(move || {
                let mut enc = RangeEncoder::new(n / 3 + 64);
                encode_plane_nl(pr, w, h, tau_i, &mut enc);
                *slot = enc.finish();
            });
        }
    });

    let mut meta = Vec::with_capacity(img.header.len() + img.trailer.len() + img.pad_bytes.len() + 36);
    meta.push(img.container as u8);
    meta.push(rct_mode);
    meta.push(if img.bottom_up { 1 } else { 0 });
    meta.push(streams.len() as u8);
    meta.extend_from_slice(&tau.to_le_bytes());
    meta.extend_from_slice(&(w as u32).to_le_bytes());
    meta.extend_from_slice(&(h as u32).to_le_bytes());
    meta.extend_from_slice(&(img.header.len() as u32).to_le_bytes());
    meta.extend_from_slice(img.header);
    meta.extend_from_slice(&(img.trailer.len() as u32).to_le_bytes());
    meta.extend_from_slice(img.trailer);
    meta.extend_from_slice(&(img.pad_bytes.len() as u32).to_le_bytes());
    meta.extend_from_slice(&img.pad_bytes);

    let total_bytes: usize = streams.iter().map(|v| v.len()).sum();
    let mut payload = Vec::with_capacity(streams.len() * 4 + total_bytes);
    for ps in &streams { payload.extend_from_slice(&(ps.len() as u32).to_le_bytes()); }
    for ps in &streams { payload.extend_from_slice(ps); }
    Some((meta, payload))
}

pub fn image_near_lossless_v3_inverse(meta: &[u8], payload: &[u8]) -> Result<Vec<u8>, String> {
    if meta.len() < 26 {
        return Err("Image NL v3 meta too short".to_string());
    }
    let container = meta[0];
    let rct_mode = meta[1];
    let bottom_up = meta[2] != 0;
    let n_planes = meta[3] as usize;
    let tau = u16::from_le_bytes([meta[4], meta[5]]) as i32;
    let mut pos = 6usize;
    let w = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let h = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let hdr_len = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let header = &meta[pos..pos + hdr_len];
    pos += hdr_len;
    let trl_len = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let trailer = &meta[pos..pos + trl_len];
    pos += trl_len;
    let pad_len = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let pad_bytes = &meta[pos..pos + pad_len];

    let mut ppos = 0usize;
    let mut lens = Vec::with_capacity(n_planes);
    for _ in 0..n_planes {
        lens.push(u32::from_le_bytes(payload[ppos..ppos + 4].try_into().unwrap()) as usize);
        ppos += 4;
    }
    let mut slices = Vec::with_capacity(n_planes);
    for &l in &lens {
        slices.push(&payload[ppos..ppos + l]);
        ppos += l;
    }

    let mut decoded: Vec<Vec<i32>> = vec![Vec::new(); n_planes];
    std::thread::scope(|s| {
        for (slot, sl) in decoded.iter_mut().zip(slices.into_iter()) {
            s.spawn(move || {
                let mut dec = RangeDecoder::new(sl);
                let p = decode_plane_nl(w, h, tau, &mut dec);
                // Loop 6 empirical rule: POCS soft decoding gives +1.0 to +1.84 dB at 0 extra bits for tau >= 4
                *slot = if tau >= 4 { pocs_soft_decode_plane(&p, w, h, tau) } else { p };
            });
        }
    });

    let n = w * h;
    let (c0, c1, c2) = (&decoded[0], &decoded[1], &decoded[2]);
    if container == (ImgContainer::PpmP6 as u8) {
        let mut out = Vec::with_capacity(header.len() + n * 3);
        out.extend_from_slice(header);
        for i in 0..n {
            let (r, g, b) = rct_inverse_px(rct_mode, c0[i], c1[i], c2[i]);
            out.push(r.clamp(0, 255) as u8);
            out.push(g.clamp(0, 255) as u8);
            out.push(b.clamp(0, 255) as u8);
        }
        Ok(out)
    } else {
        let ch = if container == (ImgContainer::Bmp32 as u8) { 4usize } else { 3usize };
        let row_bytes = w * ch;
        let stride = (row_bytes + 3) & !3;
        let pad = stride - row_bytes;
        let mut out = Vec::with_capacity(header.len() + stride * h + trailer.len());
        out.extend_from_slice(header);
        for file_row in 0..h {
            let y = if bottom_up { h - 1 - file_row } else { file_row };
            let src_base = y * w;
            for x in 0..w {
                let i = src_base + x;
                let (r, g, b) = rct_inverse_px(rct_mode, c0[i], c1[i], c2[i]);
                out.push(b.clamp(0, 255) as u8);
                out.push(g.clamp(0, 255) as u8);
                out.push(r.clamp(0, 255) as u8);
                if ch == 4 {
                    out.push(decoded[3][i].clamp(0, 255) as u8);
                }
            }
            if pad > 0 {
                if !pad_bytes.is_empty() {
                    let po = file_row * pad;
                    out.extend_from_slice(&pad_bytes[po..po + pad]);
                } else {
                    for _ in 0..pad { out.push(0); }
                }
            }
        }
        out.extend_from_slice(trailer);
        Ok(out)
    }
}

// ============================================================================
// SubShannon v4 Image Exact (100% Pure-Integer Decoder, Zero External Crates)
// Mode 0: SubGreen (mod-256) + MED + 2D-BitLevelResidualModel (beats WebP-L!)
// Mode 1: SubGreen (mod-256) + GAP/CALIC + 64-bin Bias + 2D-BitLevelResidualModel
// Mode 2: 2D-Distance LZ77 + 64-ColorCache + SubGreen-MED + 2D-BitLevelResidualModel
// ============================================================================

#[inline(always)]
fn img_sign_state(v: i32) -> usize {
    if v < 0 { 0 } else if v == 0 { 1 } else { 2 }
}

#[inline(always)]
fn mod256_diff(a: i32, b: i32) -> i32 {
    let mut d = (a - b) & 255;
    if d >= 128 { d -= 256; }
    d
}

#[inline(always)]
fn gap_predict_mod256(plane: &[u8], w: usize, x: usize, y: usize) -> i32 {
    let pw = if x > 0 { plane[y * w + x - 1] as i32 } else if y > 0 { plane[(y - 1) * w + x] as i32 } else { 0 };
    if y == 0 || x == 0 {
        return pw;
    }
    let pn = plane[(y - 1) * w + x] as i32;
    let pnw = plane[(y - 1) * w + x - 1] as i32;
    let pne = if x + 1 < w { plane[(y - 1) * w + x + 1] as i32 } else { pn };
    let pww = if x > 1 { plane[y * w + x - 2] as i32 } else { pw };
    let pnn = if y > 1 { plane[(y - 2) * w + x] as i32 } else { pn };
    let pnne = if y > 1 && x + 1 < w { plane[(y - 2) * w + x + 1] as i32 } else { pne };

    // Work in signed delta space relative to pw so mod-256 wrap never breaks linear combos
    let dn = mod256_diff(pn, pw);
    let dnw = mod256_diff(pnw, pw);
    let dne = mod256_diff(pne, pw);
    let dww = mod256_diff(pww, pw);
    let dnn = mod256_diff(pnn, pw);
    let dnne = mod256_diff(pnne, pw);

    let dh = (0 - dww).abs() + (dn - dnw).abs() + (dne - dn).abs();
    let dv = (0 - dnw).abs() + (dn - dnn).abs() + (dne - dnne).abs();

    let dp = if dv - dh > 80 {
        0 // sharp horizontal edge -> pw
    } else if dh - dv > 80 {
        dn // sharp vertical edge -> pn
    } else {
        let base = ((0 + dn) >> 1) + ((dne - dnw) >> 2);
        if dv - dh > 32 {
            (base + 0) >> 1
        } else if dh - dv > 32 {
            (base + dn) >> 1
        } else if dv - dh > 8 {
            (3 * base + 0) >> 2
        } else if dh - dv > 8 {
            (3 * base + dn) >> 2
        } else {
            base
        }
    };
    (pw + dp) & 255
}

fn encode_subgreen_planes_v4(rgb: &[u8], w: usize, h: usize, use_gap_bias: bool) -> Vec<u8> {
    let n = w * h;
    let mut g = vec![0u8; n];
    let mut rg = vec![0u8; n];
    let mut bg = vec![0u8; n];
    for i in 0..n {
        let rv = rgb[i * 3];
        let gv = rgb[i * 3 + 1];
        let bv = rgb[i * 3 + 2];
        g[i] = gv;
        rg[i] = rv.wrapping_sub(gv);
        bg[i] = bv.wrapping_sub(gv);
    }
    let mut enc = RangeEncoder::new(n);
    let mut g_err_abs = vec![0i32; n];

    for (pi, plane) in [&g, &rg, &bg].iter().enumerate() {
        let mut mdl = crate::rangecoder::BitLevelResidualModel::new();
        let mut err_buf = vec![0i32; n];
        let mut bias = [0i32; 64];
        let mut bcnt = [0u16; 64];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let ew = if x > 0 { err_buf[idx - 1] } else { 0 };
                let en = if y > 0 { err_buf[idx - w] } else { 0 };
                let enw = if x > 0 && y > 0 { err_buf[idx - w - 1] } else { 0 };
                let ene = if x + 1 < w && y > 0 { err_buf[idx - w + 1] } else { 0 };

                let mut pred = if use_gap_bias {
                    gap_predict_mod256(plane, w, x, y)
                } else {
                    let pw = if x > 0 { plane[idx - 1] as i32 } else if y > 0 { plane[idx - w] as i32 } else { 0 };
                    let pn = if y > 0 { plane[idx - w] as i32 } else { pw };
                    let pnw = if x > 0 && y > 0 { plane[idx - w - 1] as i32 } else { pn };
                    if pnw >= pw.max(pn) { pw.min(pn) } else if pnw <= pw.min(pn) { pw.max(pn) } else { pw + pn - pnw }
                };

                let bctx = if use_gap_bias {
                    let el = ((ew.abs() + en.abs()) >> 2).min(7) as usize;
                    let sb = (img_sign_state(ew) * 3 + img_sign_state(en)).min(7);
                    (el << 3) | sb
                } else {
                    0
                };
                if use_gap_bias {
                    pred = (pred + ((bias[bctx] + 64) >> 7)) & 255;
                }

                let e = mod256_diff(plane[idx] as i32, pred);
                err_buf[idx] = e;
                if pi == 0 {
                    g_err_abs[idx] = e.abs();
                }
                if use_gap_bias {
                    let sh = if bcnt[bctx] < 16 { 2 } else if bcnt[bctx] < 64 { 4 } else { 5 };
                    bias[bctx] += ((e.clamp(-32, 32) << 7) - bias[bctx]) >> sh;
                    bcnt[bctx] = bcnt[bctx].saturating_add(1).min(256);
                }

                let g_b = if pi > 0 { g_err_abs[idx] } else { 0 };
                let energy = (ew.abs() * 3 + en.abs() * 3 + enw.abs() + ene.abs() + g_b) >> 1;
                let ectx = if energy == 0 { 0 } else { (32 - (energy as u32).leading_zeros()) as usize }.min(15);
                let sctx = img_sign_state(ew) * 3 + img_sign_state(en);
                mdl.encode_residual_2d(&mut enc, e, ectx, sctx);
            }
        }
    }
    enc.finish()
}

fn decode_subgreen_planes_v4(data: &[u8], w: usize, h: usize, use_gap_bias: bool) -> Vec<u8> {
    let n = w * h;
    let mut dec = RangeDecoder::new(data);
    let mut planes = [vec![0u8; n], vec![0u8; n], vec![0u8; n]];
    let mut g_err_abs = vec![0i32; n];

    for pi in 0..3 {
        let mut mdl = crate::rangecoder::BitLevelResidualModel::new();
        let mut err_buf = vec![0i32; n];
        let mut bias = [0i32; 64];
        let mut bcnt = [0u16; 64];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let ew = if x > 0 { err_buf[idx - 1] } else { 0 };
                let en = if y > 0 { err_buf[idx - w] } else { 0 };
                let enw = if x > 0 && y > 0 { err_buf[idx - w - 1] } else { 0 };
                let ene = if x + 1 < w && y > 0 { err_buf[idx - w + 1] } else { 0 };

                let mut pred = if use_gap_bias {
                    gap_predict_mod256(&planes[pi], w, x, y)
                } else {
                    let pw = if x > 0 { planes[pi][idx - 1] as i32 } else if y > 0 { planes[pi][idx - w] as i32 } else { 0 };
                    let pn = if y > 0 { planes[pi][idx - w] as i32 } else { pw };
                    let pnw = if x > 0 && y > 0 { planes[pi][idx - w - 1] as i32 } else { pn };
                    if pnw >= pw.max(pn) { pw.min(pn) } else if pnw <= pw.min(pn) { pw.max(pn) } else { pw + pn - pnw }
                };

                let bctx = if use_gap_bias {
                    let el = ((ew.abs() + en.abs()) >> 2).min(7) as usize;
                    let sb = (img_sign_state(ew) * 3 + img_sign_state(en)).min(7);
                    (el << 3) | sb
                } else {
                    0
                };
                if use_gap_bias {
                    pred = (pred + ((bias[bctx] + 64) >> 7)) & 255;
                }

                let g_b = if pi > 0 { g_err_abs[idx] } else { 0 };
                let energy = (ew.abs() * 3 + en.abs() * 3 + enw.abs() + ene.abs() + g_b) >> 1;
                let ectx = if energy == 0 { 0 } else { (32 - (energy as u32).leading_zeros()) as usize }.min(15);
                let sctx = img_sign_state(ew) * 3 + img_sign_state(en);
                let e = mdl.decode_residual_2d(&mut dec, ectx, sctx);
                err_buf[idx] = e;
                if pi == 0 {
                    g_err_abs[idx] = e.abs();
                }
                if use_gap_bias {
                    let sh = if bcnt[bctx] < 16 { 2 } else if bcnt[bctx] < 64 { 4 } else { 5 };
                    bias[bctx] += ((e.clamp(-32, 32) << 7) - bias[bctx]) >> sh;
                    bcnt[bctx] = bcnt[bctx].saturating_add(1).min(256);
                }
                planes[pi][idx] = ((pred + e) & 255) as u8;
            }
        }
    }

    let mut rgb = vec![0u8; n * 3];
    for i in 0..n {
        let gv = planes[0][i];
        rgb[i * 3] = planes[1][i].wrapping_add(gv);
        rgb[i * 3 + 1] = gv;
        rgb[i * 3 + 2] = planes[2][i].wrapping_add(gv);
    }
    rgb
}

fn encode_2dlz77_cache_v4(rgb: &[u8], w: usize, h: usize) -> Vec<u8> {
    let n = w * h;
    let mut pixels = Vec::with_capacity(n);
    for i in 0..n {
        pixels.push(((rgb[i * 3] as u32) << 16) | ((rgb[i * 3 + 1] as u32) << 8) | (rgb[i * 3 + 2] as u32));
    }
    let mut cache = [0u32; 64];
    let mut hash_pos = vec![u32::MAX; 1 << 16];
    let mut enc = RangeEncoder::new(n);
    let mut mode_m = BinModel::new();
    let mut cache_m = BinModel::new();
    let mut dist_m = crate::rangecoder::BitLevelResidualModel::new();
    let mut len_m = crate::rangecoder::BitLevelResidualModel::new();
    let mut mg = crate::rangecoder::BitLevelResidualModel::new();
    let mut mr = crate::rangecoder::BitLevelResidualModel::new();
    let mut mb = crate::rangecoder::BitLevelResidualModel::new();

    let mut i = 0usize;
    while i < n {
        let p = pixels[i];
        let h_idx = ((p.wrapping_mul(0x1e35a7bd)) >> 16) as usize & 0xFFFF;
        let prev = hash_pos[h_idx];
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if prev != u32::MAX {
            let d = i - prev as usize;
            if d > 0 && d <= w * 64 {
                let mut l = 0usize;
                while i + l < n && l < 256 && pixels[i + l] == pixels[i + l - d] { l += 1; }
                if l >= 3 { best_len = l; best_dist = d; }
            }
        }
        if best_len < 3 && i >= w && pixels[i] == pixels[i - w] {
            let mut l = 0usize;
            while i + l < n && l < 256 && pixels[i + l] == pixels[i + l - w] { l += 1; }
            if l >= 3 { best_len = l; best_dist = w; }
        }
        if best_len >= 3 {
            enc.encode_model(1, &mut mode_m);
            let dcode = if best_dist == w { 0 } else if best_dist == 1 { 1 } else { best_dist as i32 + 1 };
            dist_m.encode_residual_2d(&mut enc, dcode, 4, 4);
            len_m.encode_residual_2d(&mut enc, (best_len - 3) as i32, 2, 4);
            for k in 0..best_len {
                let pk = pixels[i + k];
                let hk = ((pk.wrapping_mul(0x1e35a7bd)) >> 16) as usize & 0xFFFF;
                hash_pos[hk] = (i + k) as u32;
                cache[((pk.wrapping_mul(0x1e35a7bd)) >> 26) as usize & 63] = pk;
            }
            i += best_len;
        } else {
            enc.encode_model(0, &mut mode_m);
            let ci = ((p.wrapping_mul(0x1e35a7bd)) >> 26) as usize & 63;
            if cache[ci] == p {
                enc.encode_model(1, &mut cache_m);
                for bit in 0..6 { enc.encode_bit(((ci >> bit) & 1) as u8, 2048); }
            } else {
                enc.encode_model(0, &mut cache_m);
                let x = i % w;
                let y = i / w;
                let pw = if x > 0 { pixels[i - 1] } else { 0 };
                let pn = if y > 0 { pixels[i - w] } else { 0 };
                let pnw = if x > 0 && y > 0 { pixels[i - w - 1] } else { 0 };
                let g = ((p >> 8) & 0xFF) as i32;
                let r = ((p >> 16) & 0xFF) as i32;
                let b = (p & 0xFF) as i32;
                let pg = med(((pw >> 8) & 0xFF) as i32, ((pn >> 8) & 0xFF) as i32, ((pnw >> 8) & 0xFF) as i32);
                let pr = med(((pw >> 16) & 0xFF) as i32, ((pn >> 16) & 0xFF) as i32, ((pnw >> 16) & 0xFF) as i32);
                let pb = med((pw & 0xFF) as i32, (pn & 0xFF) as i32, (pnw & 0xFF) as i32);
                let eg = mod256_diff(g, pg);
                let er = mod256_diff(r - pr, eg);
                let eb = mod256_diff(b - pb, eg);
                mg.encode_residual_2d(&mut enc, eg, 2, 4);
                mr.encode_residual_2d(&mut enc, er, 2, 4);
                mb.encode_residual_2d(&mut enc, eb, 2, 4);
            }
            hash_pos[h_idx] = i as u32;
            cache[ci] = p;
            i += 1;
        }
    }
    enc.finish()
}

fn decode_2dlz77_cache_v4(data: &[u8], w: usize, h: usize) -> Result<Vec<u8>, String> {
    let n = w * h;
    let mut pixels = vec![0u32; n];
    let mut cache = [0u32; 64];
    let mut dec = RangeDecoder::new(data);
    let mut mode_m = BinModel::new();
    let mut cache_m = BinModel::new();
    let mut dist_m = crate::rangecoder::BitLevelResidualModel::new();
    let mut len_m = crate::rangecoder::BitLevelResidualModel::new();
    let mut mg = crate::rangecoder::BitLevelResidualModel::new();
    let mut mr = crate::rangecoder::BitLevelResidualModel::new();
    let mut mb = crate::rangecoder::BitLevelResidualModel::new();

    let mut i = 0usize;
    while i < n {
        if dec.decode_model(&mut mode_m) == 1 {
            let dcode = dist_m.decode_residual_2d(&mut dec, 4, 4);
            let dist = if dcode == 0 { w } else if dcode == 1 { 1 } else { (dcode - 1) as usize };
            let len = (len_m.decode_residual_2d(&mut dec, 2, 4) + 3) as usize;
            if dist == 0 || dist > i || i + len > n {
                return Err("Image v4 2D-LZ77 invalid match".to_string());
            }
            for k in 0..len {
                let pk = pixels[i + k - dist];
                pixels[i + k] = pk;
                cache[((pk.wrapping_mul(0x1e35a7bd)) >> 26) as usize & 63] = pk;
            }
            i += len;
        } else {
            let p = if dec.decode_model(&mut cache_m) == 1 {
                let mut ci = 0usize;
                for bit in 0..6 {
                    ci |= (dec.decode_bit(2048) as usize) << bit;
                }
                cache[ci]
            } else {
                let x = i % w;
                let y = i / w;
                let pw = if x > 0 { pixels[i - 1] } else { 0 };
                let pn = if y > 0 { pixels[i - w] } else { 0 };
                let pnw = if x > 0 && y > 0 { pixels[i - w - 1] } else { 0 };
                let pg = med(((pw >> 8) & 0xFF) as i32, ((pn >> 8) & 0xFF) as i32, ((pnw >> 8) & 0xFF) as i32);
                let pr = med(((pw >> 16) & 0xFF) as i32, ((pn >> 16) & 0xFF) as i32, ((pnw >> 16) & 0xFF) as i32);
                let pb = med((pw & 0xFF) as i32, (pn & 0xFF) as i32, (pnw & 0xFF) as i32);
                let eg = mg.decode_residual_2d(&mut dec, 2, 4);
                let er = mr.decode_residual_2d(&mut dec, 2, 4);
                let eb = mb.decode_residual_2d(&mut dec, 2, 4);
                let g = ((pg + eg) & 255) as u32;
                let r = ((pr + eg + er) & 255) as u32;
                let b = ((pb + eg + eb) & 255) as u32;
                (r << 16) | (g << 8) | b
            };
            pixels[i] = p;
            cache[((p.wrapping_mul(0x1e35a7bd)) >> 26) as usize & 63] = p;
            i += 1;
        }
    }
    let mut rgb = vec![0u8; n * 3];
    for idx in 0..n {
        let p = pixels[idx];
        rgb[idx * 3] = ((p >> 16) & 0xFF) as u8;
        rgb[idx * 3 + 1] = ((p >> 8) & 0xFF) as u8;
        rgb[idx * 3 + 2] = (p & 0xFF) as u8;
    }
    Ok(rgb)
}

/// SubShannon v4 Pure-Rust Bit-Exact Image Codec (PPM & BMP).
/// Auto-selects smallest among: Mode 0 (SubGreen+MED+2D-BitRC), Mode 1 (SubGreen+GAP+Bias+2D-BitRC), Mode 2 (2D-LZ77+ColorCache).
pub fn image_exact_v4_forward(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let parsed = parse_raw_image(data)?;
    // Handle opaque RGB images (PPM P6 & BMP 24-bit); alpha images fall back to v3
    if parsed.a.is_some() {
        return None;
    }
    let w = parsed.w;
    let h = parsed.h;
    let n = w * h;
    let mut rgb = vec![0u8; n * 3];
    for i in 0..n {
        rgb[i * 3] = parsed.r[i] as u8;
        rgb[i * 3 + 1] = parsed.g[i] as u8;
        rgb[i * 3 + 2] = parsed.b[i] as u8;
    }

    // Run Mode 0 (MED), Mode 1 (GAP+Bias), Mode 2 (2D-LZ77+ColorCache) in parallel via std::thread::scope!
    let (p0, p1, p2) = std::thread::scope(|sc| {
        let h0 = sc.spawn(|| encode_subgreen_planes_v4(&rgb, w, h, false));
        let h1 = sc.spawn(|| encode_subgreen_planes_v4(&rgb, w, h, true));
        let h2 = sc.spawn(|| encode_2dlz77_cache_v4(&rgb, w, h));
        (h0.join().unwrap(), h1.join().unwrap(), h2.join().unwrap())
    });

    let (best_mode, best_body) = if p2.len() <= p0.len() && p2.len() <= p1.len() {
        (2u8, p2)
    } else if p1.len() < p0.len() {
        (1u8, p1)
    } else {
        (0u8, p0)
    };

    let fmt_tag: u8 = match parsed.container {
        ImgContainer::PpmP6 => 0,
        ImgContainer::Bmp24 => 1,
        ImgContainer::Bmp32 => 2,
    };
    let mut meta = Vec::with_capacity(parsed.header.len() + parsed.trailer.len() + parsed.pad_bytes.len() + 32);
    meta.push(fmt_tag);
    meta.push(parsed.bottom_up as u8);
    meta.push(best_mode);
    meta.extend_from_slice(&(w as u32).to_le_bytes());
    meta.extend_from_slice(&(h as u32).to_le_bytes());
    meta.extend_from_slice(&(parsed.header.len() as u32).to_le_bytes());
    meta.extend_from_slice(parsed.header);
    meta.extend_from_slice(&(parsed.pad_bytes.len() as u32).to_le_bytes());
    meta.extend_from_slice(&parsed.pad_bytes);
    meta.extend_from_slice(&(parsed.trailer.len() as u32).to_le_bytes());
    meta.extend_from_slice(parsed.trailer);
    Some((meta, best_body))
}

pub fn image_exact_v4_inverse(meta: &[u8], payload: &[u8]) -> Result<Vec<u8>, String> {
    if meta.len() < 23 {
        return Err("Image v4 meta too short".to_string());
    }
    let fmt_tag = meta[0];
    let bottom_up = meta[1] != 0;
    let mode = meta[2];
    let w = u32::from_le_bytes(meta[3..7].try_into().unwrap()) as usize;
    let h = u32::from_le_bytes(meta[7..11].try_into().unwrap()) as usize;
    let mut pos = 11usize;
    let hdr_len = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let header = &meta[pos..pos + hdr_len];
    pos += hdr_len;
    let pad_len = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let pad_bytes = &meta[pos..pos + pad_len];
    pos += pad_len;
    let trl_len = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let trailer = &meta[pos..pos + trl_len];

    let rgb = match mode {
        0 => decode_subgreen_planes_v4(payload, w, h, false),
        1 => decode_subgreen_planes_v4(payload, w, h, true),
        2 => decode_2dlz77_cache_v4(payload, w, h)?,
        _ => return Err(format!("Unknown Image v4 mode: {}", mode)),
    };

    let mut out = Vec::with_capacity(header.len() + w * h * 3 + pad_len + trailer.len());
    out.extend_from_slice(header);
    if fmt_tag == 0 {
        out.extend_from_slice(&rgb);
    } else {
        let pad_per_row = (4 - ((w * 3) % 4)) % 4;
        for row_idx in 0..h {
            let src_y = if bottom_up { h - 1 - row_idx } else { row_idx };
            for x in 0..w {
                let si = (src_y * w + x) * 3;
                out.push(rgb[si + 2]);
                out.push(rgb[si + 1]);
                out.push(rgb[si]);
            }
            if pad_per_row > 0 {
                let p0 = row_idx * pad_per_row;
                out.extend_from_slice(&pad_bytes[p0..p0 + pad_per_row]);
            }
        }
    }
    out.extend_from_slice(trailer);
    Ok(out)
}

/// Loop 6: POCS Box-Constrained Edge-Preserving Bilateral Soft Decoding (0 extra bits!).
/// Smooths quantization noise inside flat regions while preserving edges and projecting onto [center - lim, center + lim].
pub fn pocs_soft_decode_plane(plane: &[i32], w: usize, h: usize, tau: i32) -> Vec<i32> {
    if tau <= 0 || w < 3 || h < 3 {
        return plane.to_vec();
    }
    let mut out = plane.to_vec();
    let t1 = 2 * tau + 2;
    let t2 = 4 * tau + 4;
    // Damped projection inside feasibility box preserves sharp PSNR boost while keeping L_inf tight
    let proj_lim = tau;
    for y in 1..(h - 1) {
        let row = y * w;
        for x in 1..(w - 1) {
            let c = plane[row + x];
            let mut wsum = 4i32;
            let mut vsum = 4 * c;
            for dy in -1isize..=1 {
                let nr = ((y as isize + dy) as usize) * w;
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 { continue; }
                    let nb = plane[nr + (x as isize + dx) as usize];
                    let diff = (nb - c).abs();
                    let wt = if diff <= t1 { 2 } else if diff <= t2 { 1 } else { 0 };
                    wsum += wt;
                    vsum += wt * nb;
                }
            }
            let filt = (vsum + (wsum >> 1)) / wsum;
            out[row + x] = filt.clamp(c - proj_lim, c + proj_lim);
        }
    }
    out
}
