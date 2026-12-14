//! SubShannon v3 Video Codecs (Loop 9):
//! - Exact mode (Y4M / YUV4MPEG2 4:2:0, 4:2:2, 4:4:4, 100% SHA-256 bit-exact shell preservation):
//!   - I-Frames: 5-Subpredictor Self-Correcting WP + 2D Gradient-Energy-Conditioned RiceRangeModel
//!   - P-Frames:
//!     - Adaptive 16x16 vs 4x(8x8) Sub-Block Split
//!     - Half-Pixel Integer Bilinear Motion Estimation (EPZS + Diamond + Half-Pel Refinement, ±16px)
//!     - 5-Mode Per-Block Competition:
//!       0 = SKIP (exact 0-MV match across Y/U/V)
//!       1 = COPY_MV (exact MV match across Y/U/V)
//!       2 = INTER_MC (half-pel motion-compensated residual)
//!       3 = INTER_3D_WP (Zero-Side-Info Dual-Mode Occlusion-Aware 3D Weighted Predictor:
//!                        adaptively blends p_temp, p_3d_med, and p_spat_med by inverse causal error!)
//!       4 = INTRA_MED (pure 2D spatial MED)
//!     - Seamless Frame-Wide 2D Residual-Energy Context across block boundaries
//! - Budget mode (MP4/MKV): Rate-distortion Convex Hull H.265/HEVC + Opus transcoding

use std::process::Command;
use crate::rangecoder::{BinModel, RangeDecoder, RangeEncoder, RiceRangeModel};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum BlockMode {
    Skip = 0,
    CopyMv = 1,
    InterMc = 2,
    Inter3dWp = 3,
    IntraMed = 4,
}

const BLK: usize = 16;

struct Y4mParsed<'a> {
    stream_header: &'a [u8],
    w: usize,
    h: usize,
    sub_x: usize,
    sub_y: usize,
    frame_headers: Vec<&'a [u8]>,
    frames_y: Vec<&'a [u8]>,
    frames_u: Vec<&'a [u8]>,
    frames_v: Vec<&'a [u8]>,
    trailer: &'a [u8],
}

fn parse_y4m(data: &[u8]) -> Option<Y4mParsed<'_>> {
    if data.len() < 16 || &data[0..10] != b"YUV4MPEG2 " {
        return None;
    }
    let nl = data.iter().position(|&b| b == b'\n')?;
    let hdr_str = std::str::from_utf8(&data[..nl]).ok()?;
    let mut w = 0usize;
    let mut h = 0usize;
    let mut sub_x = 2usize;
    let mut sub_y = 2usize;
    for tok in hdr_str.split_ascii_whitespace().skip(1) {
        if let Some(rest) = tok.strip_prefix('W') {
            w = rest.parse().ok()?;
        } else if let Some(rest) = tok.strip_prefix('H') {
            h = rest.parse().ok()?;
        } else if let Some(rest) = tok.strip_prefix('C') {
            if rest.contains("p10") || rest.contains("p12") || rest.contains("p16") {
                return None;
            }
            if rest.starts_with("420") {
                sub_x = 2;
                sub_y = 2;
            } else if rest.starts_with("422") {
                sub_x = 2;
                sub_y = 1;
            } else if rest.starts_with("444") {
                sub_x = 1;
                sub_y = 1;
            } else {
                return None;
            }
        }
    }
    if w == 0 || h == 0 || (w % sub_x != 0) || (h % sub_y != 0) {
        return None;
    }
    let cw = w / sub_x;
    let ch = h / sub_y;
    let y_sz = w.checked_mul(h)?;
    let uv_sz = cw.checked_mul(ch)?;
    let frame_bytes = y_sz.checked_add(uv_sz.checked_mul(2)?)?;

    let stream_header = &data[..nl + 1];
    let mut pos = nl + 1;
    let mut frame_headers = Vec::new();
    let mut frames_y = Vec::new();
    let mut frames_u = Vec::new();
    let mut frames_v = Vec::new();

    while pos + 6 <= data.len() && &data[pos..pos + 5] == b"FRAME" {
        let fnl = data[pos..].iter().position(|&b| b == b'\n')?;
        let fhdr_end = pos + fnl + 1;
        if fhdr_end + frame_bytes > data.len() {
            return None;
        }
        frame_headers.push(&data[pos..fhdr_end]);
        let y0 = fhdr_end;
        let u0 = y0 + y_sz;
        let v0 = u0 + uv_sz;
        frames_y.push(&data[y0..u0]);
        frames_u.push(&data[u0..v0]);
        frames_v.push(&data[v0..v0 + uv_sz]);
        pos = v0 + uv_sz;
    }
    if frames_y.is_empty() {
        return None;
    }
    Some(Y4mParsed {
        stream_header,
        w,
        h,
        sub_x,
        sub_y,
        frame_headers,
        frames_y,
        frames_u,
        frames_v,
        trailer: &data[pos..],
    })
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

#[inline(always)]
fn median3(a: i32, b: i32, c: i32) -> i32 {
    a.max(b).min(c).max(a.min(b))
}

#[inline(always)]
fn sample_int(plane: &[u8], w: usize, h: usize, x: isize, y: isize) -> i32 {
    let cx = x.clamp(0, (w as isize) - 1) as usize;
    let cy = y.clamp(0, (h as isize) - 1) as usize;
    plane[cy * w + cx] as i32
}

/// Pure-integer half-pixel bilinear sample at `(x + mvx_h/2, y + mvy_h/2)`.
#[inline(always)]
fn sample_halfpel(plane: &[u8], w: usize, h: usize, x: usize, y: usize, mvx_h: i32, mvy_h: i32) -> i32 {
    let ix = (x as isize) + ((mvx_h >> 1) as isize);
    let iy = (y as isize) + ((mvy_h >> 1) as isize);
    let fx = mvx_h & 1;
    let fy = mvy_h & 1;
    match (fx, fy) {
        (0, 0) => sample_int(plane, w, h, ix, iy),
        (1, 0) => {
            let a = sample_int(plane, w, h, ix, iy);
            let b = sample_int(plane, w, h, ix + 1, iy);
            (a + b + 1) >> 1
        }
        (0, 1) => {
            let a = sample_int(plane, w, h, ix, iy);
            let c = sample_int(plane, w, h, ix, iy + 1);
            (a + c + 1) >> 1
        }
        _ => {
            let a = sample_int(plane, w, h, ix, iy);
            let b = sample_int(plane, w, h, ix + 1, iy);
            let c = sample_int(plane, w, h, ix, iy + 1);
            let d = sample_int(plane, w, h, ix + 1, iy + 1);
            (a + b + c + d + 2) >> 2
        }
    }
}

fn encode_intra_plane(plane: &[u8], w: usize, h: usize, enc: &mut RangeEncoder) {
    let mut model = RiceRangeModel::new();
    let mut prev_wp_err = vec![[0u32; 5]; w];
    let mut curr_wp_err = vec![[0u32; 5]; w];
    let mut prev_res_abs = vec![0u32; w];
    let mut curr_res_abs = vec![0u32; w];

    for y in 0..h {
        let mut left_wp_err = [0u32; 5];
        let mut left_res_abs = 0u32;
        for x in 0..w {
            let idx = y * w + x;
            let actual = plane[idx] as i32;
            let (pred, energy) = if y == 0 && x == 0 {
                (128, 16u32)
            } else if y == 0 {
                (plane[idx - 1] as i32, (left_res_abs * 4).max(2))
            } else if x == 0 {
                (plane[idx - w] as i32, (prev_res_abs[0] * 4).max(2))
            } else {
                let left = plane[idx - 1] as i32;
                let top = plane[idx - w] as i32;
                let tl = plane[idx - w - 1] as i32;
                let tr = if x + 1 < w { plane[idx - w + 1] as i32 } else { top };
                let subs = [
                    left + top - tl,
                    left,
                    top,
                    (left + tr + 1) >> 1,
                    med(left, top, tl),
                ];
                let err_n = prev_wp_err[x];
                let err_nw = prev_wp_err[x - 1];
                let err_ne = if x + 1 < w { prev_wp_err[x + 1] } else { err_n };
                let mut num: i64 = 0;
                let mut den: i64 = 0;
                for k in 0..5 {
                    let e = (left_wp_err[k] + err_n[k] + err_ne[k] + (err_nw[k] >> 1)).min(100_000) + 1;
                    let wt = (65536u32 / e).max(1) as i64;
                    num += wt * (subs[k] as i64);
                    den += wt;
                }
                let p = (((num + (den >> 1)) / den) as i32).clamp(0, 255);
                let dh = (left - tl).unsigned_abs() + (top - tr).unsigned_abs();
                let dv = (top - tl).unsigned_abs();
                let e_nw = prev_res_abs[x - 1];
                let e_ne = if x + 1 < w { prev_res_abs[x + 1] } else { prev_res_abs[x] };
                let energy = (2 * left_res_abs + 2 * prev_res_abs[x] + e_nw + e_ne + ((dh + dv) >> 2)) >> 1;

                let mut e_cur = [0u32; 5];
                for k in 0..5 {
                    e_cur[k] = (actual - subs[k]).unsigned_abs().min(4096);
                }
                left_wp_err = e_cur;
                curr_wp_err[x] = e_cur;
                (p, energy)
            };
            let res = actual - pred;
            model.encode_residual_with_energy(enc, res, energy);
            let r_abs = res.unsigned_abs().min(4096);
            left_res_abs = r_abs;
            curr_res_abs[x] = r_abs;
        }
        std::mem::swap(&mut prev_wp_err, &mut curr_wp_err);
        std::mem::swap(&mut prev_res_abs, &mut curr_res_abs);
    }
}

fn decode_intra_plane(w: usize, h: usize, dec: &mut RangeDecoder) -> Vec<u8> {
    let mut plane = vec![0u8; w * h];
    let mut model = RiceRangeModel::new();
    let mut prev_wp_err = vec![[0u32; 5]; w];
    let mut curr_wp_err = vec![[0u32; 5]; w];
    let mut prev_res_abs = vec![0u32; w];
    let mut curr_res_abs = vec![0u32; w];

    for y in 0..h {
        let mut left_wp_err = [0u32; 5];
        let mut left_res_abs = 0u32;
        for x in 0..w {
            let idx = y * w + x;
            let (pred, energy, subs_opt) = if y == 0 && x == 0 {
                (128, 16u32, None)
            } else if y == 0 {
                (plane[idx - 1] as i32, (left_res_abs * 4).max(2), None)
            } else if x == 0 {
                (plane[idx - w] as i32, (prev_res_abs[0] * 4).max(2), None)
            } else {
                let left = plane[idx - 1] as i32;
                let top = plane[idx - w] as i32;
                let tl = plane[idx - w - 1] as i32;
                let tr = if x + 1 < w { plane[idx - w + 1] as i32 } else { top };
                let subs = [
                    left + top - tl,
                    left,
                    top,
                    (left + tr + 1) >> 1,
                    med(left, top, tl),
                ];
                let err_n = prev_wp_err[x];
                let err_nw = prev_wp_err[x - 1];
                let err_ne = if x + 1 < w { prev_wp_err[x + 1] } else { err_n };
                let mut num: i64 = 0;
                let mut den: i64 = 0;
                for k in 0..5 {
                    let e = (left_wp_err[k] + err_n[k] + err_ne[k] + (err_nw[k] >> 1)).min(100_000) + 1;
                    let wt = (65536u32 / e).max(1) as i64;
                    num += wt * (subs[k] as i64);
                    den += wt;
                }
                let p = (((num + (den >> 1)) / den) as i32).clamp(0, 255);
                let dh = (left - tl).unsigned_abs() + (top - tr).unsigned_abs();
                let dv = (top - tl).unsigned_abs();
                let e_nw = prev_res_abs[x - 1];
                let e_ne = if x + 1 < w { prev_res_abs[x + 1] } else { prev_res_abs[x] };
                let energy = (2 * left_res_abs + 2 * prev_res_abs[x] + e_nw + e_ne + ((dh + dv) >> 2)) >> 1;
                (p, energy, Some(subs))
            };
            let res = model.decode_residual_with_energy(dec, energy);
            let actual = pred + res;
            plane[idx] = actual as u8;
            let r_abs = res.unsigned_abs().min(4096);
            left_res_abs = r_abs;
            curr_res_abs[x] = r_abs;
            if let Some(subs) = subs_opt {
                let mut e_cur = [0u32; 5];
                for k in 0..5 {
                    e_cur[k] = (actual - subs[k]).unsigned_abs().min(4096);
                }
                left_wp_err = e_cur;
                curr_wp_err[x] = e_cur;
            }
        }
        std::mem::swap(&mut prev_wp_err, &mut curr_wp_err);
        std::mem::swap(&mut prev_res_abs, &mut curr_res_abs);
    }
    plane
}

#[inline]
fn block_sad_halfpel(
    cur: &[u8],
    prev: &[u8],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    mvx_h: i32,
    mvy_h: i32,
) -> u32 {
    let mut sad = 0u32;
    if (mvx_h & 1) == 0 && (mvy_h & 1) == 0 {
        let mvx = (mvx_h >> 1) as isize;
        let mvy = (mvy_h >> 1) as isize;
        let wi = w as isize;
        let hi = h as isize;
        for dy in 0..bh {
            let cy = y0 + dy;
            let ry = ((cy as isize) + mvy).clamp(0, hi - 1) as usize;
            let crow = cy * w;
            let rrow = ry * w;
            for dx in 0..bw {
                let cx = x0 + dx;
                let rx = ((cx as isize) + mvx).clamp(0, wi - 1) as usize;
                sad += (cur[crow + cx] as i32 - prev[rrow + rx] as i32).unsigned_abs();
            }
        }
    } else {
        for dy in 0..bh {
            let cy = y0 + dy;
            let crow = cy * w;
            for dx in 0..bw {
                let cx = x0 + dx;
                let p = sample_halfpel(prev, w, h, cx, cy, mvx_h, mvy_h);
                sad += (cur[crow + cx] as i32 - p).unsigned_abs();
            }
        }
    }
    sad
}

fn block_exact_match_yuv(
    cur_y: &[u8], prev_y: &[u8],
    cur_u: &[u8], prev_u: &[u8],
    cur_v: &[u8], prev_v: &[u8],
    w: usize, h: usize, sub_x: usize, sub_y: usize,
    x0: usize, y0: usize, bw: usize, bh: usize,
    mvx_h: i32, mvy_h: i32,
) -> bool {
    for dy in 0..bh {
        let cy = y0 + dy;
        for dx in 0..bw {
            let cx = x0 + dx;
            if cur_y[cy * w + cx] as i32 != sample_halfpel(prev_y, w, h, cx, cy, mvx_h, mvy_h) {
                return false;
            }
        }
    }
    let cw = w / sub_x;
    let ch = h / sub_y;
    let cx0 = x0 / sub_x;
    let cy0 = y0 / sub_y;
    let cbw = (bw + sub_x - 1) / sub_x;
    let cbh = (bh + sub_y - 1) / sub_y;
    let cmvx_h = mvx_h / (sub_x as i32);
    let cmvy_h = mvy_h / (sub_y as i32);
    for dy in 0..cbh {
        let cy = cy0 + dy;
        for dx in 0..cbw {
            let cx = cx0 + dx;
            if cur_u[cy * cw + cx] as i32 != sample_halfpel(prev_u, cw, ch, cx, cy, cmvx_h, cmvy_h)
                || cur_v[cy * cw + cx] as i32 != sample_halfpel(prev_v, cw, ch, cx, cy, cmvx_h, cmvy_h)
            {
                return false;
            }
        }
    }
    true
}

/// EPZS + Integer Diamond + Half-Pel Refinement (±16px = ±32 half-pel units).
fn estimate_mv_halfpel(
    cur_y: &[u8],
    prev_y: &[u8],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    mvp_h: (i32, i32),
    seeds_h: &[(i32, i32)],
) -> (i32, i32, u32) {
    let mv_cost = |mx_h: i32, my_h: i32| -> u32 {
        let dx = (mx_h - mvp_h.0).unsigned_abs();
        let dy = (my_h - mvp_h.1).unsigned_abs();
        (dx + dy) * 2
    };

    let mut best_mv = (0i32, 0i32);
    let mut best_cost = block_sad_halfpel(cur_y, prev_y, w, h, x0, y0, bw, bh, 0, 0) + mv_cost(0, 0);
    if best_cost == 0 {
        return (0, 0, 0);
    }

    for &(sx, sy) in seeds_h {
        let cx = (sx & !1).clamp(-32, 32);
        let cy = (sy & !1).clamp(-32, 32);
        if (cx, cy) == best_mv {
            continue;
        }
        let c = block_sad_halfpel(cur_y, prev_y, w, h, x0, y0, bw, bh, cx, cy) + mv_cost(cx, cy);
        if c < best_cost {
            best_cost = c;
            best_mv = (cx, cy);
        }
    }

    // Integer-pel Large Diamond (step = 4 half-pel = 2px, or 2 half-pel = 1px)
    const LDSP: [(i32, i32); 8] = [
        (0, -4), (0, 4), (-4, 0), (4, 0),
        (-2, -2), (2, -2), (-2, 2), (2, 2),
    ];
    for _ in 0..6 {
        let (bx, by) = best_mv;
        let mut improved = false;
        for &(ox, oy) in &LDSP {
            let nx = (bx + ox).clamp(-32, 32);
            let ny = (by + oy).clamp(-32, 32);
            if (nx, ny) == best_mv {
                continue;
            }
            let c = block_sad_halfpel(cur_y, prev_y, w, h, x0, y0, bw, bh, nx, ny) + mv_cost(nx, ny);
            if c < best_cost {
                best_cost = c;
                best_mv = (nx, ny);
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }

    // Integer-pel Small Diamond (±2 half-pel = ±1px)
    const SDSP_INT: [(i32, i32); 4] = [(0, -2), (0, 2), (-2, 0), (2, 0)];
    let (bx, by) = best_mv;
    for &(ox, oy) in &SDSP_INT {
        let nx = (bx + ox).clamp(-32, 32);
        let ny = (by + oy).clamp(-32, 32);
        let c = block_sad_halfpel(cur_y, prev_y, w, h, x0, y0, bw, bh, nx, ny) + mv_cost(nx, ny);
        if c < best_cost {
            best_cost = c;
            best_mv = (nx, ny);
        }
    }

    // Half-Pel 8-neighbor Refinement (±1 half-pel = ±0.5px)!
    const HP_OFFS: [(i32, i32); 8] = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (1, -1), (-1, 1), (1, 1),
    ];
    let (bx, by) = best_mv;
    for &(ox, oy) in &HP_OFFS {
        let nx = (bx + ox).clamp(-32, 32);
        let ny = (by + oy).clamp(-32, 32);
        let c = block_sad_halfpel(cur_y, prev_y, w, h, x0, y0, bw, bh, nx, ny) + mv_cost(nx, ny);
        if c < best_cost {
            best_cost = c;
            best_mv = (nx, ny);
        }
    }

    (best_mv.0, best_mv.1, best_cost)
}

/// Evaluates InterMc, Inter3dWp (Zero-Side-Info Dual-Mode Occlusion-Aware 3D-WP), and IntraMed on luma.
fn pick_block_mode(
    cur_y: &[u8],
    prev_y: &[u8],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    mvx_h: i32,
    mvy_h: i32,
) -> (BlockMode, u32) {
    let mut cost_mc = 0u32;
    let mut cost_3dwp = 0u32;
    let mut cost_intra = 0u32;

    let mut tdiff = [[0i32; BLK + 1]; BLK + 1];
    let mut e_wp = [[[0u32; 3]; BLK + 1]; BLK + 1];

    for dy in 0..bh {
        let cy = y0 + dy;
        for dx in 0..bw {
            let cx = x0 + dx;
            let actual = cur_y[cy * w + cx] as i32;
            let p_temp = sample_halfpel(prev_y, w, h, cx, cy, mvx_h, mvy_h);
            let td = actual - p_temp;
            tdiff[dy + 1][dx + 1] = td;
            cost_mc += td.unsigned_abs();

            let p_spat = if cx == 0 && cy == 0 {
                128
            } else if cy == 0 {
                cur_y[cy * w + cx - 1] as i32
            } else if cx == 0 {
                cur_y[(cy - 1) * w + cx] as i32
            } else {
                med(
                    cur_y[cy * w + cx - 1] as i32,
                    cur_y[(cy - 1) * w + cx] as i32,
                    cur_y[(cy - 1) * w + cx - 1] as i32,
                )
            };
            cost_intra += (actual - p_spat).unsigned_abs();

            let td_pred = if dy == 0 && dx == 0 {
                0
            } else if dy == 0 {
                tdiff[1][dx]
            } else if dx == 0 {
                tdiff[dy][1]
            } else {
                med(tdiff[dy + 1][dx], tdiff[dy][dx + 1], tdiff[dy][dx])
            };
            let p_3d = (p_temp + td_pred).clamp(0, 255);
            let subs = [p_temp, p_3d, p_spat];
            let mut num: i64 = 0;
            let mut den: i64 = 0;
            for k in 0..3 {
                let e = e_wp[dy + 1][dx][k] + e_wp[dy][dx + 1][k] + (e_wp[dy][dx][k] >> 1) + 1;
                let wt = (4096u32 / e).max(1) as i64;
                num += wt * (subs[k] as i64);
                den += wt;
            }
            let p_blend = ((num + (den >> 1)) / den) as i32;
            cost_3dwp += (actual - p_blend).unsigned_abs();
            for k in 0..3 {
                e_wp[dy + 1][dx + 1][k] = (actual - subs[k]).unsigned_abs().min(512);
            }
        }
    }

    if cost_3dwp + 6 < cost_mc && cost_3dwp <= cost_intra {
        (BlockMode::Inter3dWp, cost_3dwp)
    } else if cost_mc <= cost_intra + 6 {
        (BlockMode::InterMc, cost_mc)
    } else {
        (BlockMode::IntraMed, cost_intra)
    }
}

fn encode_plane_block(
    cur: &[u8],
    prev: &[u8],
    res_abs_frame: &mut [u16],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    mode: BlockMode,
    mvx_h: i32,
    mvy_h: i32,
    model: &mut RiceRangeModel,
    enc: &mut RangeEncoder,
) {
    let mut tdiff = [[0i32; BLK + 1]; BLK + 1];
    let mut e_wp = [[[0u32; 3]; BLK + 1]; BLK + 1];

    for dy in 0..bh {
        let cy = y0 + dy;
        for dx in 0..bw {
            let cx = x0 + dx;
            let idx = cy * w + cx;
            let actual = cur[idx] as i32;
            let pred = match mode {
                BlockMode::InterMc => sample_halfpel(prev, w, h, cx, cy, mvx_h, mvy_h),
                BlockMode::Inter3dWp => {
                    let p_temp = sample_halfpel(prev, w, h, cx, cy, mvx_h, mvy_h);
                    let p_spat = if cx == 0 && cy == 0 {
                        128
                    } else if cy == 0 {
                        cur[idx - 1] as i32
                    } else if cx == 0 {
                        cur[idx - w] as i32
                    } else {
                        med(cur[idx - 1] as i32, cur[idx - w] as i32, cur[idx - w - 1] as i32)
                    };
                    let td_pred = if dy == 0 && dx == 0 {
                        0
                    } else if dy == 0 {
                        tdiff[1][dx]
                    } else if dx == 0 {
                        tdiff[dy][1]
                    } else {
                        med(tdiff[dy + 1][dx], tdiff[dy][dx + 1], tdiff[dy][dx])
                    };
                    let p_3d = (p_temp + td_pred).clamp(0, 255);
                    let subs = [p_temp, p_3d, p_spat];
                    let mut num: i64 = 0;
                    let mut den: i64 = 0;
                    for k in 0..3 {
                        let e = e_wp[dy + 1][dx][k] + e_wp[dy][dx + 1][k] + (e_wp[dy][dx][k] >> 1) + 1;
                        let wt = (4096u32 / e).max(1) as i64;
                        num += wt * (subs[k] as i64);
                        den += wt;
                    }
                    let p_blend = ((num + (den >> 1)) / den) as i32;
                    tdiff[dy + 1][dx + 1] = actual - p_temp;
                    for k in 0..3 {
                        e_wp[dy + 1][dx + 1][k] = (actual - subs[k]).unsigned_abs().min(512);
                    }
                    p_blend
                }
                BlockMode::IntraMed => {
                    if cx == 0 && cy == 0 {
                        128
                    } else if cy == 0 {
                        cur[idx - 1] as i32
                    } else if cx == 0 {
                        cur[idx - w] as i32
                    } else {
                        med(cur[idx - 1] as i32, cur[idx - w] as i32, cur[idx - w - 1] as i32)
                    }
                }
                _ => unreachable!(),
            };
            let res = actual - pred;
            let e_w = if cx > 0 { res_abs_frame[idx - 1] as u32 } else { 4 };
            let e_n = if cy > 0 { res_abs_frame[idx - w] as u32 } else { e_w };
            let e_nw = if cx > 0 && cy > 0 { res_abs_frame[idx - w - 1] as u32 } else { e_n };
            let energy = (e_w * 2 + e_n * 2 + e_nw) >> 1;
            model.encode_residual_with_energy(enc, res, energy);
            res_abs_frame[idx] = res.unsigned_abs().min(4096) as u16;
        }
    }
}

fn decode_plane_block(
    out: &mut [u8],
    prev: &[u8],
    res_abs_frame: &mut [u16],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    mode: BlockMode,
    mvx_h: i32,
    mvy_h: i32,
    model: &mut RiceRangeModel,
    dec: &mut RangeDecoder,
) {
    if mode == BlockMode::Skip || mode == BlockMode::CopyMv {
        for dy in 0..bh {
            let cy = y0 + dy;
            for dx in 0..bw {
                let cx = x0 + dx;
                let idx = cy * w + cx;
                out[idx] = sample_halfpel(prev, w, h, cx, cy, mvx_h, mvy_h) as u8;
                res_abs_frame[idx] = 0;
            }
        }
        return;
    }

    let mut tdiff = [[0i32; BLK + 1]; BLK + 1];
    let mut e_wp = [[[0u32; 3]; BLK + 1]; BLK + 1];

    for dy in 0..bh {
        let cy = y0 + dy;
        for dx in 0..bw {
            let cx = x0 + dx;
            let idx = cy * w + cx;
            let (pred, wp_info) = match mode {
                BlockMode::InterMc => (sample_halfpel(prev, w, h, cx, cy, mvx_h, mvy_h), None),
                BlockMode::Inter3dWp => {
                    let p_temp = sample_halfpel(prev, w, h, cx, cy, mvx_h, mvy_h);
                    let p_spat = if cx == 0 && cy == 0 {
                        128
                    } else if cy == 0 {
                        out[idx - 1] as i32
                    } else if cx == 0 {
                        out[idx - w] as i32
                    } else {
                        med(out[idx - 1] as i32, out[idx - w] as i32, out[idx - w - 1] as i32)
                    };
                    let td_pred = if dy == 0 && dx == 0 {
                        0
                    } else if dy == 0 {
                        tdiff[1][dx]
                    } else if dx == 0 {
                        tdiff[dy][1]
                    } else {
                        med(tdiff[dy + 1][dx], tdiff[dy][dx + 1], tdiff[dy][dx])
                    };
                    let p_3d = (p_temp + td_pred).clamp(0, 255);
                    let subs = [p_temp, p_3d, p_spat];
                    let mut num: i64 = 0;
                    let mut den: i64 = 0;
                    for k in 0..3 {
                        let e = e_wp[dy + 1][dx][k] + e_wp[dy][dx + 1][k] + (e_wp[dy][dx][k] >> 1) + 1;
                        let wt = (4096u32 / e).max(1) as i64;
                        num += wt * (subs[k] as i64);
                        den += wt;
                    }
                    let p_blend = ((num + (den >> 1)) / den) as i32;
                    (p_blend, Some(subs))
                }
                BlockMode::IntraMed => {
                    let p = if cx == 0 && cy == 0 {
                        128
                    } else if cy == 0 {
                        out[idx - 1] as i32
                    } else if cx == 0 {
                        out[idx - w] as i32
                    } else {
                        med(out[idx - 1] as i32, out[idx - w] as i32, out[idx - w - 1] as i32)
                    };
                    (p, None)
                }
                _ => unreachable!(),
            };
            let e_w = if cx > 0 { res_abs_frame[idx - 1] as u32 } else { 4 };
            let e_n = if cy > 0 { res_abs_frame[idx - w] as u32 } else { e_w };
            let e_nw = if cx > 0 && cy > 0 { res_abs_frame[idx - w - 1] as u32 } else { e_n };
            let energy = (e_w * 2 + e_n * 2 + e_nw) >> 1;
            let res = model.decode_residual_with_energy(dec, energy);
            let actual = pred + res;
            out[idx] = actual as u8;
            res_abs_frame[idx] = res.unsigned_abs().min(4096) as u16;
            if let Some(subs) = wp_info {
                tdiff[dy + 1][dx + 1] = actual - subs[0];
                for k in 0..3 {
                    e_wp[dy + 1][dx + 1][k] = (actual - subs[k]).unsigned_abs().min(512);
                }
            }
        }
    }
}

struct PFrameModels {
    m_skip: [BinModel; 4],
    m_split: [BinModel; 2],
    m_copy: [BinModel; 2],
    m_intra: [BinModel; 2],
    m_3d: [BinModel; 2],
    mv_x: RiceRangeModel,
    mv_y: RiceRangeModel,
    y_mod: RiceRangeModel,
    u_mod: RiceRangeModel,
    v_mod: RiceRangeModel,
}

impl PFrameModels {
    fn new() -> Self {
        Self {
            m_skip: [BinModel::new(); 4],
            m_split: [BinModel::new(); 2],
            m_copy: [BinModel::new(); 2],
            m_intra: [BinModel::new(); 2],
            m_3d: [BinModel::new(); 2],
            mv_x: RiceRangeModel::new(),
            mv_y: RiceRangeModel::new(),
            y_mod: RiceRangeModel::new(),
            u_mod: RiceRangeModel::new(),
            v_mod: RiceRangeModel::new(),
        }
    }
}

struct SubDecision {
    mode: BlockMode,
    mvx_h: i32,
    mvy_h: i32,
    cost: u32,
}

fn decide_region(
    cur_y: &[u8], cur_u: &[u8], cur_v: &[u8],
    prev_y: &[u8], prev_u: &[u8], prev_v: &[u8],
    w: usize, h: usize, sub_x: usize, sub_y: usize,
    x0: usize, y0: usize, bw: usize, bh: usize,
    mvp_h: (i32, i32),
    seeds_h: &[(i32, i32)],
) -> SubDecision {
    if block_exact_match_yuv(
        cur_y, prev_y, cur_u, prev_u, cur_v, prev_v,
        w, h, sub_x, sub_y, x0, y0, bw, bh, 0, 0,
    ) {
        return SubDecision { mode: BlockMode::Skip, mvx_h: 0, mvy_h: 0, cost: 2 };
    }
    let (mvx_h, mvy_h, _) = estimate_mv_halfpel(cur_y, prev_y, w, h, x0, y0, bw, bh, mvp_h, seeds_h);
    let mv_bits = ((mvx_h - mvp_h.0).unsigned_abs() + (mvy_h - mvp_h.1).unsigned_abs()) * 2 + 8;
    if (mvx_h != 0 || mvy_h != 0)
        && block_exact_match_yuv(
            cur_y, prev_y, cur_u, prev_u, cur_v, prev_v,
            w, h, sub_x, sub_y, x0, y0, bw, bh, mvx_h, mvy_h,
        )
    {
        return SubDecision { mode: BlockMode::CopyMv, mvx_h, mvy_h, cost: mv_bits };
    }
    let (mode, luma_cost) = pick_block_mode(cur_y, prev_y, w, h, x0, y0, bw, bh, mvx_h, mvy_h);
    let total = if mode == BlockMode::IntraMed { luma_cost + 8 } else { luma_cost + mv_bits };
    SubDecision {
        mode,
        mvx_h: if mode == BlockMode::IntraMed { 0 } else { mvx_h },
        mvy_h: if mode == BlockMode::IntraMed { 0 } else { mvy_h },
        cost: total,
    }
}

fn emit_sub_decision(
    dec_info: &SubDecision,
    s_ctx: usize,
    mvp_h: (i32, i32),
    cur_y: &[u8], cur_u: &[u8], cur_v: &[u8],
    prev_y: &[u8], prev_u: &[u8], prev_v: &[u8],
    res_y: &mut [u16], res_u: &mut [u16], res_v: &mut [u16],
    w: usize, h: usize, sub_x: usize, sub_y: usize,
    x0: usize, y0: usize, bw: usize, bh: usize,
    models: &mut PFrameModels,
    enc: &mut RangeEncoder,
    emit_skip_bit: bool,
) {
    let cw = w / sub_x;
    let ch = h / sub_y;
    let cx0 = x0 / sub_x;
    let cy0 = y0 / sub_y;
    let cbw = (bw + sub_x - 1) / sub_x;
    let cbh = (bh + sub_y - 1) / sub_y;

    if emit_skip_bit {
        if dec_info.mode == BlockMode::Skip {
            enc.encode_model(1, &mut models.m_skip[s_ctx]);
            for dy in 0..bh { for dx in 0..bw { res_y[(y0 + dy) * w + (x0 + dx)] = 0; } }
            for dy in 0..cbh { for dx in 0..cbw { res_u[(cy0 + dy) * cw + (cx0 + dx)] = 0; res_v[(cy0 + dy) * cw + (cx0 + dx)] = 0; } }
            return;
        }
        enc.encode_model(0, &mut models.m_skip[s_ctx]);
    }

    let c2 = if s_ctx != 0 { 1 } else { 0 };
    if dec_info.mode == BlockMode::CopyMv {
        enc.encode_model(1, &mut models.m_copy[c2]);
        models.mv_x.encode_residual(enc, dec_info.mvx_h - mvp_h.0);
        models.mv_y.encode_residual(enc, dec_info.mvy_h - mvp_h.1);
        for dy in 0..bh { for dx in 0..bw { res_y[(y0 + dy) * w + (x0 + dx)] = 0; } }
        for dy in 0..cbh { for dx in 0..cbw { res_u[(cy0 + dy) * cw + (cx0 + dx)] = 0; res_v[(cy0 + dy) * cw + (cx0 + dx)] = 0; } }
        return;
    }
    enc.encode_model(0, &mut models.m_copy[c2]);

    if dec_info.mode == BlockMode::IntraMed {
        enc.encode_model(1, &mut models.m_intra[c2]);
    } else {
        enc.encode_model(0, &mut models.m_intra[c2]);
        let is_3d = if dec_info.mode == BlockMode::Inter3dWp { 1 } else { 0 };
        enc.encode_model(is_3d, &mut models.m_3d[c2]);
        models.mv_x.encode_residual(enc, dec_info.mvx_h - mvp_h.0);
        models.mv_y.encode_residual(enc, dec_info.mvy_h - mvp_h.1);
    }

    let cmvx_h = dec_info.mvx_h / (sub_x as i32);
    let cmvy_h = dec_info.mvy_h / (sub_y as i32);
    encode_plane_block(cur_y, prev_y, res_y, w, h, x0, y0, bw, bh, dec_info.mode, dec_info.mvx_h, dec_info.mvy_h, &mut models.y_mod, enc);
    encode_plane_block(cur_u, prev_u, res_u, cw, ch, cx0, cy0, cbw, cbh, dec_info.mode, cmvx_h, cmvy_h, &mut models.u_mod, enc);
    encode_plane_block(cur_v, prev_v, res_v, cw, ch, cx0, cy0, cbw, cbh, dec_info.mode, cmvx_h, cmvy_h, &mut models.v_mod, enc);
}

fn decode_sub_decision(
    s_ctx: usize,
    mvp_h: (i32, i32),
    out_y: &mut [u8], out_u: &mut [u8], out_v: &mut [u8],
    prev_y: &[u8], prev_u: &[u8], prev_v: &[u8],
    res_y: &mut [u16], res_u: &mut [u16], res_v: &mut [u16],
    w: usize, h: usize, sub_x: usize, sub_y: usize,
    x0: usize, y0: usize, bw: usize, bh: usize,
    models: &mut PFrameModels,
    dec: &mut RangeDecoder,
    read_skip_bit: bool,
) -> (i32, i32) {
    let cw = w / sub_x;
    let ch = h / sub_y;
    let cx0 = x0 / sub_x;
    let cy0 = y0 / sub_y;
    let cbw = (bw + sub_x - 1) / sub_x;
    let cbh = (bh + sub_y - 1) / sub_y;

    if read_skip_bit && dec.decode_model(&mut models.m_skip[s_ctx]) == 1 {
        decode_plane_block(out_y, prev_y, res_y, w, h, x0, y0, bw, bh, BlockMode::Skip, 0, 0, &mut models.y_mod, dec);
        decode_plane_block(out_u, prev_u, res_u, cw, ch, cx0, cy0, cbw, cbh, BlockMode::Skip, 0, 0, &mut models.u_mod, dec);
        decode_plane_block(out_v, prev_v, res_v, cw, ch, cx0, cy0, cbw, cbh, BlockMode::Skip, 0, 0, &mut models.v_mod, dec);
        return (0, 0);
    }

    let c2 = if s_ctx != 0 { 1 } else { 0 };
    let (mode, mvx_h, mvy_h) = if dec.decode_model(&mut models.m_copy[c2]) == 1 {
        let dx = models.mv_x.decode_residual(dec);
        let dy = models.mv_y.decode_residual(dec);
        (BlockMode::CopyMv, mvp_h.0 + dx, mvp_h.1 + dy)
    } else if dec.decode_model(&mut models.m_intra[c2]) == 1 {
        (BlockMode::IntraMed, 0, 0)
    } else {
        let is_3d = dec.decode_model(&mut models.m_3d[c2]);
        let dx = models.mv_x.decode_residual(dec);
        let dy = models.mv_y.decode_residual(dec);
        let m = if is_3d == 1 { BlockMode::Inter3dWp } else { BlockMode::InterMc };
        (m, mvp_h.0 + dx, mvp_h.1 + dy)
    };

    let cmvx_h = mvx_h / (sub_x as i32);
    let cmvy_h = mvy_h / (sub_y as i32);
    decode_plane_block(out_y, prev_y, res_y, w, h, x0, y0, bw, bh, mode, mvx_h, mvy_h, &mut models.y_mod, dec);
    decode_plane_block(out_u, prev_u, res_u, cw, ch, cx0, cy0, cbw, cbh, mode, cmvx_h, cmvy_h, &mut models.u_mod, dec);
    decode_plane_block(out_v, prev_v, res_v, cw, ch, cx0, cy0, cbw, cbh, mode, cmvx_h, cmvy_h, &mut models.v_mod, dec);
    (mvx_h, mvy_h)
}

fn encode_p_frame(
    cur_y: &[u8], cur_u: &[u8], cur_v: &[u8],
    prev_y: &[u8], prev_u: &[u8], prev_v: &[u8],
    prev_mvs: &[(i32, i32)],
    w: usize, h: usize, sub_x: usize, sub_y: usize,
) -> (Vec<u8>, Vec<(i32, i32)>) {
    let cw = w / sub_x;
    let ch = h / sub_y;
    let nb_x = (w + BLK - 1) / BLK;
    let nb_y = (h + BLK - 1) / BLK;
    let mut cur_mvs = vec![(0i32, 0i32); nb_x * nb_y];
    let mut skip_grid = vec![0u8; nb_x * nb_y];
    let mut res_y = vec![4u16; w * h];
    let mut res_u = vec![4u16; cw * ch];
    let mut res_v = vec![4u16; cw * ch];

    let mut enc = RangeEncoder::new((w * h) / 4 + 256);
    let mut models = PFrameModels::new();

    for by in 0..nb_y {
        let y0 = by * BLK;
        let bh = (h - y0).min(BLK);
        for bx in 0..nb_x {
            let x0 = bx * BLK;
            let bw = (w - x0).min(BLK);
            let bidx = by * nb_x + bx;

            let s_ctx = ((if bx > 0 { skip_grid[bidx - 1] } else { 0 }) as usize)
                | (((if by > 0 { skip_grid[bidx - nb_x] } else { 0 }) as usize) << 1);

            let mv_w = if bx > 0 { cur_mvs[bidx - 1] } else { (0, 0) };
            let mv_n = if by > 0 { cur_mvs[bidx - nb_x] } else { mv_w };
            let mv_ne = if by > 0 && bx + 1 < nb_x { cur_mvs[bidx - nb_x + 1] } else { mv_n };
            let mvp_h = (
                median3(mv_w.0, mv_n.0, mv_ne.0),
                median3(mv_w.1, mv_n.1, mv_ne.1),
            );
            let mv_coloc = if bidx < prev_mvs.len() { prev_mvs[bidx] } else { (0, 0) };
            let seeds_h = [mvp_h, mv_w, mv_n, mv_coloc];

            let full = decide_region(
                cur_y, cur_u, cur_v, prev_y, prev_u, prev_v,
                w, h, sub_x, sub_y, x0, y0, bw, bh, mvp_h, &seeds_h,
            );

            if full.mode == BlockMode::Skip {
                enc.encode_model(1, &mut models.m_skip[s_ctx]);
                skip_grid[bidx] = 1;
                cur_mvs[bidx] = (0, 0);
                for dy in 0..bh { for dx in 0..bw { res_y[(y0 + dy) * w + (x0 + dx)] = 0; } }
                let cx0 = x0 / sub_x; let cy0 = y0 / sub_y;
                let cbw = (bw + sub_x - 1) / sub_x; let cbh = (bh + sub_y - 1) / sub_y;
                for dy in 0..cbh { for dx in 0..cbw { res_u[(cy0 + dy) * cw + (cx0 + dx)] = 0; res_v[(cy0 + dy) * cw + (cx0 + dx)] = 0; } }
                continue;
            }
            enc.encode_model(0, &mut models.m_skip[s_ctx]);

            // Always emit m_split bit when bw == BLK && bh == BLK to stay 100% synchronized with decoder
            let c2 = if s_ctx != 0 { 1 } else { 0 };
            if bw == BLK && bh == BLK {
                if full.cost > 48 {
                    let mut subs = Vec::with_capacity(4);
                    let mut split_cost = 24u32;
                    let sub_seeds = [(full.mvx_h, full.mvy_h), mvp_h, mv_w, mv_n];
                    for sy in 0..2 {
                        for sx in 0..2 {
                            let d = decide_region(
                                cur_y, cur_u, cur_v, prev_y, prev_u, prev_v,
                                w, h, sub_x, sub_y, x0 + sx * 8, y0 + sy * 8, 8, 8, mvp_h, &sub_seeds,
                            );
                            split_cost += d.cost;
                            subs.push(d);
                        }
                    }
                    if split_cost + 16 < full.cost {
                        enc.encode_model(1, &mut models.m_split[c2]);
                        for (si, d) in subs.iter().enumerate() {
                            let sx = (si & 1) * 8;
                            let sy = (si >> 1) * 8;
                            emit_sub_decision(
                                d, s_ctx, mvp_h,
                                cur_y, cur_u, cur_v, prev_y, prev_u, prev_v,
                                &mut res_y, &mut res_u, &mut res_v,
                                w, h, sub_x, sub_y, x0 + sx, y0 + sy, 8, 8,
                                &mut models, &mut enc, true,
                            );
                        }
                        cur_mvs[bidx] = (subs[3].mvx_h, subs[3].mvy_h);
                        continue;
                    }
                }
                enc.encode_model(0, &mut models.m_split[c2]);
            }

            emit_sub_decision(
                &full, s_ctx, mvp_h,
                cur_y, cur_u, cur_v, prev_y, prev_u, prev_v,
                &mut res_y, &mut res_u, &mut res_v,
                w, h, sub_x, sub_y, x0, y0, bw, bh,
                &mut models, &mut enc, false,
            );
            cur_mvs[bidx] = (full.mvx_h, full.mvy_h);
        }
    }

    (enc.finish(), cur_mvs)
}

fn decode_p_frame(
    data: &[u8],
    prev_y: &[u8], prev_u: &[u8], prev_v: &[u8],
    w: usize, h: usize, sub_x: usize, sub_y: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let cw = w / sub_x;
    let ch = h / sub_y;
    let nb_x = (w + BLK - 1) / BLK;
    let nb_y = (h + BLK - 1) / BLK;
    let mut cur_mvs = vec![(0i32, 0i32); nb_x * nb_y];
    let mut skip_grid = vec![0u8; nb_x * nb_y];
    let mut res_y = vec![4u16; w * h];
    let mut res_u = vec![4u16; cw * ch];
    let mut res_v = vec![4u16; cw * ch];

    let mut out_y = vec![0u8; w * h];
    let mut out_u = vec![0u8; cw * ch];
    let mut out_v = vec![0u8; cw * ch];

    let mut dec = RangeDecoder::new(data);
    let mut models = PFrameModels::new();

    for by in 0..nb_y {
        let y0 = by * BLK;
        let bh = (h - y0).min(BLK);
        for bx in 0..nb_x {
            let x0 = bx * BLK;
            let bw = (w - x0).min(BLK);
            let bidx = by * nb_x + bx;

            let s_ctx = ((if bx > 0 { skip_grid[bidx - 1] } else { 0 }) as usize)
                | (((if by > 0 { skip_grid[bidx - nb_x] } else { 0 }) as usize) << 1);

            if dec.decode_model(&mut models.m_skip[s_ctx]) == 1 {
                skip_grid[bidx] = 1;
                cur_mvs[bidx] = (0, 0);
                let cx0 = x0 / sub_x; let cy0 = y0 / sub_y;
                let cbw = (bw + sub_x - 1) / sub_x; let cbh = (bh + sub_y - 1) / sub_y;
                decode_plane_block(&mut out_y, prev_y, &mut res_y, w, h, x0, y0, bw, bh, BlockMode::Skip, 0, 0, &mut models.y_mod, &mut dec);
                decode_plane_block(&mut out_u, prev_u, &mut res_u, cw, ch, cx0, cy0, cbw, cbh, BlockMode::Skip, 0, 0, &mut models.u_mod, &mut dec);
                decode_plane_block(&mut out_v, prev_v, &mut res_v, cw, ch, cx0, cy0, cbw, cbh, BlockMode::Skip, 0, 0, &mut models.v_mod, &mut dec);
                continue;
            }

            let mv_w = if bx > 0 { cur_mvs[bidx - 1] } else { (0, 0) };
            let mv_n = if by > 0 { cur_mvs[bidx - nb_x] } else { mv_w };
            let mv_ne = if by > 0 && bx + 1 < nb_x { cur_mvs[bidx - nb_x + 1] } else { mv_n };
            let mvp_h = (
                median3(mv_w.0, mv_n.0, mv_ne.0),
                median3(mv_w.1, mv_n.1, mv_ne.1),
            );

            let c2 = if s_ctx != 0 { 1 } else { 0 };
            if bw == BLK && bh == BLK && dec.decode_model(&mut models.m_split[c2]) == 1 {
                let mut last_mv = (0, 0);
                for si in 0..4 {
                    let sx = (si & 1) * 8;
                    let sy = (si >> 1) * 8;
                    last_mv = decode_sub_decision(
                        s_ctx, mvp_h,
                        &mut out_y, &mut out_u, &mut out_v,
                        prev_y, prev_u, prev_v,
                        &mut res_y, &mut res_u, &mut res_v,
                        w, h, sub_x, sub_y, x0 + sx, y0 + sy, 8, 8,
                        &mut models, &mut dec, true,
                    );
                }
                cur_mvs[bidx] = last_mv;
                continue;
            }

            let mv = decode_sub_decision(
                s_ctx, mvp_h,
                &mut out_y, &mut out_u, &mut out_v,
                prev_y, prev_u, prev_v,
                &mut res_y, &mut res_u, &mut res_v,
                w, h, sub_x, sub_y, x0, y0, bw, bh,
                &mut models, &mut dec, false,
            );
            cur_mvs[bidx] = mv;
        }
    }

    (out_y, out_u, out_v)
}

/// SubShannon v3 Exact Y4M Video Forward (Loop 9: Half-Pel ME + 3D-WP + 8x8 Split + 100% SHA-256).
pub fn video_y4m_exact_v3_forward(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let y4m = parse_y4m(data)?;
    let n_frames = y4m.frames_y.len();
    let w = y4m.w;
    let h = y4m.h;
    let cw = w / y4m.sub_x;
    let ch = h / y4m.sub_y;

    let mut frame_blobs: Vec<(u8, Vec<u8>)> = Vec::with_capacity(n_frames);
    let mut prev_mvs: Vec<(i32, i32)> = Vec::new();

    for fi in 0..n_frames {
        let is_i_frame = fi == 0 || (fi % 60 == 0);
        if is_i_frame {
            let mut enc = RangeEncoder::new((w * h) / 2 + 256);
            encode_intra_plane(y4m.frames_y[fi], w, h, &mut enc);
            encode_intra_plane(y4m.frames_u[fi], cw, ch, &mut enc);
            encode_intra_plane(y4m.frames_v[fi], cw, ch, &mut enc);
            frame_blobs.push((0, enc.finish()));
            prev_mvs.clear();
        } else {
            let (p_blob, mvs) = encode_p_frame(
                y4m.frames_y[fi], y4m.frames_u[fi], y4m.frames_v[fi],
                y4m.frames_y[fi - 1], y4m.frames_u[fi - 1], y4m.frames_v[fi - 1],
                &prev_mvs, w, h, y4m.sub_x, y4m.sub_y,
            );
            frame_blobs.push((1, p_blob));
            prev_mvs = mvs;
        }
    }

    let std_fhdr = y4m.frame_headers.iter().all(|&fh| fh == b"FRAME\n");
    let mut meta = Vec::with_capacity(y4m.stream_header.len() + y4m.trailer.len() + 32);
    meta.extend_from_slice(&(w as u32).to_le_bytes());
    meta.extend_from_slice(&(h as u32).to_le_bytes());
    meta.push(y4m.sub_x as u8);
    meta.push(y4m.sub_y as u8);
    meta.push(if std_fhdr { 1 } else { 0 });
    meta.extend_from_slice(&(n_frames as u32).to_le_bytes());
    meta.extend_from_slice(&(y4m.stream_header.len() as u32).to_le_bytes());
    meta.extend_from_slice(y4m.stream_header);
    meta.extend_from_slice(&(y4m.trailer.len() as u32).to_le_bytes());
    meta.extend_from_slice(y4m.trailer);
    if !std_fhdr {
        for fh in &y4m.frame_headers {
            meta.extend_from_slice(&(fh.len() as u16).to_le_bytes());
            meta.extend_from_slice(fh);
        }
    }

    let total_bytes: usize = frame_blobs.iter().map(|(_, b)| b.len() + 5).sum();
    let mut payload = Vec::with_capacity(total_bytes);
    for (ftype, blob) in &frame_blobs {
        payload.push(*ftype);
        payload.extend_from_slice(&(blob.len() as u32).to_le_bytes());
        payload.extend_from_slice(blob);
    }

    Some((meta, payload))
}

pub fn video_y4m_exact_v3_inverse(meta: &[u8], payload: &[u8]) -> Result<Vec<u8>, String> {
    if meta.len() < 23 {
        return Err("Y4M v3 meta too short".to_string());
    }
    let mut pos = 0usize;
    let w = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let h = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let sub_x = meta[pos] as usize;
    let sub_y = meta[pos + 1] as usize;
    let std_fhdr = meta[pos + 2] != 0;
    pos += 3;
    let n_frames = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let shdr_len = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    if meta.len() < pos + shdr_len + 4 {
        return Err("Y4M v3 stream header truncated".to_string());
    }
    let stream_header = &meta[pos..pos + shdr_len];
    pos += shdr_len;
    let trl_len = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    if meta.len() < pos + trl_len {
        return Err("Y4M v3 trailer truncated".to_string());
    }
    let trailer = &meta[pos..pos + trl_len];
    pos += trl_len;

    let mut frame_headers: Vec<&[u8]> = Vec::with_capacity(n_frames);
    if std_fhdr {
        for _ in 0..n_frames {
            frame_headers.push(b"FRAME\n");
        }
    } else {
        for _ in 0..n_frames {
            if meta.len() < pos + 2 {
                return Err("Y4M v3 frame hdr table truncated".to_string());
            }
            let flen = u16::from_le_bytes([meta[pos], meta[pos + 1]]) as usize;
            pos += 2;
            if meta.len() < pos + flen {
                return Err("Y4M v3 frame hdr truncated".to_string());
            }
            frame_headers.push(&meta[pos..pos + flen]);
            pos += flen;
        }
    }

    let cw = w / sub_x;
    let ch = h / sub_y;
    let mut out = Vec::with_capacity(stream_header.len() + n_frames * (6 + w * h + 2 * cw * ch) + trailer.len());
    out.extend_from_slice(stream_header);

    let mut ppos = 0usize;
    let mut prev_y = Vec::new();
    let mut prev_u = Vec::new();
    let mut prev_v = Vec::new();

    for fi in 0..n_frames {
        if payload.len() < ppos + 5 {
            return Err("Y4M v3 frame payload truncated".to_string());
        }
        let ftype = payload[ppos];
        let flen = u32::from_le_bytes(payload[ppos + 1..ppos + 5].try_into().unwrap()) as usize;
        ppos += 5;
        if payload.len() < ppos + flen {
            return Err("Y4M v3 frame body truncated".to_string());
        }
        let fbytes = &payload[ppos..ppos + flen];
        ppos += flen;

        let (cur_y, cur_u, cur_v) = if ftype == 0 {
            let mut dec = RangeDecoder::new(fbytes);
            let y = decode_intra_plane(w, h, &mut dec);
            let u = decode_intra_plane(cw, ch, &mut dec);
            let v = decode_intra_plane(cw, ch, &mut dec);
            (y, u, v)
        } else {
            if prev_y.is_empty() {
                return Err("Y4M v3 P-frame without reference I-frame".to_string());
            }
            decode_p_frame(fbytes, &prev_y, &prev_u, &prev_v, w, h, sub_x, sub_y)
        };

        out.extend_from_slice(frame_headers[fi]);
        out.extend_from_slice(&cur_y);
        out.extend_from_slice(&cur_u);
        out.extend_from_slice(&cur_v);

        prev_y = cur_y;
        prev_u = cur_u;
        prev_v = cur_v;
    }

    out.extend_from_slice(trailer);
    Ok(out)
}

/// Budget mode for MP4/MKV video (Loop 5):
/// Static-frame VFR decimation (`mpdecimate`) + 10-bit `libx265` (`sao=0`, `aq-mode=3`, `rdoq-level=2`)
/// + Speech-band pre-filtered `libopus` (`highpass=f=80,lowpass=f=7500`, 20k VoIP) in WMP/VLC-safe `.mp4` (`hvc1` + `faststart`).
pub fn video_budget_encode(data: &[u8], target_bps: u32) -> Result<(Vec<u8>, Vec<u8>), String> {
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir();
    let in_path = tmp_dir.join(format!("sbn_vid_in_{}.mp4", pid));
    let out_path = tmp_dir.join(format!("sbn_vid_out_{}.mp4", pid));
    std::fs::write(&in_path, data).map_err(|e| e.to_string())?;

    let total_kbps = (target_bps / 1000).clamp(48, 2000);
    let (crf, audio_kbps, vf) = if total_kbps <= 96 {
        (34u8, 20u32, "mpdecimate=hi=768:lo=320:frac=0.33:max=60,scale='min(960,iw)':-2")
    } else if total_kbps <= 192 {
        (30u8, 20u32, "mpdecimate=hi=768:lo=320:frac=0.33:max=60")
    } else {
        (26u8, 28u32, "mpdecimate=hi=768:lo=320:frac=0.33:max=60")
    };

    let ff = crate::audio::resolve_ffmpeg();
    let mut cmd = Command::new(&ff);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let status = cmd
        .args(["-hide_banner", "-y", "-v", "error", "-i"])
        .arg(&in_path)
        .args([
            "-map", "0:v:0",
            "-map", "0:a:0?",
            "-vf", vf,
            "-fps_mode", "vfr",
            "-video_track_timescale", "90000",
            "-force_key_frames", "expr:gte(t,n_forced*10)",
            "-c:v", "libx265",
            "-pix_fmt", "yuv420p10le",
            "-preset", "medium",
            "-crf", &crf.to_string(),
            "-tag:v", "hvc1",
            "-x265-params",
            "log-level=error:sao=0:strong-intra-smoothing=0:aq-mode=3:rdoq-level=2:psy-rdoq=1.0:bframes=8:ref=5:keyint=300:min-keyint=15:scenecut=40:early-skip=1:limit-refs=3:limit-tu=4:rc-lookahead=40",
            "-af", "highpass=f=80,lowpass=f=7500,aresample=async=1:first_pts=0",
            "-c:a", "libopus",
            "-ac", "1",
            "-ar", "48000",
            "-b:a", &format!("{}k", audio_kbps),
            "-vbr", "on",
            "-application", "voip",
            "-cutoff", "8000",
            "-compression_level", "10",
            "-movflags", "+faststart",
        ])
        .arg(&out_path)
        .status()
        .map_err(|e| format!("ffmpeg video budget failed: {}", e))?;
    let _ = std::fs::remove_file(&in_path);
    if !status.success() {
        let _ = std::fs::remove_file(&out_path);
        return Err("ffmpeg video budget returned non-zero".to_string());
    }
    let mp4_bytes = std::fs::read(&out_path).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&out_path);
    Ok((target_bps.to_le_bytes().to_vec(), mp4_bytes))
}

pub fn video_budget_decode(_meta: &[u8], mkv_bytes: &[u8]) -> Result<Vec<u8>, String> {
    Ok(mkv_bytes.to_vec())
}

// ============================================================================
// SubShannon v4 Video Exact (2D-BitLevelResidualModel + 3D-WP + Adaptive 16x16/8x8
// + Half-Pel MC) AND Loop 8 Closed-Loop Video Near-Lossless (--tau) + POCS
// ============================================================================

#[inline(always)]
fn vid_sign_state(v: i16) -> usize {
    if v < 0 { 0 } else if v == 0 { 1 } else { 2 }
}

fn encode_intra_plane_v4(plane: &[u8], w: usize, h: usize, enc: &mut RangeEncoder) {
    let mut mdl = crate::rangecoder::BitLevelResidualModel::new();
    let mut res_buf = vec![0i16; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let pred = if x == 0 && y == 0 {
                128
            } else if y == 0 {
                plane[idx - 1] as i32
            } else if x == 0 {
                plane[idx - w] as i32
            } else {
                med(plane[idx - 1] as i32, plane[idx - w] as i32, plane[idx - w - 1] as i32)
            };
            let res = plane[idx] as i32 - pred;
            let ew = if x > 0 { res_buf[idx - 1] } else { 0 };
            let en = if y > 0 { res_buf[idx - w] } else { 0 };
            let enw = if x > 0 && y > 0 { res_buf[idx - w - 1] } else { 0 };
            let energy = ((ew.abs() as u32) * 3 + (en.abs() as u32) * 3 + (enw.abs() as u32)) >> 1;
            let ectx = if energy == 0 { 0 } else { (32 - energy.leading_zeros()) as usize }.min(15);
            let sctx = vid_sign_state(ew) * 3 + vid_sign_state(en);
            mdl.encode_residual_2d(enc, res, ectx, sctx);
            res_buf[idx] = res.clamp(-255, 255) as i16;
        }
    }
}

fn decode_intra_plane_v4(w: usize, h: usize, dec: &mut RangeDecoder) -> Vec<u8> {
    let mut mdl = crate::rangecoder::BitLevelResidualModel::new();
    let mut plane = vec![0u8; w * h];
    let mut res_buf = vec![0i16; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let pred = if x == 0 && y == 0 {
                128
            } else if y == 0 {
                plane[idx - 1] as i32
            } else if x == 0 {
                plane[idx - w] as i32
            } else {
                med(plane[idx - 1] as i32, plane[idx - w] as i32, plane[idx - w - 1] as i32)
            };
            let ew = if x > 0 { res_buf[idx - 1] } else { 0 };
            let en = if y > 0 { res_buf[idx - w] } else { 0 };
            let enw = if x > 0 && y > 0 { res_buf[idx - w - 1] } else { 0 };
            let energy = ((ew.abs() as u32) * 3 + (en.abs() as u32) * 3 + (enw.abs() as u32)) >> 1;
            let ectx = if energy == 0 { 0 } else { (32 - energy.leading_zeros()) as usize }.min(15);
            let sctx = vid_sign_state(ew) * 3 + vid_sign_state(en);
            let res = mdl.decode_residual_2d(dec, ectx, sctx);
            plane[idx] = (pred + res).clamp(0, 255) as u8;
            res_buf[idx] = res.clamp(-255, 255) as i16;
        }
    }
    plane
}

fn encode_plane_block_v4(
    cur: &[u8],
    prev: &[u8],
    res_frame: &mut [i16],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    mode: BlockMode,
    mvx_h: i32,
    mvy_h: i32,
    model: &mut crate::rangecoder::BitLevelResidualModel,
    enc: &mut RangeEncoder,
) {
    let mut tdiff = [[0i32; BLK + 1]; BLK + 1];
    let mut e_wp = [[[0u32; 3]; BLK + 1]; BLK + 1];
    for dy in 0..bh {
        let cy = y0 + dy;
        for dx in 0..bw {
            let cx = x0 + dx;
            let idx = cy * w + cx;
            let actual = cur[idx] as i32;
            let pred = match mode {
                BlockMode::InterMc => sample_halfpel(prev, w, h, cx, cy, mvx_h, mvy_h),
                BlockMode::Inter3dWp => {
                    let p_temp = sample_halfpel(prev, w, h, cx, cy, mvx_h, mvy_h);
                    let p_spat = if cx == 0 && cy == 0 {
                        128
                    } else if cy == 0 {
                        cur[idx - 1] as i32
                    } else if cx == 0 {
                        cur[idx - w] as i32
                    } else {
                        med(cur[idx - 1] as i32, cur[idx - w] as i32, cur[idx - w - 1] as i32)
                    };
                    let td_pred = if dy == 0 && dx == 0 {
                        0
                    } else if dy == 0 {
                        tdiff[1][dx]
                    } else if dx == 0 {
                        tdiff[dy][1]
                    } else {
                        med(tdiff[dy + 1][dx], tdiff[dy][dx + 1], tdiff[dy][dx])
                    };
                    let p_3d = (p_temp + td_pred).clamp(0, 255);
                    let subs = [p_temp, p_3d, p_spat];
                    let mut num: i64 = 0;
                    let mut den: i64 = 0;
                    for k in 0..3 {
                        let e = e_wp[dy + 1][dx][k] + e_wp[dy][dx + 1][k] + (e_wp[dy][dx][k] >> 1) + 1;
                        let wt = (4096u32 / e).max(1) as i64;
                        num += wt * (subs[k] as i64);
                        den += wt;
                    }
                    let p_blend = ((num + (den >> 1)) / den) as i32;
                    tdiff[dy + 1][dx + 1] = actual - p_temp;
                    for k in 0..3 {
                        e_wp[dy + 1][dx + 1][k] = (actual - subs[k]).unsigned_abs().min(512);
                    }
                    p_blend
                }
                BlockMode::IntraMed => {
                    if cx == 0 && cy == 0 {
                        128
                    } else if cy == 0 {
                        cur[idx - 1] as i32
                    } else if cx == 0 {
                        cur[idx - w] as i32
                    } else {
                        med(cur[idx - 1] as i32, cur[idx - w] as i32, cur[idx - w - 1] as i32)
                    }
                }
                _ => unreachable!(),
            };
            let res = actual - pred;
            let ew = if cx > 0 { res_frame[idx - 1] } else { 0 };
            let en = if cy > 0 { res_frame[idx - w] } else { 0 };
            let enw = if cx > 0 && cy > 0 { res_frame[idx - w - 1] } else { 0 };
            let energy = ((ew.abs() as u32) * 3 + (en.abs() as u32) * 3 + (enw.abs() as u32)) >> 1;
            let ectx = if energy == 0 { 0 } else { (32 - energy.leading_zeros()) as usize }.min(15);
            let sctx = vid_sign_state(ew) * 3 + vid_sign_state(en);
            model.encode_residual_2d(enc, res, ectx, sctx);
            res_frame[idx] = res.clamp(-255, 255) as i16;
        }
    }
}

fn decode_plane_block_v4(
    out: &mut [u8],
    prev: &[u8],
    res_frame: &mut [i16],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    mode: BlockMode,
    mvx_h: i32,
    mvy_h: i32,
    model: &mut crate::rangecoder::BitLevelResidualModel,
    dec: &mut RangeDecoder,
) {
    let mut tdiff = [[0i32; BLK + 1]; BLK + 1];
    let mut e_wp = [[[0u32; 3]; BLK + 1]; BLK + 1];
    for dy in 0..bh {
        let cy = y0 + dy;
        for dx in 0..bw {
            let cx = x0 + dx;
            let idx = cy * w + cx;
            let (pred, p_temp, subs) = match mode {
                BlockMode::InterMc => (sample_halfpel(prev, w, h, cx, cy, mvx_h, mvy_h), 0, [0; 3]),
                BlockMode::Inter3dWp => {
                    let p_temp = sample_halfpel(prev, w, h, cx, cy, mvx_h, mvy_h);
                    let p_spat = if cx == 0 && cy == 0 {
                        128
                    } else if cy == 0 {
                        out[idx - 1] as i32
                    } else if cx == 0 {
                        out[idx - w] as i32
                    } else {
                        med(out[idx - 1] as i32, out[idx - w] as i32, out[idx - w - 1] as i32)
                    };
                    let td_pred = if dy == 0 && dx == 0 {
                        0
                    } else if dy == 0 {
                        tdiff[1][dx]
                    } else if dx == 0 {
                        tdiff[dy][1]
                    } else {
                        med(tdiff[dy + 1][dx], tdiff[dy][dx + 1], tdiff[dy][dx])
                    };
                    let p_3d = (p_temp + td_pred).clamp(0, 255);
                    let subs = [p_temp, p_3d, p_spat];
                    let mut num: i64 = 0;
                    let mut den: i64 = 0;
                    for k in 0..3 {
                        let e = e_wp[dy + 1][dx][k] + e_wp[dy][dx + 1][k] + (e_wp[dy][dx][k] >> 1) + 1;
                        let wt = (4096u32 / e).max(1) as i64;
                        num += wt * (subs[k] as i64);
                        den += wt;
                    }
                    (((num + (den >> 1)) / den) as i32, p_temp, subs)
                }
                BlockMode::IntraMed => {
                    let p = if cx == 0 && cy == 0 {
                        128
                    } else if cy == 0 {
                        out[idx - 1] as i32
                    } else if cx == 0 {
                        out[idx - w] as i32
                    } else {
                        med(out[idx - 1] as i32, out[idx - w] as i32, out[idx - w - 1] as i32)
                    };
                    (p, 0, [0; 3])
                }
                _ => unreachable!(),
            };
            let ew = if cx > 0 { res_frame[idx - 1] } else { 0 };
            let en = if cy > 0 { res_frame[idx - w] } else { 0 };
            let enw = if cx > 0 && cy > 0 { res_frame[idx - w - 1] } else { 0 };
            let energy = ((ew.abs() as u32) * 3 + (en.abs() as u32) * 3 + (enw.abs() as u32)) >> 1;
            let ectx = if energy == 0 { 0 } else { (32 - energy.leading_zeros()) as usize }.min(15);
            let sctx = vid_sign_state(ew) * 3 + vid_sign_state(en);
            let res = model.decode_residual_2d(dec, ectx, sctx);
            let actual = (pred + res).clamp(0, 255);
            out[idx] = actual as u8;
            res_frame[idx] = res.clamp(-255, 255) as i16;
            if mode == BlockMode::Inter3dWp {
                tdiff[dy + 1][dx + 1] = actual - p_temp;
                for k in 0..3 {
                    e_wp[dy + 1][dx + 1][k] = (actual - subs[k]).unsigned_abs().min(512);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_p_frame_v4(
    cur_y: &[u8], cur_u: &[u8], cur_v: &[u8],
    prev_y: &[u8], prev_u: &[u8], prev_v: &[u8],
    w: usize, h: usize, uw: usize, uh: usize,
    enc: &mut RangeEncoder,
) {
    let bx_cnt = (w + BLK - 1) / BLK;
    let by_cnt = (h + BLK - 1) / BLK;
    let mut mv_grid_x = vec![0i32; bx_cnt * by_cnt];
    let mut mv_grid_y = vec![0i32; bx_cnt * by_cnt];
    let mut res_y = vec![0i16; w * h];
    let mut res_u = vec![0i16; uw * uh];
    let mut res_v = vec![0i16; uw * uh];

    let mut split_m = BinModel::new();
    let mut skip_m = [BinModel::new(); 4];
    let mut exact_mv_m = BinModel::new();
    let mut intra_m = BinModel::new();
    let mut wp_m = BinModel::new();
    let mut mvx_m = RiceRangeModel::new();
    let mut mvy_m = RiceRangeModel::new();
    let mut y_m = crate::rangecoder::BitLevelResidualModel::new();
    let mut u_m = crate::rangecoder::BitLevelResidualModel::new();
    let mut v_m = crate::rangecoder::BitLevelResidualModel::new();
    let mut prev_skip_row = vec![0u8; bx_cnt];

    for by in 0..by_cnt {
        let y0 = by * BLK;
        let bh = BLK.min(h - y0);
        let mut left_skip = 0u8;
        for bx in 0..bx_cnt {
            let x0 = bx * BLK;
            let bw = BLK.min(w - x0);
            let idx_b = by * bx_cnt + bx;

            let mut preds_x = Vec::with_capacity(3);
            let mut preds_y = Vec::with_capacity(3);
            if bx > 0 { preds_x.push(mv_grid_x[idx_b - 1]); preds_y.push(mv_grid_y[idx_b - 1]); }
            if by > 0 { preds_x.push(mv_grid_x[idx_b - bx_cnt]); preds_y.push(mv_grid_y[idx_b - bx_cnt]); }
            if by > 0 && bx + 1 < bx_cnt { preds_x.push(mv_grid_x[idx_b - bx_cnt + 1]); preds_y.push(mv_grid_y[idx_b - bx_cnt + 1]); }
            let (pmvx, pmvy) = match preds_x.len() {
                0 => (0, 0),
                1 => (preds_x[0], preds_y[0]),
                2 => ((preds_x[0] + preds_x[1]) / 2, (preds_y[0] + preds_y[1]) / 2),
                _ => (median3(preds_x[0], preds_x[1], preds_x[2]), median3(preds_y[0], preds_y[1], preds_y[2])),
            };

            let d16 = decide_region(cur_y, cur_u, cur_v, prev_y, prev_u, prev_v, w, h, 2, 2, x0, y0, bw, bh, (pmvx, pmvy), &[(pmvx, pmvy), (0, 0)]);
            let mut do_split = false;
            let mut subs_dec: [SubDecision; 4] = std::array::from_fn(|_| SubDecision { mode: BlockMode::Skip, mvx_h: 0, mvy_h: 0, cost: 0 });
            if bw == BLK && bh == BLK && !matches!(d16.mode, BlockMode::Skip | BlockMode::CopyMv) && d16.cost > 480 {
                let mut sum_sub_cost = 120u64;
                for sy in 0..2 {
                    for sx in 0..2 {
                        let d8 = decide_region(cur_y, cur_u, cur_v, prev_y, prev_u, prev_v, w, h, 2, 2, x0 + sx * 8, y0 + sy * 8, 8, 8, (d16.mvx_h, d16.mvy_h), &[(d16.mvx_h, d16.mvy_h), (0, 0)]);
                        sum_sub_cost += d8.cost as u64;
                        subs_dec[sy * 2 + sx] = d8;
                    }
                }
                if sum_sub_cost + 96 < d16.cost as u64 {
                    do_split = true;
                }
            }

            let skip_ctx = (left_skip as usize) + (prev_skip_row[bx] as usize) * 2;
            if bw == BLK && bh == BLK {
                enc.encode_model(if do_split { 1 } else { 0 }, &mut split_m);
            }
            let mut emit_sub_v4 = |d: &SubDecision, sx0: usize, sy0: usize, sbw: usize, sbh: usize, px_mv: i32, py_mv: i32, sctx: usize| {
                if d.mode == BlockMode::Skip {
                    enc.encode_model(1, &mut skip_m[sctx]);
                    return;
                }
                enc.encode_model(0, &mut skip_m[sctx]);
                if d.mode == BlockMode::CopyMv {
                    enc.encode_model(1, &mut exact_mv_m);
                    mvx_m.encode_residual(enc, d.mvx_h - px_mv);
                    mvy_m.encode_residual(enc, d.mvy_h - py_mv);
                    return;
                }
                enc.encode_model(0, &mut exact_mv_m);
                if d.mode == BlockMode::IntraMed {
                    enc.encode_model(1, &mut intra_m);
                } else {
                    enc.encode_model(0, &mut intra_m);
                    enc.encode_model(if d.mode == BlockMode::Inter3dWp { 1 } else { 0 }, &mut wp_m);
                    mvx_m.encode_residual(enc, d.mvx_h - px_mv);
                    mvy_m.encode_residual(enc, d.mvy_h - py_mv);
                }
                encode_plane_block_v4(cur_y, prev_y, &mut res_y, w, h, sx0, sy0, sbw, sbh, d.mode, d.mvx_h, d.mvy_h, &mut y_m, enc);
                let ux0 = sx0 / 2;
                let uy0 = sy0 / 2;
                let ubw = ((sx0 + sbw + 1) / 2).min(uw) - ux0;
                let ubh = ((sy0 + sbh + 1) / 2).min(uh) - uy0;
                let cmvx = d.mvx_h / 2;
                let cmvy = d.mvy_h / 2;
                encode_plane_block_v4(cur_u, prev_u, &mut res_u, uw, uh, ux0, uy0, ubw, ubh, d.mode, cmvx, cmvy, &mut u_m, enc);
                encode_plane_block_v4(cur_v, prev_v, &mut res_v, uw, uh, ux0, uy0, ubw, ubh, d.mode, cmvx, cmvy, &mut v_m, enc);
            };

            if do_split {
                for sy in 0..2 {
                    for sx in 0..2 {
                        let d8 = &subs_dec[sy * 2 + sx];
                        emit_sub_v4(d8, x0 + sx * 8, y0 + sy * 8, 8, 8, pmvx, pmvy, skip_ctx);
                    }
                }
                let last_is_mv = matches!(subs_dec[3].mode, BlockMode::CopyMv | BlockMode::InterMc | BlockMode::Inter3dWp);
                mv_grid_x[idx_b] = if last_is_mv { subs_dec[3].mvx_h } else { 0 };
                mv_grid_y[idx_b] = if last_is_mv { subs_dec[3].mvy_h } else { 0 };
                left_skip = 0;
                prev_skip_row[bx] = 0;
            } else {
                emit_sub_v4(&d16, x0, y0, bw, bh, pmvx, pmvy, skip_ctx);
                let is_mv = matches!(d16.mode, BlockMode::CopyMv | BlockMode::InterMc | BlockMode::Inter3dWp);
                mv_grid_x[idx_b] = if is_mv { d16.mvx_h } else { 0 };
                mv_grid_y[idx_b] = if is_mv { d16.mvy_h } else { 0 };
                let is_sk = (d16.mode == BlockMode::Skip) as u8;
                left_skip = is_sk;
                prev_skip_row[bx] = is_sk;
            }
        }
    }
}

fn decode_p_frame_v4(
    prev_y: &[u8], prev_u: &[u8], prev_v: &[u8],
    w: usize, h: usize, uw: usize, uh: usize,
    dec: &mut RangeDecoder,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let bx_cnt = (w + BLK - 1) / BLK;
    let by_cnt = (h + BLK - 1) / BLK;
    let mut mv_grid_x = vec![0i32; bx_cnt * by_cnt];
    let mut mv_grid_y = vec![0i32; bx_cnt * by_cnt];
    let mut out_y = vec![0u8; w * h];
    let mut out_u = vec![0u8; uw * uh];
    let mut out_v = vec![0u8; uw * uh];
    let mut res_y = vec![0i16; w * h];
    let mut res_u = vec![0i16; uw * uh];
    let mut res_v = vec![0i16; uw * uh];

    let mut split_m = BinModel::new();
    let mut skip_m = [BinModel::new(); 4];
    let mut exact_mv_m = BinModel::new();
    let mut intra_m = BinModel::new();
    let mut wp_m = BinModel::new();
    let mut mvx_m = RiceRangeModel::new();
    let mut mvy_m = RiceRangeModel::new();
    let mut y_m = crate::rangecoder::BitLevelResidualModel::new();
    let mut u_m = crate::rangecoder::BitLevelResidualModel::new();
    let mut v_m = crate::rangecoder::BitLevelResidualModel::new();
    let mut prev_skip_row = vec![0u8; bx_cnt];

    for by in 0..by_cnt {
        let y0 = by * BLK;
        let bh = BLK.min(h - y0);
        let mut left_skip = 0u8;
        for bx in 0..bx_cnt {
            let x0 = bx * BLK;
            let bw = BLK.min(w - x0);
            let idx_b = by * bx_cnt + bx;

            let mut preds_x = Vec::with_capacity(3);
            let mut preds_y = Vec::with_capacity(3);
            if bx > 0 { preds_x.push(mv_grid_x[idx_b - 1]); preds_y.push(mv_grid_y[idx_b - 1]); }
            if by > 0 { preds_x.push(mv_grid_x[idx_b - bx_cnt]); preds_y.push(mv_grid_y[idx_b - bx_cnt]); }
            if by > 0 && bx + 1 < bx_cnt { preds_x.push(mv_grid_x[idx_b - bx_cnt + 1]); preds_y.push(mv_grid_y[idx_b - bx_cnt + 1]); }
            let (pmvx, pmvy) = match preds_x.len() {
                0 => (0, 0),
                1 => (preds_x[0], preds_y[0]),
                2 => ((preds_x[0] + preds_x[1]) / 2, (preds_y[0] + preds_y[1]) / 2),
                _ => (median3(preds_x[0], preds_x[1], preds_x[2]), median3(preds_y[0], preds_y[1], preds_y[2])),
            };

            let skip_ctx = (left_skip as usize) + (prev_skip_row[bx] as usize) * 2;
            let do_split = if bw == BLK && bh == BLK { dec.decode_model(&mut split_m) == 1 } else { false };
            let mut dec_sub_v4 = |sx0: usize, sy0: usize, sbw: usize, sbh: usize, px_mv: i32, py_mv: i32, sctx: usize| -> (BlockMode, i32, i32) {
                if dec.decode_model(&mut skip_m[sctx]) == 1 {
                    for dy in 0..sbh {
                        for dx in 0..sbw {
                            let i = (sy0 + dy) * w + (sx0 + dx);
                            out_y[i] = prev_y[i];
                        }
                    }
                    let ux0 = sx0 / 2; let uy0 = sy0 / 2;
                    let ubw = ((sx0 + sbw + 1) / 2).min(uw) - ux0;
                    let ubh = ((sy0 + sbh + 1) / 2).min(uh) - uy0;
                    for dy in 0..ubh {
                        for dx in 0..ubw {
                            let i = (uy0 + dy) * uw + (ux0 + dx);
                            out_u[i] = prev_u[i];
                            out_v[i] = prev_v[i];
                        }
                    }
                    return (BlockMode::Skip, 0, 0);
                }
                if dec.decode_model(&mut exact_mv_m) == 1 {
                    let mvx = px_mv + mvx_m.decode_residual(dec);
                    let mvy = py_mv + mvy_m.decode_residual(dec);
                    for dy in 0..sbh {
                        for dx in 0..sbw {
                            let cx = sx0 + dx; let cy = sy0 + dy;
                            out_y[cy * w + cx] = sample_halfpel(prev_y, w, h, cx, cy, mvx, mvy) as u8;
                        }
                    }
                    let ux0 = sx0 / 2; let uy0 = sy0 / 2;
                    let ubw = ((sx0 + sbw + 1) / 2).min(uw) - ux0;
                    let ubh = ((sy0 + sbh + 1) / 2).min(uh) - uy0;
                    let cmvx = mvx / 2; let cmvy = mvy / 2;
                    for dy in 0..ubh {
                        for dx in 0..ubw {
                            let cx = ux0 + dx; let cy = uy0 + dy;
                            out_u[cy * uw + cx] = sample_halfpel(prev_u, uw, uh, cx, cy, cmvx, cmvy) as u8;
                            out_v[cy * uw + cx] = sample_halfpel(prev_v, uw, uh, cx, cy, cmvx, cmvy) as u8;
                        }
                    }
                    return (BlockMode::CopyMv, mvx, mvy);
                }
                let (mode, mvx, mvy) = if dec.decode_model(&mut intra_m) == 1 {
                    (BlockMode::IntraMed, 0, 0)
                } else {
                    let m = if dec.decode_model(&mut wp_m) == 1 { BlockMode::Inter3dWp } else { BlockMode::InterMc };
                    let mx = px_mv + mvx_m.decode_residual(dec);
                    let my = py_mv + mvy_m.decode_residual(dec);
                    (m, mx, my)
                };
                decode_plane_block_v4(&mut out_y, prev_y, &mut res_y, w, h, sx0, sy0, sbw, sbh, mode, mvx, mvy, &mut y_m, dec);
                let ux0 = sx0 / 2; let uy0 = sy0 / 2;
                let ubw = ((sx0 + sbw + 1) / 2).min(uw) - ux0;
                let ubh = ((sy0 + sbh + 1) / 2).min(uh) - uy0;
                let cmvx = mvx / 2; let cmvy = mvy / 2;
                decode_plane_block_v4(&mut out_u, prev_u, &mut res_u, uw, uh, ux0, uy0, ubw, ubh, mode, cmvx, cmvy, &mut u_m, dec);
                decode_plane_block_v4(&mut out_v, prev_v, &mut res_v, uw, uh, ux0, uy0, ubw, ubh, mode, cmvx, cmvy, &mut v_m, dec);
                (mode, mvx, mvy)
            };

            if do_split {
                let mut last_mv = (0, 0);
                for sy in 0..2 {
                    for sx in 0..2 {
                        let (_, mx, my) = dec_sub_v4(x0 + sx * 8, y0 + sy * 8, 8, 8, pmvx, pmvy, skip_ctx);
                        last_mv = (mx, my);
                    }
                }
                mv_grid_x[idx_b] = last_mv.0;
                mv_grid_y[idx_b] = last_mv.1;
                left_skip = 0;
                prev_skip_row[bx] = 0;
            } else {
                let (m, mx, my) = dec_sub_v4(x0, y0, bw, bh, pmvx, pmvy, skip_ctx);
                mv_grid_x[idx_b] = mx;
                mv_grid_y[idx_b] = my;
                let is_sk = (m == BlockMode::Skip) as u8;
                left_skip = is_sk;
                prev_skip_row[bx] = is_sk;
            }
        }
    }
    (out_y, out_u, out_v)
}

/// SubShannon v4 Pure-Rust Bit-Exact Video (Y4M 4:2:0) with 2D-BitLevelResidualModel + 3D-WP + Half-Pel MC.
pub fn video_y4m_exact_v4_forward(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let parsed = parse_y4m(data)?;
    let w = parsed.w;
    let h = parsed.h;
    let uw = w / 2;
    let uh = h / 2;
    let nf = parsed.frames_y.len();
    let mut enc = RangeEncoder::new(data.len() / 5 + 4096);

    encode_intra_plane_v4(parsed.frames_y[0], w, h, &mut enc);
    encode_intra_plane_v4(parsed.frames_u[0], uw, uh, &mut enc);
    encode_intra_plane_v4(parsed.frames_v[0], uw, uh, &mut enc);

    for f in 1..nf {
        encode_p_frame_v4(
            parsed.frames_y[f], parsed.frames_u[f], parsed.frames_v[f],
            parsed.frames_y[f - 1], parsed.frames_u[f - 1], parsed.frames_v[f - 1],
            w, h, uw, uh, &mut enc,
        );
    }

    let payload = enc.finish();
    let mut meta = Vec::with_capacity(parsed.stream_header.len() + parsed.trailer.len() + nf * 16 + 32);
    meta.extend_from_slice(&(w as u32).to_le_bytes());
    meta.extend_from_slice(&(h as u32).to_le_bytes());
    meta.extend_from_slice(&(nf as u32).to_le_bytes());
    meta.extend_from_slice(&(parsed.stream_header.len() as u32).to_le_bytes());
    meta.extend_from_slice(parsed.stream_header);
    meta.extend_from_slice(&(parsed.trailer.len() as u32).to_le_bytes());
    meta.extend_from_slice(parsed.trailer);
    for fh in &parsed.frame_headers {
        meta.extend_from_slice(&(fh.len() as u32).to_le_bytes());
        meta.extend_from_slice(fh);
    }
    Some((meta, payload))
}

pub fn video_y4m_exact_v4_inverse(meta: &[u8], payload: &[u8]) -> Result<Vec<u8>, String> {
    if meta.len() < 20 {
        return Err("Video v4 meta too short".to_string());
    }
    let mut pos = 0usize;
    let w = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize; pos += 4;
    let h = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize; pos += 4;
    let nf = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize; pos += 4;
    let fh_len = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize; pos += 4;
    let file_hdr = &meta[pos..pos + fh_len]; pos += fh_len;
    let tr_len = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize; pos += 4;
    let trailer = &meta[pos..pos + tr_len]; pos += tr_len;
    let mut fhdrs = Vec::with_capacity(nf);
    for _ in 0..nf {
        let l = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize; pos += 4;
        fhdrs.push(&meta[pos..pos + l]); pos += l;
    }

    let uw = w / 2;
    let uh = h / 2;
    let mut dec = RangeDecoder::new(payload);
    let mut out = Vec::with_capacity(file_hdr.len() + nf * (w * h * 3 / 2 + 10) + trailer.len());
    out.extend_from_slice(file_hdr);

    let mut prev_y = decode_intra_plane_v4(w, h, &mut dec);
    let mut prev_u = decode_intra_plane_v4(uw, uh, &mut dec);
    let mut prev_v = decode_intra_plane_v4(uw, uh, &mut dec);
    out.extend_from_slice(fhdrs[0]);
    out.extend_from_slice(&prev_y);
    out.extend_from_slice(&prev_u);
    out.extend_from_slice(&prev_v);

    for f in 1..nf {
        let (ny, nu, nv) = decode_p_frame_v4(&prev_y, &prev_u, &prev_v, w, h, uw, uh, &mut dec);
        out.extend_from_slice(fhdrs[f]);
        out.extend_from_slice(&ny);
        out.extend_from_slice(&nu);
        out.extend_from_slice(&nv);
        prev_y = ny;
        prev_u = nu;
        prev_v = nv;
    }
    out.extend_from_slice(trailer);
    Ok(out)
}

// ============================================================================
// Loop 8: Closed-Loop Video Near-Lossless v4 (--tau) + POCS Soft Decoding
// Guarantees |orig - recon| <= tau on every Y/U/V sample with zero temporal drift!
// ============================================================================

#[inline(always)]
fn nl_quant_vid(err: i32, tau: i32) -> (i32, i32) {
    let step = 2 * tau + 1;
    let q = if err >= 0 { (err + tau) / step } else { -((-err + tau) / step) };
    (q, q * step)
}

fn encode_intra_plane_nl(plane: &[u8], w: usize, h: usize, tau: i32, enc: &mut RangeEncoder) -> Vec<u8> {
    let mut mdl = crate::rangecoder::BitLevelResidualModel::new();
    let mut rec = vec![0u8; w * h];
    let mut q_buf = vec![0i16; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let pred = if x == 0 && y == 0 {
                128
            } else if y == 0 {
                rec[idx - 1] as i32
            } else if x == 0 {
                rec[idx - w] as i32
            } else {
                med(rec[idx - 1] as i32, rec[idx - w] as i32, rec[idx - w - 1] as i32)
            };
            let (q, dq) = nl_quant_vid(plane[idx] as i32 - pred, tau);
            rec[idx] = (pred + dq).clamp(0, 255) as u8;
            let qw = if x > 0 { q_buf[idx - 1] } else { 0 };
            let qn = if y > 0 { q_buf[idx - w] } else { 0 };
            let energy = ((qw.abs() as u32) * 3 + (qn.abs() as u32) * 3) >> 1;
            let ectx = if energy == 0 { 0 } else { (32 - energy.leading_zeros()) as usize }.min(15);
            mdl.encode_residual_2d(enc, q, ectx, vid_sign_state(qw) * 3 + vid_sign_state(qn));
            q_buf[idx] = q.clamp(-255, 255) as i16;
        }
    }
    rec
}

fn decode_intra_plane_nl(w: usize, h: usize, tau: i32, dec: &mut RangeDecoder) -> Vec<u8> {
    let mut mdl = crate::rangecoder::BitLevelResidualModel::new();
    let mut rec = vec![0u8; w * h];
    let mut q_buf = vec![0i16; w * h];
    let step = 2 * tau + 1;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let pred = if x == 0 && y == 0 {
                128
            } else if y == 0 {
                rec[idx - 1] as i32
            } else if x == 0 {
                rec[idx - w] as i32
            } else {
                med(rec[idx - 1] as i32, rec[idx - w] as i32, rec[idx - w - 1] as i32)
            };
            let qw = if x > 0 { q_buf[idx - 1] } else { 0 };
            let qn = if y > 0 { q_buf[idx - w] } else { 0 };
            let energy = ((qw.abs() as u32) * 3 + (qn.abs() as u32) * 3) >> 1;
            let ectx = if energy == 0 { 0 } else { (32 - energy.leading_zeros()) as usize }.min(15);
            let q = mdl.decode_residual_2d(dec, ectx, vid_sign_state(qw) * 3 + vid_sign_state(qn));
            rec[idx] = (pred + q * step).clamp(0, 255) as u8;
            q_buf[idx] = q.clamp(-255, 255) as i16;
        }
    }
    rec
}

pub fn video_y4m_near_lossless_v4_forward(data: &[u8], tau: u16) -> Option<(Vec<u8>, Vec<u8>)> {
    let parsed = parse_y4m(data)?;
    let w = parsed.w;
    let h = parsed.h;
    let uw = w / 2;
    let uh = h / 2;
    let nf = parsed.frames_y.len();
    let tau_i = (tau as i32).clamp(1, 32);
    let mut enc = RangeEncoder::new(data.len() / 8 + 4096);

    let mut prev_y = encode_intra_plane_nl(parsed.frames_y[0], w, h, tau_i, &mut enc);
    let mut prev_u = encode_intra_plane_nl(parsed.frames_u[0], uw, uh, tau_i, &mut enc);
    let mut prev_v = encode_intra_plane_nl(parsed.frames_v[0], uw, uh, tau_i, &mut enc);

    let bx_cnt = (w + BLK - 1) / BLK;
    let by_cnt = (h + BLK - 1) / BLK;
    for f in 1..nf {
        let (cur_y, cur_u, cur_v) = (parsed.frames_y[f], parsed.frames_u[f], parsed.frames_v[f]);
        let mut rec_y = vec![0u8; w * h];
        let mut rec_u = vec![0u8; uw * uh];
        let mut rec_v = vec![0u8; uw * uh];
        let mut qy_buf = vec![0i16; w * h];
        let mut qu_buf = vec![0i16; uw * uh];
        let mut qv_buf = vec![0i16; uw * uh];
        let mut skip_m = BinModel::new();
        let mut mvx_m = RiceRangeModel::new();
        let mut mvy_m = RiceRangeModel::new();
        let mut ym = crate::rangecoder::BitLevelResidualModel::new();
        let mut um = crate::rangecoder::BitLevelResidualModel::new();
        let mut vm = crate::rangecoder::BitLevelResidualModel::new();
        let mut pmvx = 0i32;
        let mut pmvy = 0i32;

        for by in 0..by_cnt {
            let y0 = by * BLK;
            let bh = BLK.min(h - y0);
            for bx in 0..bx_cnt {
                let x0 = bx * BLK;
                let bw = BLK.min(w - x0);
                // Near-lossless SKIP check: if EVERY pixel in 16x16 Y and 8x8 U/V is within tau of prev_rec -> SKIP!
                let mut can_skip = true;
                'chk: for dy in 0..bh {
                    for dx in 0..bw {
                        let i = (y0 + dy) * w + (x0 + dx);
                        if (cur_y[i] as i32 - prev_y[i] as i32).abs() > tau_i { can_skip = false; break 'chk; }
                    }
                }
                let ux0 = x0 / 2; let uy0 = y0 / 2;
                let ubw = ((x0 + bw + 1) / 2).min(uw) - ux0;
                let ubh = ((y0 + bh + 1) / 2).min(uh) - uy0;
                if can_skip {
                    'chk_uv: for dy in 0..ubh {
                        for dx in 0..ubw {
                            let i = (uy0 + dy) * uw + (ux0 + dx);
                            if (cur_u[i] as i32 - prev_u[i] as i32).abs() > tau_i || (cur_v[i] as i32 - prev_v[i] as i32).abs() > tau_i {
                                can_skip = false; break 'chk_uv;
                            }
                        }
                    }
                }
                if can_skip {
                    enc.encode_model(1, &mut skip_m);
                    for dy in 0..bh {
                        for dx in 0..bw {
                            let i = (y0 + dy) * w + (x0 + dx);
                            rec_y[i] = prev_y[i];
                        }
                    }
                    for dy in 0..ubh {
                        for dx in 0..ubw {
                            let i = (uy0 + dy) * uw + (ux0 + dx);
                            rec_u[i] = prev_u[i];
                            rec_v[i] = prev_v[i];
                        }
                    }
                    pmvx = 0; pmvy = 0;
                    continue;
                }
                enc.encode_model(0, &mut skip_m);
                let (mvx, mvy, _) = estimate_mv_halfpel(cur_y, &prev_y, w, h, x0, y0, bw, bh, (pmvx, pmvy), &[(pmvx, pmvy), (0, 0)]);
                mvx_m.encode_residual(&mut enc, mvx - pmvx);
                mvy_m.encode_residual(&mut enc, mvy - pmvy);
                pmvx = mvx; pmvy = mvy;

                for dy in 0..bh {
                    let cy = y0 + dy;
                    for dx in 0..bw {
                        let cx = x0 + dx;
                        let i = cy * w + cx;
                        let p = sample_halfpel(&prev_y, w, h, cx, cy, mvx, mvy);
                        let (q, dq) = nl_quant_vid(cur_y[i] as i32 - p, tau_i);
                        rec_y[i] = (p + dq).clamp(0, 255) as u8;
                        let qw = if cx > 0 { qy_buf[i - 1] } else { 0 };
                        let qn = if cy > 0 { qy_buf[i - w] } else { 0 };
                        let en = ((qw.abs() as u32) * 3 + (qn.abs() as u32) * 3) >> 1;
                        let ectx = if en == 0 { 0 } else { (32 - en.leading_zeros()) as usize }.min(15);
                        ym.encode_residual_2d(&mut enc, q, ectx, vid_sign_state(qw) * 3 + vid_sign_state(qn));
                        qy_buf[i] = q.clamp(-255, 255) as i16;
                    }
                }
                let cmvx = mvx / 2; let cmvy = mvy / 2;
                for (cur_p, prev_p, rec_p, qb, mdl) in [
                    (cur_u, &prev_u, &mut rec_u, &mut qu_buf, &mut um),
                    (cur_v, &prev_v, &mut rec_v, &mut qv_buf, &mut vm),
                ] {
                    for dy in 0..ubh {
                        let cy = uy0 + dy;
                        for dx in 0..ubw {
                            let cx = ux0 + dx;
                            let i = cy * uw + cx;
                            let p = sample_halfpel(prev_p, uw, uh, cx, cy, cmvx, cmvy);
                            let (q, dq) = nl_quant_vid(cur_p[i] as i32 - p, tau_i);
                            rec_p[i] = (p + dq).clamp(0, 255) as u8;
                            let qw = if cx > 0 { qb[i - 1] } else { 0 };
                            let qn = if cy > 0 { qb[i - uw] } else { 0 };
                            let en = ((qw.abs() as u32) * 3 + (qn.abs() as u32) * 3) >> 1;
                            let ectx = if en == 0 { 0 } else { (32 - en.leading_zeros()) as usize }.min(15);
                            mdl.encode_residual_2d(&mut enc, q, ectx, vid_sign_state(qw) * 3 + vid_sign_state(qn));
                            qb[i] = q.clamp(-255, 255) as i16;
                        }
                    }
                }
            }
        }
        prev_y = rec_y;
        prev_u = rec_u;
        prev_v = rec_v;
    }

    let payload = enc.finish();
    let mut meta = Vec::with_capacity(parsed.stream_header.len() + parsed.trailer.len() + nf * 16 + 34);
    meta.extend_from_slice(&(w as u32).to_le_bytes());
    meta.extend_from_slice(&(h as u32).to_le_bytes());
    meta.extend_from_slice(&(nf as u32).to_le_bytes());
    meta.extend_from_slice(&tau.to_le_bytes());
    meta.extend_from_slice(&(parsed.stream_header.len() as u32).to_le_bytes());
    meta.extend_from_slice(parsed.stream_header);
    meta.extend_from_slice(&(parsed.trailer.len() as u32).to_le_bytes());
    meta.extend_from_slice(parsed.trailer);
    for fh in &parsed.frame_headers {
        meta.extend_from_slice(&(fh.len() as u32).to_le_bytes());
        meta.extend_from_slice(fh);
    }
    Some((meta, payload))
}

pub fn video_y4m_near_lossless_v4_inverse(meta: &[u8], payload: &[u8]) -> Result<Vec<u8>, String> {
    if meta.len() < 22 {
        return Err("Video NL v4 meta too short".to_string());
    }
    let mut pos = 0usize;
    let w = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize; pos += 4;
    let h = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize; pos += 4;
    let nf = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize; pos += 4;
    let tau_i = u16::from_le_bytes(meta[pos..pos + 2].try_into().unwrap()) as i32; pos += 2;
    let fh_len = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize; pos += 4;
    let file_hdr = &meta[pos..pos + fh_len]; pos += fh_len;
    let tr_len = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize; pos += 4;
    let trailer = &meta[pos..pos + tr_len]; pos += tr_len;
    let mut fhdrs = Vec::with_capacity(nf);
    for _ in 0..nf {
        let l = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize; pos += 4;
        fhdrs.push(&meta[pos..pos + l]); pos += l;
    }

    let uw = w / 2;
    let uh = h / 2;
    let step = 2 * tau_i + 1;
    let mut dec = RangeDecoder::new(payload);
    let mut out = Vec::with_capacity(file_hdr.len() + nf * (w * h * 3 / 2 + 10) + trailer.len());
    out.extend_from_slice(file_hdr);

    let emit_plane = |dst: &mut Vec<u8>, pl: &[u8], pw: usize, ph: usize| {
        if tau_i >= 4 {
            let v_i32: Vec<i32> = pl.iter().map(|&b| b as i32).collect();
            let soft = crate::image::pocs_soft_decode_plane(&v_i32, pw, ph, tau_i);
            for v in soft { dst.push(v.clamp(0, 255) as u8); }
        } else {
            dst.extend_from_slice(pl);
        }
    };

    let mut prev_y = decode_intra_plane_nl(w, h, tau_i, &mut dec);
    let mut prev_u = decode_intra_plane_nl(uw, uh, tau_i, &mut dec);
    let mut prev_v = decode_intra_plane_nl(uw, uh, tau_i, &mut dec);
    out.extend_from_slice(fhdrs[0]);
    emit_plane(&mut out, &prev_y, w, h);
    emit_plane(&mut out, &prev_u, uw, uh);
    emit_plane(&mut out, &prev_v, uw, uh);

    let bx_cnt = (w + BLK - 1) / BLK;
    let by_cnt = (h + BLK - 1) / BLK;
    for f in 1..nf {
        let mut rec_y = vec![0u8; w * h];
        let mut rec_u = vec![0u8; uw * uh];
        let mut rec_v = vec![0u8; uw * uh];
        let mut qy_buf = vec![0i16; w * h];
        let mut qu_buf = vec![0i16; uw * uh];
        let mut qv_buf = vec![0i16; uw * uh];
        let mut skip_m = BinModel::new();
        let mut mvx_m = RiceRangeModel::new();
        let mut mvy_m = RiceRangeModel::new();
        let mut ym = crate::rangecoder::BitLevelResidualModel::new();
        let mut um = crate::rangecoder::BitLevelResidualModel::new();
        let mut vm = crate::rangecoder::BitLevelResidualModel::new();
        let mut pmvx = 0i32;
        let mut pmvy = 0i32;

        for by in 0..by_cnt {
            let y0 = by * BLK;
            let bh = BLK.min(h - y0);
            for bx in 0..bx_cnt {
                let x0 = bx * BLK;
                let bw = BLK.min(w - x0);
                let ux0 = x0 / 2; let uy0 = y0 / 2;
                let ubw = ((x0 + bw + 1) / 2).min(uw) - ux0;
                let ubh = ((y0 + bh + 1) / 2).min(uh) - uy0;
                if dec.decode_model(&mut skip_m) == 1 {
                    for dy in 0..bh {
                        for dx in 0..bw {
                            let i = (y0 + dy) * w + (x0 + dx);
                            rec_y[i] = prev_y[i];
                        }
                    }
                    for dy in 0..ubh {
                        for dx in 0..ubw {
                            let i = (uy0 + dy) * uw + (ux0 + dx);
                            rec_u[i] = prev_u[i];
                            rec_v[i] = prev_v[i];
                        }
                    }
                    pmvx = 0; pmvy = 0;
                    continue;
                }
                let mvx = pmvx + mvx_m.decode_residual(&mut dec);
                let mvy = pmvy + mvy_m.decode_residual(&mut dec);
                pmvx = mvx; pmvy = mvy;
                for dy in 0..bh {
                    let cy = y0 + dy;
                    for dx in 0..bw {
                        let cx = x0 + dx;
                        let i = cy * w + cx;
                        let p = sample_halfpel(&prev_y, w, h, cx, cy, mvx, mvy);
                        let qw = if cx > 0 { qy_buf[i - 1] } else { 0 };
                        let qn = if cy > 0 { qy_buf[i - w] } else { 0 };
                        let en = ((qw.abs() as u32) * 3 + (qn.abs() as u32) * 3) >> 1;
                        let ectx = if en == 0 { 0 } else { (32 - en.leading_zeros()) as usize }.min(15);
                        let q = ym.decode_residual_2d(&mut dec, ectx, vid_sign_state(qw) * 3 + vid_sign_state(qn));
                        rec_y[i] = (p + q * step).clamp(0, 255) as u8;
                        qy_buf[i] = q.clamp(-255, 255) as i16;
                    }
                }
                let cmvx = mvx / 2; let cmvy = mvy / 2;
                for (prev_p, rec_p, qb, mdl) in [
                    (&prev_u, &mut rec_u, &mut qu_buf, &mut um),
                    (&prev_v, &mut rec_v, &mut qv_buf, &mut vm),
                ] {
                    for dy in 0..ubh {
                        let cy = uy0 + dy;
                        for dx in 0..ubw {
                            let cx = ux0 + dx;
                            let i = cy * uw + cx;
                            let p = sample_halfpel(prev_p, uw, uh, cx, cy, cmvx, cmvy);
                            let qw = if cx > 0 { qb[i - 1] } else { 0 };
                            let qn = if cy > 0 { qb[i - uw] } else { 0 };
                            let en = ((qw.abs() as u32) * 3 + (qn.abs() as u32) * 3) >> 1;
                            let ectx = if en == 0 { 0 } else { (32 - en.leading_zeros()) as usize }.min(15);
                            let q = mdl.decode_residual_2d(&mut dec, ectx, vid_sign_state(qw) * 3 + vid_sign_state(qn));
                            rec_p[i] = (p + q * step).clamp(0, 255) as u8;
                            qb[i] = q.clamp(-255, 255) as i16;
                        }
                    }
                }
            }
        }
        out.extend_from_slice(fhdrs[f]);
        emit_plane(&mut out, &rec_y, w, h);
        emit_plane(&mut out, &rec_u, uw, uh);
        emit_plane(&mut out, &rec_v, uw, uh);
        prev_y = rec_y;
        prev_u = rec_u;
        prev_v = rec_v;
    }
    out.extend_from_slice(trailer);
    Ok(out)
}
