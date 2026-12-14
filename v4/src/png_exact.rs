//! Loop 4: Pure-Rust Bit-Exact PNG Recompression (`png_exact`)
//!
//! Eliminates PNG's passive identity fallback on Windows/Linux/macOS with zero external crates:
//! 1. Parses PNG chunks (`IHDR`, contiguous `IDAT`s, ancillary chunks, trailing bytes).
//! 2. Splits `IDAT` zlib stream via `preflate::zlib_split` (preserving exact CMF/FLG/Adler32/DEFLATE quirks).
//! 3. Unfilters PNG scanlines (8-bit `color_type` 0/2/3/6, interlace=0).
//! 4. Races SubShannon's v4 2D pixel coders (`SubGreen+MED/GAP+2D-BitRC`, `2D-LZ77+ColorCache`)
//!    against Planar BWT-CM (`R||G||B[||A]`), choosing the strictly smallest pixel stream.
//! 5. Recomputes exact IEEE CRC32 for every `IDAT` chunk on decode and verifies 100% SHA-256
//!    bit-exactness before accepting.

use crate::entropy::{BackendId, compress_best, decompress_backend};
use crate::image::{decode_rgb_v4_best, encode_rgb_v4_best};
use crate::pdf::{png_refilter_rows, png_unfilter_rows};
use crate::preflate::{zlib_join, zlib_split};

const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const PNGX_MAGIC: &[u8; 4] = b"PNGX";

fn crc32_ieee(chunks: &[&[u8]]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for slice in chunks {
        for &b in *slice {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
            }
        }
    }
    !crc
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn read_u32(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    if *pos + 4 > data.len() {
        return Err("PNGX unexpected EOF".to_string());
    }
    let v = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

/// Parses a standard 8-bit non-interlaced PNG into `(w, h, color_type, pre_idat, post_idat, idat_lens, zlib_bytes)`.
fn parse_png_chunks(data: &[u8]) -> Option<(usize, usize, u8, &[u8], &[u8], Vec<u32>, Vec<u8>)> {
    if data.len() < 33 || &data[0..8] != PNG_SIG {
        return None;
    }
    let mut pos = 8usize;
    let mut w = 0usize;
    let mut h = 0usize;
    let mut color_type = 255u8;
    let mut seen_ihdr = false;

    let mut idat_start: Option<usize> = None;
    let mut idat_end: usize = 0;
    let mut idat_done = false;
    let mut idat_lens = Vec::new();
    let mut zlib_bytes = Vec::new();

    while pos + 12 <= data.len() {
        let len = u32::from_be_bytes(data[pos..pos + 4].try_into().ok()?) as usize;
        let ctype = &data[pos + 4..pos + 8];
        let body_start = pos + 8;
        let chunk_end = body_start.checked_add(len)?.checked_add(4)?;
        if chunk_end > data.len() {
            return None;
        }
        let body = &data[body_start..body_start + len];

        if ctype == b"IHDR" {
            if len != 13 || seen_ihdr {
                return None;
            }
            w = u32::from_be_bytes(body[0..4].try_into().ok()?) as usize;
            h = u32::from_be_bytes(body[4..8].try_into().ok()?) as usize;
            let bit_depth = body[8];
            color_type = body[9];
            let compression = body[10];
            let filter = body[11];
            let interlace = body[12];
            if w == 0 || h == 0 || bit_depth != 8 || compression != 0 || filter != 0 || interlace != 0 {
                return None;
            }
            if !matches!(color_type, 0 | 2 | 3 | 6) {
                return None;
            }
            seen_ihdr = true;
        } else if ctype == b"IDAT" {
            if idat_done {
                return None; // Non-contiguous IDAT chunks -> skip
            }
            if idat_start.is_none() {
                idat_start = Some(pos);
            }
            idat_lens.push(len as u32);
            zlib_bytes.extend_from_slice(body);
            idat_end = chunk_end;
        } else if idat_start.is_some() {
            idat_done = true;
        }

        pos = chunk_end;
        if ctype == b"IEND" {
            break;
        }
    }

    if !seen_ihdr {
        return None;
    }
    let istart = idat_start?;
    if idat_lens.is_empty() || zlib_bytes.len() < 8 {
        return None;
    }
    Some((w, h, color_type, &data[..istart], &data[idat_end..], idat_lens, zlib_bytes))
}

/// Bit-exact PNG forward transform.
pub fn png_exact_forward(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let (w, h, color_type, pre_idat, post_idat, idat_lens, zlib_bytes) = parse_png_chunks(data)?;
    let bpp: usize = match color_type {
        0 | 3 => 1,
        2 => 3,
        6 => 4,
        _ => return None,
    };
    let row_bytes = w.checked_mul(bpp)?;
    let expected_filt_len = h.checked_mul(1 + row_bytes)?;

    // Split zlib stream via Pure-Rust Preflate
    let (wrap, filtered, recon, consumed) = zlib_split(&zlib_bytes)?;
    if filtered.len() != expected_filt_len {
        return None;
    }
    let slack = &zlib_bytes[consumed..];

    // Unfilter PNG scanlines
    let (ftypes, pixels, tail) = png_unfilter_rows(&filtered, row_bytes, bpp)?;
    if !tail.is_empty() || pixels.len() != w * h * bpp {
        return None;
    }

    // Choose strictly smallest pixel representation:
    // pix_mode 0 = raw pixels + compress_best (for gray/palette)
    // pix_mode 1 = planar R||G||B[||A] + compress_best (great for UI/flat screenshots)
    // pix_mode 2 = SubShannon v4 RGB (SubGreen+MED/GAP/2D-LZ77) [+ alpha BWT-CM for RGBA]
    let (pix_mode, v4_submode, pix_backend, pix_comp, alpha_backend, alpha_comp): (
        u8,
        u8,
        BackendId,
        Vec<u8>,
        BackendId,
        Vec<u8>,
    ) = if color_type == 2 || color_type == 6 {
        let n = w * h;
        let mut rgb = Vec::with_capacity(n * 3);
        let mut planar = vec![0u8; n * bpp];
        let mut alpha = if color_type == 6 { Vec::with_capacity(n) } else { Vec::new() };
        for i in 0..n {
            let r = pixels[i * bpp];
            let g = pixels[i * bpp + 1];
            let b = pixels[i * bpp + 2];
            rgb.push(r);
            rgb.push(g);
            rgb.push(b);
            planar[i] = r;
            planar[n + i] = g;
            planar[2 * n + i] = b;
            if color_type == 6 {
                let a = pixels[i * bpp + 3];
                planar[3 * n + i] = a;
                alpha.push(a);
            }
        }

        // Race Planar BWT-CM vs SubShannon v4 2D-BitRC / 2D-LZ77
        let ((pl_b, pl_c), (v4_m, v4_c), (al_b, al_c)) = std::thread::scope(|sc| {
            let h_pl = sc.spawn(|| compress_best(&planar, false, false));
            let h_v4 = sc.spawn(|| encode_rgb_v4_best(&rgb, w, h));
            let h_al = sc.spawn(|| {
                if alpha.is_empty() {
                    (BackendId::Raw, Vec::new())
                } else {
                    compress_best(&alpha, false, false)
                }
            });
            (h_pl.join().unwrap(), h_v4.join().unwrap(), h_al.join().unwrap())
        });

        if v4_c.len() + al_c.len() < pl_c.len() {
            (2u8, v4_m, BackendId::Raw, v4_c, al_b, al_c)
        } else {
            (1u8, 0u8, pl_b, pl_c, BackendId::Raw, Vec::new())
        }
    } else {
        let (pb, pc) = compress_best(&pixels, false, false);
        (0u8, 0u8, pb, pc, BackendId::Raw, Vec::new())
    };

    // Pack auxiliary metadata (pre_idat, post_idat, idat_lens, wrap, slack, ftypes)
    let mut aux = Vec::with_capacity(
        32 + pre_idat.len() + post_idat.len() + idat_lens.len() * 4 + wrap.len() + slack.len() + ftypes.len(),
    );
    push_u32(&mut aux, pre_idat.len() as u32);
    aux.extend_from_slice(pre_idat);
    push_u32(&mut aux, post_idat.len() as u32);
    aux.extend_from_slice(post_idat);
    push_u32(&mut aux, idat_lens.len() as u32);
    for &l in &idat_lens {
        push_u32(&mut aux, l);
    }
    push_u32(&mut aux, wrap.len() as u32);
    aux.extend_from_slice(&wrap);
    push_u32(&mut aux, slack.len() as u32);
    aux.extend_from_slice(slack);
    push_u32(&mut aux, ftypes.len() as u32);
    aux.extend_from_slice(&ftypes);

    let (aux_b, aux_c) = compress_best(&aux, false, false);
    let (recon_b, recon_c) = compress_best(&recon, false, false);

    let mut payload = Vec::with_capacity(64 + pix_comp.len() + alpha_comp.len() + aux_c.len() + recon_c.len());
    payload.extend_from_slice(PNGX_MAGIC);
    push_u32(&mut payload, w as u32);
    push_u32(&mut payload, h as u32);
    payload.push(color_type);
    payload.push(pix_mode);
    payload.push(v4_submode);
    payload.push(pix_backend as u8);
    push_u32(&mut payload, (w * h * bpp) as u32);
    push_u32(&mut payload, pix_comp.len() as u32);
    payload.extend_from_slice(&pix_comp);

    payload.push(alpha_backend as u8);
    push_u32(&mut payload, if color_type == 6 && pix_mode == 2 { (w * h) as u32 } else { 0 });
    push_u32(&mut payload, alpha_comp.len() as u32);
    payload.extend_from_slice(&alpha_comp);

    payload.push(aux_b as u8);
    push_u32(&mut payload, aux.len() as u32);
    push_u32(&mut payload, aux_c.len() as u32);
    payload.extend_from_slice(&aux_c);

    payload.push(recon_b as u8);
    push_u32(&mut payload, recon.len() as u32);
    push_u32(&mut payload, recon_c.len() as u32);
    payload.extend_from_slice(&recon_c);

    if payload.len() >= data.len() {
        return None;
    }

    // Mandatory 100% bit-exact self-verification gate
    let verify = png_exact_inverse(&[], &payload).ok()?;
    if verify != data {
        return None;
    }

    Some((Vec::new(), payload))
}

/// Bit-exact PNG inverse transform: restores 100% SHA-256 identical PNG bytes.
pub fn png_exact_inverse(_meta: &[u8], payload: &[u8]) -> Result<Vec<u8>, String> {
    if payload.len() < 24 || &payload[0..4] != PNGX_MAGIC {
        return Err("Invalid PNGX magic".to_string());
    }
    let mut pos = 4usize;
    let w = read_u32(payload, &mut pos)? as usize;
    let h = read_u32(payload, &mut pos)? as usize;
    if pos + 4 > payload.len() {
        return Err("PNGX truncated header".to_string());
    }
    let color_type = payload[pos];
    let pix_mode = payload[pos + 1];
    let v4_submode = payload[pos + 2];
    let pix_backend = BackendId::from_u8(payload[pos + 3]).ok_or("PNGX invalid pix backend")?;
    pos += 4;

    let bpp: usize = match color_type {
        0 | 3 => 1,
        2 => 3,
        6 => 4,
        _ => return Err(format!("PNGX unsupported color_type {}", color_type)),
    };
    let n = w * h;

    let pix_raw_len = read_u32(payload, &mut pos)? as usize;
    let pix_comp_len = read_u32(payload, &mut pos)? as usize;
    if pos + pix_comp_len > payload.len() {
        return Err("PNGX truncated pix stream".to_string());
    }
    let pix_comp = &payload[pos..pos + pix_comp_len];
    pos += pix_comp_len;

    if pos >= payload.len() {
        return Err("PNGX truncated alpha header".to_string());
    }
    let alpha_backend = BackendId::from_u8(payload[pos]).ok_or("PNGX invalid alpha backend")?;
    pos += 1;
    let alpha_raw_len = read_u32(payload, &mut pos)? as usize;
    let alpha_comp_len = read_u32(payload, &mut pos)? as usize;
    if pos + alpha_comp_len > payload.len() {
        return Err("PNGX truncated alpha stream".to_string());
    }
    let alpha_comp = &payload[pos..pos + alpha_comp_len];
    pos += alpha_comp_len;

    if pos >= payload.len() {
        return Err("PNGX truncated aux header".to_string());
    }
    let aux_b = BackendId::from_u8(payload[pos]).ok_or("PNGX invalid aux backend")?;
    pos += 1;
    let aux_raw_len = read_u32(payload, &mut pos)? as usize;
    let aux_comp_len = read_u32(payload, &mut pos)? as usize;
    if pos + aux_comp_len > payload.len() {
        return Err("PNGX truncated aux stream".to_string());
    }
    let aux = decompress_backend(aux_b, &payload[pos..pos + aux_comp_len], aux_raw_len)?;
    pos += aux_comp_len;

    if pos >= payload.len() {
        return Err("PNGX truncated recon header".to_string());
    }
    let recon_b = BackendId::from_u8(payload[pos]).ok_or("PNGX invalid recon backend")?;
    pos += 1;
    let recon_raw_len = read_u32(payload, &mut pos)? as usize;
    let recon_comp_len = read_u32(payload, &mut pos)? as usize;
    if pos + recon_comp_len > payload.len() {
        return Err("PNGX truncated recon stream".to_string());
    }
    let recon = decompress_backend(recon_b, &payload[pos..pos + recon_comp_len], recon_raw_len)?;

    // Decode pixels
    let pixels = match pix_mode {
        0 => decompress_backend(pix_backend, pix_comp, pix_raw_len)?,
        1 => {
            let planar = decompress_backend(pix_backend, pix_comp, pix_raw_len)?;
            if planar.len() != n * bpp {
                return Err("PNGX planar length mismatch".to_string());
            }
            let mut inter = vec![0u8; n * bpp];
            for i in 0..n {
                inter[i * bpp] = planar[i];
                inter[i * bpp + 1] = planar[n + i];
                inter[i * bpp + 2] = planar[2 * n + i];
                if bpp == 4 {
                    inter[i * bpp + 3] = planar[3 * n + i];
                }
            }
            inter
        }
        2 => {
            let rgb = decode_rgb_v4_best(v4_submode, pix_comp, w, h)?;
            if rgb.len() != n * 3 {
                return Err("PNGX v4 rgb length mismatch".to_string());
            }
            if bpp == 3 {
                rgb
            } else {
                let alpha = decompress_backend(alpha_backend, alpha_comp, alpha_raw_len)?;
                if alpha.len() != n {
                    return Err("PNGX alpha length mismatch".to_string());
                }
                let mut rgba = Vec::with_capacity(n * 4);
                for i in 0..n {
                    rgba.push(rgb[i * 3]);
                    rgba.push(rgb[i * 3 + 1]);
                    rgba.push(rgb[i * 3 + 2]);
                    rgba.push(alpha[i]);
                }
                rgba
            }
        }
        _ => return Err(format!("PNGX unknown pix_mode {}", pix_mode)),
    };

    // Unpack aux
    let mut ap = 0usize;
    let pre_len = read_u32(&aux, &mut ap)? as usize;
    let pre_idat = &aux[ap..ap + pre_len];
    ap += pre_len;
    let post_len = read_u32(&aux, &mut ap)? as usize;
    let post_idat = &aux[ap..ap + post_len];
    ap += post_len;
    let n_idat = read_u32(&aux, &mut ap)? as usize;
    let mut idat_lens = Vec::with_capacity(n_idat);
    for _ in 0..n_idat {
        idat_lens.push(read_u32(&aux, &mut ap)? as usize);
    }
    let wrap_len = read_u32(&aux, &mut ap)? as usize;
    let wrap = &aux[ap..ap + wrap_len];
    ap += wrap_len;
    let slack_len = read_u32(&aux, &mut ap)? as usize;
    let slack = &aux[ap..ap + slack_len];
    ap += slack_len;
    let ft_len = read_u32(&aux, &mut ap)? as usize;
    let ftypes = &aux[ap..ap + ft_len];

    // Re-filter PNG scanlines & rebuild exact zlib stream
    let filtered = png_refilter_rows(ftypes, &pixels, &[], w * bpp, bpp)?;
    let mut zlib_out = zlib_join(wrap, &filtered, &recon)?;
    zlib_out.extend_from_slice(slack);

    // Re-slice into original IDAT chunks with exact IEEE CRC32
    let mut out = Vec::with_capacity(pre_idat.len() + zlib_out.len() + n_idat * 12 + post_idat.len());
    out.extend_from_slice(pre_idat);
    let mut zpos = 0usize;
    for clen in idat_lens {
        if zpos + clen > zlib_out.len() {
            return Err("PNGX IDAT slice overflow".to_string());
        }
        let body = &zlib_out[zpos..zpos + clen];
        zpos += clen;
        out.extend_from_slice(&(clen as u32).to_be_bytes());
        out.extend_from_slice(b"IDAT");
        out.extend_from_slice(body);
        let crc = crc32_ieee(&[b"IDAT", body]);
        out.extend_from_slice(&crc.to_be_bytes());
    }
    if zpos != zlib_out.len() {
        return Err("PNGX IDAT trailing zlib mismatch".to_string());
    }
    out.extend_from_slice(post_idat);
    Ok(out)
}
