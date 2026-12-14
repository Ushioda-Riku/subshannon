//! Loop 3: Pure-Rust Bit-Exact PDF Recompression (`pdf_exact`)
//!
//! Architecture:
//! 1. Global `/Encrypt` safety check (never touches encrypted PDFs).
//! 2. Lexical `stream` .. `endstream` scanner honoring PDF 1.7 §7.3.8.1:
//!    - Advances strictly past `stream\r\n` (2B) or `stream\n` (1B); skips bare `\r`.
//!    - Inspects preceding `<< ... >>` dictionary for single-stage `/FlateDecode`
//!      (supporting `/Filter/FlateDecode`, `/Filter /FlateDecode`, `/Filter [/FlateDecode]`)
//!      and optional `/DecodeParms` (`/Predictor 10..15`, `/Columns`, `/Colors`, `/BitsPerComponent`).
//! 3. Splits each eligible zlib stream via `preflate::zlib_split`, anchoring `data_end`
//!    to the exact bytes consumed (`hdr + deflate + 4B Adler32`) so any trailing `\r\n`
//!    or slack before `endstream` stays verbatim in the skeleton.
//! 4. Unfilters PNG-predicted streams (`/Predictor 10..15`, 8-bit) into `(filter_bytes, raw_pixels, tail)`
//!    with per-stream bit-exact round-trip gate.
//! 5. Packs `skeleton`, solid `plain_payloads`, and `recon` streams with SubShannon's
//!    Chunked Parallel BWT-CM (`compress_best`), verifying 100% SHA-256 bit-exactness
//!    before accepting.

use crate::entropy::{BackendId, compress_best, decompress_backend};
use crate::preflate::{zlib_join, zlib_split};

const PDFX_MAGIC: &[u8; 4] = b"PDFX";

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

/// Unfilters PNG-predicted scanlines (PDF /Predictor 10..15, 8-bit).
/// Returns `(filter_types, unfiltered_pixels, tail_bytes)` if valid and bit-exact.
pub fn png_unfilter_rows(filtered: &[u8], row_bytes: usize, bpp: usize) -> Option<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    if row_bytes == 0 || bpp == 0 || bpp > 8 {
        return None;
    }
    let stride = 1 + row_bytes;
    let n_rows = filtered.len() / stride;
    if n_rows == 0 {
        return None;
    }
    let tail_start = n_rows * stride;
    let tail = filtered[tail_start..].to_vec();

    let mut ftypes = Vec::with_capacity(n_rows);
    let mut pixels = vec![0u8; n_rows * row_bytes];

    for r in 0..n_rows {
        let src_off = r * stride;
        let ft = filtered[src_off];
        if ft > 4 {
            return None;
        }
        ftypes.push(ft);
        let dst_off = r * row_bytes;
        for x in 0..row_bytes {
            let raw = filtered[src_off + 1 + x];
            let a = if x >= bpp { pixels[dst_off + x - bpp] } else { 0 };
            let b = if r > 0 { pixels[dst_off - row_bytes + x] } else { 0 };
            let c = if r > 0 && x >= bpp {
                pixels[dst_off - row_bytes + x - bpp]
            } else {
                0
            };
            let val = match ft {
                0 => raw,
                1 => raw.wrapping_add(a),
                2 => raw.wrapping_add(b),
                3 => raw.wrapping_add((((a as u16) + (b as u16)) >> 1) as u8),
                4 => raw.wrapping_add(paeth_predictor(a, b, c)),
                _ => unreachable!(),
            };
            pixels[dst_off + x] = val;
        }
    }
    Some((ftypes, pixels, tail))
}

/// Inverse of `png_unfilter_rows`: deterministically restores exact PNG-filtered bytes.
pub fn png_refilter_rows(ftypes: &[u8], pixels: &[u8], tail: &[u8], row_bytes: usize, bpp: usize) -> Result<Vec<u8>, String> {
    let n_rows = ftypes.len();
    if pixels.len() != n_rows * row_bytes || row_bytes == 0 || bpp == 0 {
        return Err("PNG refilter dimension mismatch".to_string());
    }
    let stride = 1 + row_bytes;
    let mut out = Vec::with_capacity(n_rows * stride + tail.len());
    for r in 0..n_rows {
        let ft = ftypes[r];
        if ft > 4 {
            return Err(format!("Invalid PNG filter byte {}", ft));
        }
        out.push(ft);
        let row_off = r * row_bytes;
        for x in 0..row_bytes {
            let cur = pixels[row_off + x];
            let a = if x >= bpp { pixels[row_off + x - bpp] } else { 0 };
            let b = if r > 0 { pixels[row_off - row_bytes + x] } else { 0 };
            let c = if r > 0 && x >= bpp {
                pixels[row_off - row_bytes + x - bpp]
            } else {
                0
            };
            let filt = match ft {
                0 => cur,
                1 => cur.wrapping_sub(a),
                2 => cur.wrapping_sub(b),
                3 => cur.wrapping_sub((((a as u16) + (b as u16)) >> 1) as u8),
                4 => cur.wrapping_sub(paeth_predictor(a, b, c)),
                _ => unreachable!(),
            };
            out.push(filt);
        }
    }
    out.extend_from_slice(tail);
    Ok(out)
}

fn find_bytes(haystack: &[u8], needle: &[u8], start: usize) -> Option<usize> {
    if needle.is_empty() || start + needle.len() > haystack.len() {
        return None;
    }
    haystack[start..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| start + p)
}

fn parse_pdf_uint(dict: &[u8], key: &[u8]) -> Option<usize> {
    let pos = find_bytes(dict, key, 0)?;
    let mut i = pos + key.len();
    while i < dict.len() && matches!(dict[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    let start = i;
    while i < dict.len() && dict[i].is_ascii_digit() {
        i += 1;
    }
    if i == start {
        return None;
    }
    std::str::from_utf8(&dict[start..i]).ok()?.parse().ok()
}

/// Checks if the stream dictionary specifies single-stage `/FlateDecode` and optional PNG predictor.
/// Returns `Some((predictor_row_bytes, predictor_bpp))` where `(0, 0)` means plain FlateDecode.
fn parse_flate_dict(dict: &[u8]) -> Option<(usize, usize)> {
    let fpos = find_bytes(dict, b"/Filter", 0)?;
    let mut i = fpos + 7;
    while i < dict.len() && matches!(dict[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    if i >= dict.len() {
        return None;
    }
    if dict[i] == b'[' {
        i += 1;
        while i < dict.len() && matches!(dict[i], b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
        }
        if !dict[i..].starts_with(b"/FlateDecode") {
            return None;
        }
        i += 12;
        while i < dict.len() && matches!(dict[i], b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
        }
        if i >= dict.len() || dict[i] != b']' {
            return None; // Chained multi-filter array -> skip
        }
    } else if dict[i..].starts_with(b"/FlateDecode") {
        let after = i + 12;
        if after < dict.len() && dict[after].is_ascii_alphanumeric() {
            return None;
        }
    } else {
        return None;
    }

    // Optional PNG predictor (/Predictor 10..15)
    if let Some(pred) = parse_pdf_uint(dict, b"/Predictor") {
        if (10..=15).contains(&pred) {
            let cols = parse_pdf_uint(dict, b"/Columns").unwrap_or(1);
            let colors = parse_pdf_uint(dict, b"/Colors").unwrap_or(1);
            let bpc = parse_pdf_uint(dict, b"/BitsPerComponent").unwrap_or(8);
            if bpc == 8 && cols > 0 && (1..=4).contains(&colors) {
                return Some((cols * colors, colors));
            }
        }
    }
    Some((0, 0))
}

struct LiftedStream {
    data_start: usize,
    data_end: usize,
    wrap: Vec<u8>,
    plain: Vec<u8>,
    recon: Vec<u8>,
    // Optional PNG predictor fields (row_bytes > 0 means PNG unfiltered)
    row_bytes: usize,
    bpp: usize,
    ftypes: Vec<u8>,
    tail: Vec<u8>,
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn read_u32(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    if *pos + 4 > data.len() {
        return Err("PDFX unexpected EOF (u32)".to_string());
    }
    let v = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

/// Bit-exact PDF forward transform: lifts `/FlateDecode` streams via Pure-Rust Preflate,
/// unfilters PNG-predicted streams, and solid-compresses payloads with Chunked Parallel BWT-CM.
pub fn pdf_exact_forward(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    if data.len() < 64 || !data.starts_with(b"%PDF-") {
        return None;
    }
    // Trap 4: Never touch encrypted PDFs
    if find_bytes(data, b"/Encrypt", 0).is_some() {
        return None;
    }

    let mut lifted: Vec<LiftedStream> = Vec::new();
    let mut scan = 0usize;

    while let Some(spos) = find_bytes(data, b"stream", scan) {
        scan = spos + 6;
        // Must be preceded by delimiter/whitespace (not part of "endstream" or another word)
        if spos > 0 {
            let prev = data[spos - 1];
            if prev.is_ascii_alphanumeric() || prev == b'_' {
                continue;
            }
        }
        // Trap 1: Strictly `stream\r\n` or `stream\n` (never bare `\r`)
        let data_start = if spos + 8 <= data.len() && data[spos + 6] == b'\r' && data[spos + 7] == b'\n' {
            spos + 8
        } else if spos + 7 <= data.len() && data[spos + 6] == b'\n' {
            spos + 7
        } else {
            continue;
        };

        // Find matching endstream
        let end_pos = match find_bytes(data, b"endstream", data_start) {
            Some(p) => p,
            None => break,
        };
        scan = end_pos + 9;

        if end_pos <= data_start + 16 {
            continue;
        }

        // Look back up to 768 bytes for stream dictionary `<< ... >>`
        let look_start = spos.saturating_sub(768);
        let head = &data[look_start..spos];
        let dict_start = match head.windows(2).rposition(|w| w == b"<<") {
            Some(p) => look_start + p,
            None => continue,
        };
        let dict = &data[dict_start..spos];
        let (pred_row_bytes, pred_bpp) = match parse_flate_dict(dict) {
            Some(x) => x,
            None => continue,
        };

        // Skip FDICT=1 zlib streams (Trap 3)
        let candidate = &data[data_start..end_pos];
        if candidate.len() < 8 || (candidate[1] & 0x20) != 0 {
            continue;
        }

        // Trap 2: Anchor `data_end` to exact `consumed` returned by `zlib_split`
        let (wrap, mut plain, recon, consumed) = match zlib_split(candidate) {
            Some(res) => res,
            None => continue,
        };
        if plain.len() < 32 {
            continue;
        }
        // Per-stream bit-exact preflate verification
        let check_zlib = match zlib_join(&wrap, &plain, &recon) {
            Ok(z) => z,
            Err(_) => continue,
        };
        if check_zlib.as_slice() != &candidate[..consumed] {
            continue;
        }

        // Trap 5: Optional PNG Predictor 10..15 unfiltering with per-stream round-trip gate
        let mut row_bytes = 0usize;
        let mut bpp = 0usize;
        let mut ftypes = Vec::new();
        let mut tail = Vec::new();
        if pred_row_bytes > 0 && pred_bpp > 0 {
            if let Some((ft, pix, tl)) = png_unfilter_rows(&plain, pred_row_bytes, pred_bpp) {
                if let Ok(rebuilt) = png_refilter_rows(&ft, &pix, &tl, pred_row_bytes, pred_bpp) {
                    if rebuilt == plain {
                        plain = pix;
                        row_bytes = pred_row_bytes;
                        bpp = pred_bpp;
                        ftypes = ft;
                        tail = tl;
                    }
                }
            }
        }

        lifted.push(LiftedStream {
            data_start,
            data_end: data_start + consumed,
            wrap,
            plain,
            recon,
            row_bytes,
            bpp,
            ftypes,
            tail,
        });
    }

    if lifted.is_empty() {
        return None;
    }

    // Build skeleton (all non-lifted bytes), solid plain buffer, solid recon buffer, and table
    let mut skeleton = Vec::with_capacity(data.len() / 4);
    let mut solid_plain = Vec::new();
    let mut solid_recon = Vec::new();
    let mut solid_aux = Vec::new(); // wrap + ftypes + tail
    let mut table = Vec::with_capacity(lifted.len() * 32);

    let mut cur = 0usize;
    for st in &lifted {
        let skel_chunk = &data[cur..st.data_start];
        skeleton.extend_from_slice(skel_chunk);
        push_u32(&mut table, skel_chunk.len() as u32);
        push_u32(&mut table, st.wrap.len() as u32);
        push_u32(&mut table, st.plain.len() as u32);
        push_u32(&mut table, st.recon.len() as u32);
        push_u32(&mut table, st.row_bytes as u32);
        push_u32(&mut table, st.bpp as u32);
        push_u32(&mut table, st.ftypes.len() as u32);
        push_u32(&mut table, st.tail.len() as u32);

        solid_aux.extend_from_slice(&st.wrap);
        solid_aux.extend_from_slice(&st.ftypes);
        solid_aux.extend_from_slice(&st.tail);
        solid_plain.extend_from_slice(&st.plain);
        solid_recon.extend_from_slice(&st.recon);
        cur = st.data_end;
    }
    let tail_skel = &data[cur..];
    skeleton.extend_from_slice(tail_skel);

    let (skel_b, skel_c) = compress_best(&skeleton, true, false);
    let (plain_b, plain_c) = compress_best(&solid_plain, false, false);
    let (recon_b, recon_c) = compress_best(&solid_recon, false, false);
    let (aux_b, aux_c) = compress_best(&solid_aux, false, false);
    let (tbl_b, tbl_c) = compress_best(&table, false, false);

    let mut payload = Vec::with_capacity(
        64 + skel_c.len() + plain_c.len() + recon_c.len() + aux_c.len() + tbl_c.len(),
    );
    payload.extend_from_slice(PDFX_MAGIC);
    push_u32(&mut payload, lifted.len() as u32);
    push_u32(&mut payload, tail_skel.len() as u32);

    for (b, raw_len, comp) in [
        (skel_b, skeleton.len(), &skel_c),
        (plain_b, solid_plain.len(), &plain_c),
        (recon_b, solid_recon.len(), &recon_c),
        (aux_b, solid_aux.len(), &aux_c),
        (tbl_b, table.len(), &tbl_c),
    ] {
        payload.push(b as u8);
        push_u32(&mut payload, raw_len as u32);
        push_u32(&mut payload, comp.len() as u32);
        payload.extend_from_slice(comp);
    }

    if payload.len() >= data.len() {
        return None;
    }

    // Mandatory 100% bit-exact self-verification gate before accepting
    let verify = pdf_exact_inverse(&[], &payload).ok()?;
    if verify != data {
        return None;
    }

    Some((Vec::new(), payload))
}

/// Bit-exact PDF inverse transform: restores 100% SHA-256 identical PDF bytes.
pub fn pdf_exact_inverse(_meta: &[u8], payload: &[u8]) -> Result<Vec<u8>, String> {
    if payload.len() < 12 || &payload[0..4] != PDFX_MAGIC {
        return Err("Invalid PDFX magic".to_string());
    }
    let mut pos = 4usize;
    let n_streams = read_u32(payload, &mut pos)? as usize;
    let tail_skel_len = read_u32(payload, &mut pos)? as usize;

    let mut dec_blocks: Vec<Vec<u8>> = Vec::with_capacity(5);
    for _ in 0..5 {
        if pos >= payload.len() {
            return Err("PDFX truncated block header".to_string());
        }
        let b_id = BackendId::from_u8(payload[pos]).ok_or("PDFX invalid backend id")?;
        pos += 1;
        let raw_len = read_u32(payload, &mut pos)? as usize;
        let comp_len = read_u32(payload, &mut pos)? as usize;
        if pos + comp_len > payload.len() {
            return Err("PDFX truncated block data".to_string());
        }
        let dec = decompress_backend(b_id, &payload[pos..pos + comp_len], raw_len)?;
        pos += comp_len;
        dec_blocks.push(dec);
    }

    let skeleton = &dec_blocks[0];
    let solid_plain = &dec_blocks[1];
    let solid_recon = &dec_blocks[2];
    let solid_aux = &dec_blocks[3];
    let table = &dec_blocks[4];

    let mut out = Vec::with_capacity(skeleton.len() + solid_plain.len());
    let mut skel_pos = 0usize;
    let mut plain_pos = 0usize;
    let mut recon_pos = 0usize;
    let mut aux_pos = 0usize;
    let mut tbl_pos = 0usize;

    for _ in 0..n_streams {
        let skel_len = read_u32(table, &mut tbl_pos)? as usize;
        let wrap_len = read_u32(table, &mut tbl_pos)? as usize;
        let plain_len = read_u32(table, &mut tbl_pos)? as usize;
        let recon_len = read_u32(table, &mut tbl_pos)? as usize;
        let row_bytes = read_u32(table, &mut tbl_pos)? as usize;
        let bpp = read_u32(table, &mut tbl_pos)? as usize;
        let ft_len = read_u32(table, &mut tbl_pos)? as usize;
        let tail_len = read_u32(table, &mut tbl_pos)? as usize;

        if skel_pos + skel_len > skeleton.len()
            || plain_pos + plain_len > solid_plain.len()
            || recon_pos + recon_len > solid_recon.len()
            || aux_pos + wrap_len + ft_len + tail_len > solid_aux.len()
        {
            return Err("PDFX stream slice out of bounds".to_string());
        }

        out.extend_from_slice(&skeleton[skel_pos..skel_pos + skel_len]);
        skel_pos += skel_len;

        let wrap = &solid_aux[aux_pos..aux_pos + wrap_len];
        aux_pos += wrap_len;
        let ftypes = &solid_aux[aux_pos..aux_pos + ft_len];
        aux_pos += ft_len;
        let tail = &solid_aux[aux_pos..aux_pos + tail_len];
        aux_pos += tail_len;

        let plain_slice = &solid_plain[plain_pos..plain_pos + plain_len];
        plain_pos += plain_len;
        let recon_slice = &solid_recon[recon_pos..recon_pos + recon_len];
        recon_pos += recon_len;

        let zlib_bytes = if row_bytes > 0 && bpp > 0 {
            let refiltered = png_refilter_rows(ftypes, plain_slice, tail, row_bytes, bpp)?;
            zlib_join(wrap, &refiltered, recon_slice)?
        } else {
            zlib_join(wrap, plain_slice, recon_slice)?
        };
        out.extend_from_slice(&zlib_bytes);
    }

    if skel_pos + tail_skel_len != skeleton.len() {
        return Err("PDFX trailing skeleton length mismatch".to_string());
    }
    out.extend_from_slice(&skeleton[skel_pos..]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adler32(data: &[u8]) -> u32 {
        let mut s1 = 1u32;
        let mut s2 = 0u32;
        for &b in data {
            s1 = (s1 + b as u32) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        (s2 << 16) | s1
    }

    /// Minimal valid stored-block zlib stream for self-contained unit tests (zero external crates).
    fn make_stored_zlib(plain: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78, 0x01];
        let mut i = 0usize;
        while i < plain.len() || i == 0 {
            let chunk_len = (plain.len() - i).min(65535);
            let is_final = if i + chunk_len >= plain.len() { 1u8 } else { 0u8 };
            out.push(is_final);
            let len = chunk_len as u16;
            let nlen = !len;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&nlen.to_le_bytes());
            out.extend_from_slice(&plain[i..i + chunk_len]);
            i += chunk_len;
            if plain.is_empty() {
                break;
            }
        }
        out.extend_from_slice(&adler32(plain).to_be_bytes());
        out
    }

    #[test]
    fn test_pdf_exact_flate_and_png_predictor_roundtrip() {
        let page1 = b"BT /F1 12 Tf 72 720 Td (SubShannon PDF Exact Test Stream) Tj ET\n".repeat(40);
        let z1 = make_stored_zlib(&page1);

        // Build a 16x16 grayscale PNG-predicted stream (/Predictor 12 /Columns 16 /Colors 1)
        let mut raw_img = Vec::with_capacity(16 * 16);
        for y in 0..16u8 {
            for x in 0..16u8 {
                raw_img.push(x.wrapping_mul(8).wrapping_add(y.wrapping_mul(4)));
            }
        }
        let ftypes = vec![2u8; 16]; // Up filter
        let filt_img = png_refilter_rows(&ftypes, &raw_img, &[], 16, 1).unwrap();
        let z2 = make_stored_zlib(&filt_img);

        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.7\n1 0 obj\n<< /Length ");
        pdf.extend_from_slice(z1.len().to_string().as_bytes());
        pdf.extend_from_slice(b" /Filter /FlateDecode >>\nstream\r\n");
        pdf.extend_from_slice(&z1);
        pdf.extend_from_slice(b"\r\nendstream\nendobj\n2 0 obj\n<< /Length ");
        pdf.extend_from_slice(z2.len().to_string().as_bytes());
        pdf.extend_from_slice(b" /Filter [/FlateDecode] /DecodeParms << /Predictor 12 /Columns 16 /Colors 1 /BitsPerComponent 8 >> >>\nstream\n");
        pdf.extend_from_slice(&z2);
        pdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");

        let (meta, payload) = pdf_exact_forward(&pdf).expect("pdf_exact_forward should win");
        assert!(payload.len() < pdf.len(), "expected strict size reduction");
        let restored = pdf_exact_inverse(&meta, &payload).expect("pdf_exact_inverse");
        assert_eq!(restored, pdf, "100% bit-exact PDF reconstruction");
    }

    #[test]
    fn test_pdf_encrypted_skipped_safely() {
        let fake_enc = b"%PDF-1.7\n<< /Encrypt 5 0 R >>\nstream\nhello\nendstream\n%%EOF\n";
        assert!(pdf_exact_forward(fake_enc).is_none());
    }
}
