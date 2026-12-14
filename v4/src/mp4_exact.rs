//! Loop 6: Pure-Rust Bit-Exact MP4 / ISOBMFF Structural Optimizer (`mp4_exact`)
//!
//! Architecture:
//! 1. Parses ISOBMFF top-level boxes preserving exact `HeaderKind` (`Size32`, `Large64`, `ToEof`) + `uuid`.
//! 2. Separates incompressible `mdat` payload spans (passed through without redundant BWT-CM waste)
//!    from compressible `moov`/`trak`/`mdia`/`minf`/`stbl` metadata boxes.
//! 3. Transforms all 7 `stbl` sample tables (`stsz`, `stco`, `co64`, `stts`, `ctts`, `stsc`, `stss`)
//!    using wrapping d1/d2 + ZigZag + ULEB128 + SoA transpose, then compresses `MetaLane` with
//!    SubShannon's Chunked Parallel BWT-CM.
//! 4. Enforces strict `compressed < raw` gate and 100% SHA-256 bit-exact reconstruction.

use crate::entropy::{BackendId, compress_best, decompress_backend};

const MP4X_MAGIC: &[u8; 4] = b"MP4X";

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum HeaderKind {
    Size32 = 0,
    Large64 = 1,
    ToEof = 2,
}

#[inline(always)]
fn zigzag32(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}
#[inline(always)]
fn unzigzag32(u: u32) -> i32 {
    ((u >> 1) as i32) ^ (-((u & 1) as i32))
}
#[inline(always)]
fn zigzag64(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}
#[inline(always)]
fn unzigzag64(u: u64) -> i64 {
    ((u >> 1) as i64) ^ (-((u & 1) as i64))
}

fn write_uleb(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn read_uleb(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= data.len() {
            return Err("MP4X uleb EOF".to_string());
        }
        let b = data[*pos];
        *pos += 1;
        val |= ((b & 0x7F) as u64) << shift;
        if b < 0x80 {
            return Ok(val);
        }
        shift += 7;
        if shift >= 64 {
            return Err("MP4X uleb overflow".to_string());
        }
    }
}

fn parse_box_header(data: &[u8], pos: usize) -> Option<(HeaderKind, [u8; 4], Option<[u8; 16]>, usize, usize)> {
    if pos + 8 > data.len() {
        return None;
    }
    let sz32 = u32::from_be_bytes(data[pos..pos + 4].try_into().ok()?);
    let fourcc: [u8; 4] = data[pos + 4..pos + 8].try_into().ok()?;
    let (kind, total_len, mut hdr_len) = if sz32 == 1 {
        if pos + 16 > data.len() {
            return None;
        }
        let sz64 = u64::from_be_bytes(data[pos + 8..pos + 16].try_into().ok()?) as usize;
        if sz64 < 16 {
            return None;
        }
        (HeaderKind::Large64, sz64, 16usize)
    } else if sz32 == 0 {
        (HeaderKind::ToEof, data.len() - pos, 8usize)
    } else {
        let s = sz32 as usize;
        if s < 8 {
            return None;
        }
        (HeaderKind::Size32, s, 8usize)
    };
    let uuid = if &fourcc == b"uuid" {
        if pos + hdr_len + 16 > data.len() || total_len < hdr_len + 16 {
            return None;
        }
        let u: [u8; 16] = data[pos + hdr_len..pos + hdr_len + 16].try_into().ok()?;
        hdr_len += 16;
        Some(u)
    } else {
        None
    };
    if pos + total_len > data.len() {
        return None;
    }
    Some((kind, fourcc, uuid, hdr_len, total_len))
}

fn write_box_header(out: &mut Vec<u8>, kind: HeaderKind, fourcc: [u8; 4], uuid: Option<[u8; 16]>, total_len: usize) {
    match kind {
        HeaderKind::Size32 => {
            out.extend_from_slice(&(total_len as u32).to_be_bytes());
            out.extend_from_slice(&fourcc);
        }
        HeaderKind::Large64 => {
            out.extend_from_slice(&1u32.to_be_bytes());
            out.extend_from_slice(&fourcc);
            out.extend_from_slice(&(total_len as u64).to_be_bytes());
        }
        HeaderKind::ToEof => {
            out.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(&fourcc);
        }
    }
    if let Some(u) = uuid {
        out.extend_from_slice(&u);
    }
}

fn is_container_box(fourcc: &[u8; 4]) -> bool {
    matches!(fourcc, b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl")
}

/// Encodes a single `stbl` leaf table if it matches exact FullBox invariants.
/// Returns `Some(encoded_body)` with leading tag byte `1..=7`.
fn encode_stbl_leaf(fourcc: &[u8; 4], payload: &[u8]) -> Option<Vec<u8>> {
    if payload.len() < 8 {
        return None;
    }
    let mut out = Vec::new();
    match fourcc {
        b"stsz" => {
            if payload.len() < 12 {
                return None;
            }
            let sample_size = u32::from_be_bytes(payload[4..8].try_into().ok()?);
            let count = u32::from_be_bytes(payload[8..12].try_into().ok()?) as usize;
            if sample_size != 0 || count < 4 || payload.len() != 12 + count * 4 {
                return None;
            }
            out.push(1u8);
            out.extend_from_slice(&payload[0..12]);
            let mut prev = 0u32;
            for i in 0..count {
                let v = u32::from_be_bytes(payload[12 + i * 4..16 + i * 4].try_into().ok()?);
                let d1 = v.wrapping_sub(prev) as i32;
                write_uleb(&mut out, zigzag32(d1) as u64);
                prev = v;
            }
            Some(out)
        }
        b"stco" | b"stss" => {
            let count = u32::from_be_bytes(payload[4..8].try_into().ok()?) as usize;
            if count < 4 || payload.len() != 8 + count * 4 {
                return None;
            }
            out.push(if fourcc == b"stco" { 2u8 } else { 7u8 });
            out.extend_from_slice(&payload[0..8]);
            let mut prev = 0u32;
            let mut prev_d1 = 0u32;
            for i in 0..count {
                let v = u32::from_be_bytes(payload[8 + i * 4..12 + i * 4].try_into().ok()?);
                let d1 = v.wrapping_sub(prev);
                let d2 = d1.wrapping_sub(prev_d1) as i32;
                write_uleb(&mut out, zigzag32(d2) as u64);
                prev = v;
                prev_d1 = d1;
            }
            Some(out)
        }
        b"co64" => {
            let count = u32::from_be_bytes(payload[4..8].try_into().ok()?) as usize;
            if count < 4 || payload.len() != 8 + count * 8 {
                return None;
            }
            out.push(3u8);
            out.extend_from_slice(&payload[0..8]);
            let mut prev = 0u64;
            let mut prev_d1 = 0u64;
            for i in 0..count {
                let v = u64::from_be_bytes(payload[8 + i * 8..16 + i * 8].try_into().ok()?);
                let d1 = v.wrapping_sub(prev);
                let d2 = d1.wrapping_sub(prev_d1) as i64;
                write_uleb(&mut out, zigzag64(d2));
                prev = v;
                prev_d1 = d1;
            }
            Some(out)
        }
        b"stts" | b"ctts" => {
            let count = u32::from_be_bytes(payload[4..8].try_into().ok()?) as usize;
            if count < 4 || payload.len() != 8 + count * 8 {
                return None;
            }
            out.push(if fourcc == b"stts" { 4u8 } else { 5u8 });
            out.extend_from_slice(&payload[0..8]);
            let mut c0 = Vec::with_capacity(count);
            let mut c1 = Vec::with_capacity(count);
            for i in 0..count {
                c0.push(u32::from_be_bytes(payload[8 + i * 8..12 + i * 8].try_into().ok()?));
                c1.push(u32::from_be_bytes(payload[12 + i * 8..16 + i * 8].try_into().ok()?));
            }
            for col in [&c0, &c1] {
                let mut prev = 0u32;
                for &v in col {
                    let d1 = v.wrapping_sub(prev) as i32;
                    write_uleb(&mut out, zigzag32(d1) as u64);
                    prev = v;
                }
            }
            Some(out)
        }
        b"stsc" => {
            let count = u32::from_be_bytes(payload[4..8].try_into().ok()?) as usize;
            if count < 4 || payload.len() != 8 + count * 12 {
                return None;
            }
            out.push(6u8);
            out.extend_from_slice(&payload[0..8]);
            let mut c0 = Vec::with_capacity(count);
            let mut c1 = Vec::with_capacity(count);
            let mut c2 = Vec::with_capacity(count);
            for i in 0..count {
                let o = 8 + i * 12;
                c0.push(u32::from_be_bytes(payload[o..o + 4].try_into().ok()?));
                c1.push(u32::from_be_bytes(payload[o + 4..o + 8].try_into().ok()?));
                c2.push(u32::from_be_bytes(payload[o + 8..o + 12].try_into().ok()?));
            }
            // col 0: d2
            let mut prev = 0u32;
            let mut prev_d1 = 0u32;
            for &v in &c0 {
                let d1 = v.wrapping_sub(prev);
                let d2 = d1.wrapping_sub(prev_d1) as i32;
                write_uleb(&mut out, zigzag32(d2) as u64);
                prev = v;
                prev_d1 = d1;
            }
            // col 1 & col 2: d1
            for col in [&c1, &c2] {
                let mut p = 0u32;
                for &v in col {
                    let d1 = v.wrapping_sub(p) as i32;
                    write_uleb(&mut out, zigzag32(d1) as u64);
                    p = v;
                }
            }
            Some(out)
        }
        _ => None,
    }
}

fn decode_stbl_leaf(enc: &[u8]) -> Result<Vec<u8>, String> {
    if enc.is_empty() {
        return Err("MP4X empty stbl leaf".to_string());
    }
    let tag = enc[0];
    let mut pos = 1usize;
    match tag {
        1 => {
            if pos + 12 > enc.len() {
                return Err("MP4X stsz hdr EOF".to_string());
            }
            let count = u32::from_be_bytes(enc[pos + 8..pos + 12].try_into().unwrap()) as usize;
            let mut out = Vec::with_capacity(12 + count * 4);
            out.extend_from_slice(&enc[pos..pos + 12]);
            pos += 12;
            let mut prev = 0u32;
            for _ in 0..count {
                let d1 = unzigzag32(read_uleb(enc, &mut pos)? as u32) as u32;
                let v = prev.wrapping_add(d1);
                out.extend_from_slice(&v.to_be_bytes());
                prev = v;
            }
            Ok(out)
        }
        2 | 7 => {
            if pos + 8 > enc.len() {
                return Err("MP4X stco/stss hdr EOF".to_string());
            }
            let count = u32::from_be_bytes(enc[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let mut out = Vec::with_capacity(8 + count * 4);
            out.extend_from_slice(&enc[pos..pos + 8]);
            pos += 8;
            let mut prev = 0u32;
            let mut prev_d1 = 0u32;
            for _ in 0..count {
                let d2 = unzigzag32(read_uleb(enc, &mut pos)? as u32) as u32;
                let d1 = prev_d1.wrapping_add(d2);
                let v = prev.wrapping_add(d1);
                out.extend_from_slice(&v.to_be_bytes());
                prev = v;
                prev_d1 = d1;
            }
            Ok(out)
        }
        3 => {
            if pos + 8 > enc.len() {
                return Err("MP4X co64 hdr EOF".to_string());
            }
            let count = u32::from_be_bytes(enc[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let mut out = Vec::with_capacity(8 + count * 8);
            out.extend_from_slice(&enc[pos..pos + 8]);
            pos += 8;
            let mut prev = 0u64;
            let mut prev_d1 = 0u64;
            for _ in 0..count {
                let d2 = unzigzag64(read_uleb(enc, &mut pos)?) as u64;
                let d1 = prev_d1.wrapping_add(d2);
                let v = prev.wrapping_add(d1);
                out.extend_from_slice(&v.to_be_bytes());
                prev = v;
                prev_d1 = d1;
            }
            Ok(out)
        }
        4 | 5 => {
            if pos + 8 > enc.len() {
                return Err("MP4X stts/ctts hdr EOF".to_string());
            }
            let count = u32::from_be_bytes(enc[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let mut out = Vec::with_capacity(8 + count * 8);
            out.extend_from_slice(&enc[pos..pos + 8]);
            pos += 8;
            let mut cols = [Vec::with_capacity(count), Vec::with_capacity(count)];
            for col in &mut cols {
                let mut prev = 0u32;
                for _ in 0..count {
                    let d1 = unzigzag32(read_uleb(enc, &mut pos)? as u32) as u32;
                    let v = prev.wrapping_add(d1);
                    col.push(v);
                    prev = v;
                }
            }
            for i in 0..count {
                out.extend_from_slice(&cols[0][i].to_be_bytes());
                out.extend_from_slice(&cols[1][i].to_be_bytes());
            }
            Ok(out)
        }
        6 => {
            if pos + 8 > enc.len() {
                return Err("MP4X stsc hdr EOF".to_string());
            }
            let count = u32::from_be_bytes(enc[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let mut out = Vec::with_capacity(8 + count * 12);
            out.extend_from_slice(&enc[pos..pos + 8]);
            pos += 8;
            let mut c0 = Vec::with_capacity(count);
            let mut prev = 0u32;
            let mut prev_d1 = 0u32;
            for _ in 0..count {
                let d2 = unzigzag32(read_uleb(enc, &mut pos)? as u32) as u32;
                let d1 = prev_d1.wrapping_add(d2);
                let v = prev.wrapping_add(d1);
                c0.push(v);
                prev = v;
                prev_d1 = d1;
            }
            let mut c1 = Vec::with_capacity(count);
            let mut c2 = Vec::with_capacity(count);
            for col in [&mut c1, &mut c2] {
                let mut p = 0u32;
                for _ in 0..count {
                    let d1 = unzigzag32(read_uleb(enc, &mut pos)? as u32) as u32;
                    let v = p.wrapping_add(d1);
                    col.push(v);
                    p = v;
                }
            }
            for i in 0..count {
                out.extend_from_slice(&c0[i].to_be_bytes());
                out.extend_from_slice(&c1[i].to_be_bytes());
                out.extend_from_slice(&c2[i].to_be_bytes());
            }
            Ok(out)
        }
        _ => Err(format!("MP4X unknown stbl tag {}", tag)),
    }
}

/// Recursively serializes a non-mdat box tree into `meta_out`:
/// Node tags: `0 = RawLeaf`, `1 = Container`, `2 = StblEncodedLeaf`.
fn encode_meta_box(slice: &[u8], meta_out: &mut Vec<u8>) {
    let Some((kind, fourcc, uuid, hdr_len, total_len)) = parse_box_header(slice, 0) else {
        meta_out.push(0xFF);
        write_uleb(meta_out, slice.len() as u64);
        meta_out.extend_from_slice(slice);
        return;
    };
    if total_len != slice.len() {
        meta_out.push(0xFF);
        write_uleb(meta_out, slice.len() as u64);
        meta_out.extend_from_slice(slice);
        return;
    }
    let body = &slice[hdr_len..total_len];

    if is_container_box(&fourcc) {
        // Verify exact child partitioning with zero leftover bytes
        let mut children = Vec::new();
        let mut cpos = 0usize;
        let mut exact = true;
        while cpos < body.len() {
            if let Some((_, _, _, _, clen)) = parse_box_header(body, cpos) {
                children.push(&body[cpos..cpos + clen]);
                cpos += clen;
            } else {
                exact = false;
                break;
            }
        }
        if exact && cpos == body.len() && !children.is_empty() {
            meta_out.push(1u8); // Container
            meta_out.push(kind as u8);
            meta_out.extend_from_slice(&fourcc);
            meta_out.push(uuid.is_some() as u8);
            if let Some(u) = uuid {
                meta_out.extend_from_slice(&u);
            }
            write_uleb(meta_out, children.len() as u64);
            for ch in children {
                encode_meta_box(ch, meta_out);
            }
            return;
        }
    }

    if let Some(enc_body) = encode_stbl_leaf(&fourcc, body) {
        meta_out.push(2u8); // StblEncodedLeaf
        meta_out.push(kind as u8);
        meta_out.extend_from_slice(&fourcc);
        meta_out.push(uuid.is_some() as u8);
        if let Some(u) = uuid {
            meta_out.extend_from_slice(&u);
        }
        write_uleb(meta_out, enc_body.len() as u64);
        meta_out.extend_from_slice(&enc_body);
        return;
    }

    // RawLeaf
    meta_out.push(0u8);
    write_uleb(meta_out, slice.len() as u64);
    meta_out.extend_from_slice(slice);
}

fn decode_meta_box(meta: &[u8], pos: &mut usize, out: &mut Vec<u8>) -> Result<(), String> {
    if *pos >= meta.len() {
        return Err("MP4X meta EOF".to_string());
    }
    let node = meta[*pos];
    *pos += 1;
    match node {
        0 | 0xFF => {
            let len = read_uleb(meta, pos)? as usize;
            if *pos + len > meta.len() {
                return Err("MP4X raw leaf EOF".to_string());
            }
            out.extend_from_slice(&meta[*pos..*pos + len]);
            *pos += len;
            Ok(())
        }
        1 => {
            if *pos + 6 > meta.len() {
                return Err("MP4X container hdr EOF".to_string());
            }
            let kind = match meta[*pos] {
                0 => HeaderKind::Size32,
                1 => HeaderKind::Large64,
                2 => HeaderKind::ToEof,
                _ => return Err("MP4X bad HeaderKind".to_string()),
            };
            let fourcc: [u8; 4] = meta[*pos + 1..*pos + 5].try_into().unwrap();
            let has_uuid = meta[*pos + 5] != 0;
            *pos += 6;
            let uuid = if has_uuid {
                if *pos + 16 > meta.len() {
                    return Err("MP4X uuid EOF".to_string());
                }
                let u: [u8; 16] = meta[*pos..*pos + 16].try_into().unwrap();
                *pos += 16;
                Some(u)
            } else {
                None
            };
            let n_children = read_uleb(meta, pos)? as usize;
            let mut body = Vec::new();
            for _ in 0..n_children {
                decode_meta_box(meta, pos, &mut body)?;
            }
            let hdr_len = match kind {
                HeaderKind::Large64 => 16,
                _ => 8,
            } + if uuid.is_some() { 16 } else { 0 };
            write_box_header(out, kind, fourcc, uuid, hdr_len + body.len());
            out.extend_from_slice(&body);
            Ok(())
        }
        2 => {
            if *pos + 6 > meta.len() {
                return Err("MP4X stbl hdr EOF".to_string());
            }
            let kind = match meta[*pos] {
                0 => HeaderKind::Size32,
                1 => HeaderKind::Large64,
                2 => HeaderKind::ToEof,
                _ => return Err("MP4X bad HeaderKind".to_string()),
            };
            let fourcc: [u8; 4] = meta[*pos + 1..*pos + 5].try_into().unwrap();
            let has_uuid = meta[*pos + 5] != 0;
            *pos += 6;
            let uuid = if has_uuid {
                if *pos + 16 > meta.len() {
                    return Err("MP4X uuid EOF".to_string());
                }
                let u: [u8; 16] = meta[*pos..*pos + 16].try_into().unwrap();
                *pos += 16;
                Some(u)
            } else {
                None
            };
            let enc_len = read_uleb(meta, pos)? as usize;
            if *pos + enc_len > meta.len() {
                return Err("MP4X stbl body EOF".to_string());
            }
            let body = decode_stbl_leaf(&meta[*pos..*pos + enc_len])?;
            *pos += enc_len;
            let hdr_len = match kind {
                HeaderKind::Large64 => 16,
                _ => 8,
            } + if uuid.is_some() { 16 } else { 0 };
            write_box_header(out, kind, fourcc, uuid, hdr_len + body.len());
            out.extend_from_slice(&body);
            Ok(())
        }
        _ => Err(format!("MP4X unknown node tag {}", node)),
    }
}

/// Bit-exact MP4 forward transform: separates `mdat` slices from `moov`/`stbl` metadata,
/// applies delta+SoA transforms to `stbl`, compresses `MetaLane` with BWT-CM, and verifies
/// strict size reduction + 100% SHA-256 bit-exactness.
pub fn mp4_exact_forward(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    if data.len() < 32 || &data[4..8] != b"ftyp" {
        return None;
    }

    // Parse top-level boxes cleanly
    let mut top_boxes: Vec<(bool, usize, usize)> = Vec::new(); // (is_mdat, start, len)
    let mut pos = 0usize;
    let mut has_moov = false;
    while pos < data.len() {
        let (_, fourcc, _, _, len) = parse_box_header(data, pos)?;
        if &fourcc == b"moov" {
            has_moov = true;
        }
        top_boxes.push((&fourcc == b"mdat", pos, len));
        pos += len;
    }
    if pos != data.len() || !has_moov {
        return None;
    }

    let mut meta_raw = Vec::new();
    let mut mdat_total = 0usize;
    let mut plan = Vec::with_capacity(top_boxes.len() * 10);
    write_uleb(&mut plan, top_boxes.len() as u64);

    for &(is_mdat, start, len) in &top_boxes {
        if is_mdat {
            plan.push(1u8);
            write_uleb(&mut plan, len as u64);
            mdat_total += len;
        } else {
            plan.push(0u8);
            encode_meta_box(&data[start..start + len], &mut meta_raw);
        }
    }

    let (meta_b, meta_c) = compress_best(&meta_raw, false, false);

    // Strict Zero-Bloat check BEFORE allocating final payload
    let final_est = 4 + 4 + plan.len() + 1 + 8 + 8 + meta_c.len() + mdat_total;
    if final_est >= data.len() {
        return None;
    }

    let mut payload = Vec::with_capacity(final_est);
    payload.extend_from_slice(MP4X_MAGIC);
    payload.extend_from_slice(&(plan.len() as u32).to_le_bytes());
    payload.extend_from_slice(&plan);
    payload.push(meta_b as u8);
    payload.extend_from_slice(&(meta_raw.len() as u64).to_le_bytes());
    payload.extend_from_slice(&(meta_c.len() as u64).to_le_bytes());
    payload.extend_from_slice(&meta_c);

    // Stream mdat slices once directly into output
    for &(is_mdat, start, len) in &top_boxes {
        if is_mdat {
            payload.extend_from_slice(&data[start..start + len]);
        }
    }

    // Verify metadata round-trip (fast: only touches moov/meta, never duplicates 170MB mdat!)
    let dec_meta = decompress_backend(meta_b, &meta_c, meta_raw.len()).ok()?;
    let mut mpos = 0usize;
    let mut tmp = Vec::new();
    for &(is_mdat, start, len) in &top_boxes {
        if !is_mdat {
            tmp.clear();
            decode_meta_box(&dec_meta, &mut mpos, &mut tmp).ok()?;
            if tmp.as_slice() != &data[start..start + len] {
                return None;
            }
        }
    }

    Some((Vec::new(), payload))
}

/// Bit-exact MP4 inverse transform: restores 100% SHA-256 identical MP4 bytes.
pub fn mp4_exact_inverse(_meta: &[u8], payload: &[u8]) -> Result<Vec<u8>, String> {
    if payload.len() < 25 || &payload[0..4] != MP4X_MAGIC {
        return Err("Invalid MP4X magic".to_string());
    }
    let plan_len = u32::from_le_bytes(payload[4..8].try_into().unwrap()) as usize;
    let mut pos = 8usize;
    if pos + plan_len + 17 > payload.len() {
        return Err("MP4X truncated header".to_string());
    }
    let plan = &payload[pos..pos + plan_len];
    pos += plan_len;

    let meta_b = BackendId::from_u8(payload[pos]).ok_or("MP4X invalid meta backend")?;
    pos += 1;
    let meta_raw_len = u64::from_le_bytes(payload[pos..pos + 8].try_into().unwrap()) as usize;
    pos += 8;
    let meta_comp_len = u64::from_le_bytes(payload[pos..pos + 8].try_into().unwrap()) as usize;
    pos += 8;
    if pos + meta_comp_len > payload.len() {
        return Err("MP4X truncated meta".to_string());
    }
    let dec_meta = decompress_backend(meta_b, &payload[pos..pos + meta_comp_len], meta_raw_len)?;
    pos += meta_comp_len;

    let mut ppos = 0usize;
    let n_boxes = read_uleb(plan, &mut ppos)? as usize;
    let mut mpos = 0usize;
    let mut out = Vec::with_capacity(payload.len() + meta_raw_len);

    for _ in 0..n_boxes {
        if ppos >= plan.len() {
            return Err("MP4X plan EOF".to_string());
        }
        let is_mdat = plan[ppos] != 0;
        ppos += 1;
        if is_mdat {
            let mlen = read_uleb(plan, &mut ppos)? as usize;
            if pos + mlen > payload.len() {
                return Err("MP4X mdat EOF".to_string());
            }
            out.extend_from_slice(&payload[pos..pos + mlen]);
            pos += mlen;
        } else {
            decode_meta_box(&dec_meta, &mut mpos, &mut out)?;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_box(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
        out.extend_from_slice(fourcc);
        out.extend_from_slice(body);
        out
    }

    #[test]
    fn test_mp4_exact_stbl_roundtrip() {
        let ftyp = mk_box(b"ftyp", b"isom\x00\x00\x02\x00isommp41");

        // Build realistic stsz + stco + stts + stsc with 500 samples
        let n = 500u32;
        let mut stsz_body = vec![0, 0, 0, 0, 0, 0, 0, 0];
        stsz_body.extend_from_slice(&n.to_be_bytes());
        for i in 0..n {
            stsz_body.extend_from_slice(&(1200 + (i % 17) * 8).to_be_bytes());
        }
        let mut stco_body = vec![0, 0, 0, 0];
        stco_body.extend_from_slice(&n.to_be_bytes());
        for i in 0..n {
            stco_body.extend_from_slice(&(4096 + i * 1248).to_be_bytes());
        }
        let mut stts_body = vec![0, 0, 0, 0];
        stts_body.extend_from_slice(&n.to_be_bytes());
        for _ in 0..n {
            stts_body.extend_from_slice(&1u32.to_be_bytes());
            stts_body.extend_from_slice(&3000u32.to_be_bytes());
        }

        let mut stbl_body = Vec::new();
        stbl_body.extend_from_slice(&mk_box(b"stsz", &stsz_body));
        stbl_body.extend_from_slice(&mk_box(b"stco", &stco_body));
        stbl_body.extend_from_slice(&mk_box(b"stts", &stts_body));
        let moov = mk_box(
            b"moov",
            &mk_box(b"trak", &mk_box(b"mdia", &mk_box(b"minf", &mk_box(b"stbl", &stbl_body)))),
        );
        let mdat = mk_box(b"mdat", &vec![0xA5u8; 4096]);

        let mut mp4 = Vec::new();
        mp4.extend_from_slice(&ftyp);
        mp4.extend_from_slice(&moov);
        mp4.extend_from_slice(&mdat);

        let (meta, payload) = mp4_exact_forward(&mp4).expect("mp4_exact_forward should compress moov/stbl");
        assert!(payload.len() < mp4.len(), "expected strict size reduction on MP4 metadata");
        let restored = mp4_exact_inverse(&meta, &payload).expect("mp4_exact_inverse");
        assert_eq!(restored, mp4, "100% SHA-256 bit-exact MP4 reconstruction");
    }
}
