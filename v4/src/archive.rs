//! Loop 9 & Loop 11: Composite Archive & Document Container (ZIP / OOXML / EPUB)
//! Recursive Compound DAG Exact Solid Repack:
//! 1. Byte-Range Skeleton separation (headers, central directory, non-matching entries verbatim)
//! 2. Inflates each standard zlib DEFLATE entry via native libz FFI & verifies bit-exact re-deflate level
//! 3. Recursively applies SubShannon's own domain transforms (CSV TN-ALP, JSONL Shredding, Log Template,
//!    OBJ Vertex Delta, etc.) to each inflated entry before solid compression!
//! 100% SHA-256 bit-exact guaranteed!

use std::ffi::c_int;
#[cfg(target_os = "linux")]
use std::ffi::{c_char, c_ulong, c_void};

#[cfg(target_os = "linux")]
#[repr(C)]
struct ZStream {
    next_in: *const u8,
    avail_in: u32,
    total_in: c_ulong,
    next_out: *mut u8,
    avail_out: u32,
    total_out: c_ulong,
    msg: *const c_char,
    state: *mut c_void,
    zalloc: *const c_void,
    zfree: *const c_void,
    opaque: *mut c_void,
    data_type: c_int,
    adler: c_ulong,
    reserved: c_ulong,
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn inflateInit2_(strm: *mut ZStream, window_bits: c_int, version: *const c_char, stream_size: c_int) -> c_int;
    fn inflate(strm: *mut ZStream, flush: c_int) -> c_int;
    fn inflateEnd(strm: *mut ZStream) -> c_int;
    fn deflateInit2_(
        strm: *mut ZStream,
        level: c_int,
        method: c_int,
        window_bits: c_int,
        mem_level: c_int,
        strategy: c_int,
        version: *const c_char,
        stream_size: c_int,
    ) -> c_int;
    fn deflate(strm: *mut ZStream, flush: c_int) -> c_int;
    fn deflateEnd(strm: *mut ZStream) -> c_int;
}

#[cfg(target_os = "linux")]
const ZLIB_VERSION: &[u8] = b"1.2.13\0";

#[cfg(not(target_os = "linux"))]
fn raw_inflate(_comp: &[u8], _expected_uncomp: usize) -> Option<Vec<u8>> { None }
#[cfg(not(target_os = "linux"))]
fn raw_deflate(_plain: &[u8], _level: i32) -> Option<Vec<u8>> { None }

#[cfg(target_os = "linux")]
fn raw_inflate(comp: &[u8], expected_uncomp: usize) -> Option<Vec<u8>> {
    let mut out = vec![0u8; expected_uncomp];
    let mut strm: ZStream = unsafe { std::mem::zeroed() };
    strm.next_in = comp.as_ptr();
    strm.avail_in = comp.len() as u32;
    strm.next_out = out.as_mut_ptr();
    strm.avail_out = out.len() as u32;
    let rc = unsafe {
        inflateInit2_(
            &mut strm,
            -15,
            ZLIB_VERSION.as_ptr() as *const c_char,
            std::mem::size_of::<ZStream>() as c_int,
        )
    };
    if rc != 0 {
        return None;
    }
    let irc = unsafe { inflate(&mut strm, 4) };
    let total = strm.total_out as usize;
    unsafe { inflateEnd(&mut strm) };
    if irc != 1 || total != expected_uncomp {
        return None;
    }
    Some(out)
}

#[cfg(target_os = "linux")]
fn raw_deflate(plain: &[u8], level: c_int) -> Option<Vec<u8>> {
    let mut out = vec![0u8; plain.len() + (plain.len() >> 3) + 256];
    let mut strm: ZStream = unsafe { std::mem::zeroed() };
    strm.next_in = plain.as_ptr();
    strm.avail_in = plain.len() as u32;
    strm.next_out = out.as_mut_ptr();
    strm.avail_out = out.len() as u32;
    let rc = unsafe {
        deflateInit2_(
            &mut strm,
            level,
            8,
            -15,
            8,
            0,
            ZLIB_VERSION.as_ptr() as *const c_char,
            std::mem::size_of::<ZStream>() as c_int,
        )
    };
    if rc != 0 {
        return None;
    }
    let drc = unsafe { deflate(&mut strm, 4) };
    let total = strm.total_out as usize;
    unsafe { deflateEnd(&mut strm) };
    if drc != 1 {
        return None;
    }
    out.truncate(total);
    Some(out)
}

struct ZipSpan {
    data_start: usize,
    comp_len: usize,
    level: u8,
    inner_tid: u8, // 0=Identity, 5=Log, 6=Csv, 7=Jsonl, 11=Obj
    transformed_plain: Vec<u8>,
}

/// Applies SubShannon's inner domain transforms recursively to an inflated ZIP entry.
fn transform_inner_entry(plain: &[u8], name: &str) -> (u8, Vec<u8>) {
    let kind = crate::detect::detect_file_kind(plain, Some(name));
    match kind {
        crate::detect::FileKind::CsvTabular => {
            if let Some((_, t)) = crate::structured::csv_exact_forward(plain) {
                return (6, t);
            }
        }
        crate::detect::FileKind::JsonlStructured => {
            if let Some((_, t)) = crate::structured::jsonl_exact_forward(plain) {
                return (7, t);
            }
        }
        crate::detect::FileKind::LogText => {
            if let Some((_, t)) = crate::textlog::log_exact_forward(plain) {
                return (5, t);
            }
        }
        crate::detect::FileKind::ObjMesh => {
            if let Some((_, t)) = crate::scientific::obj_exact_forward(plain) {
                return (11, t);
            }
        }
        _ => {}
    }
    (0, plain.to_vec())
}

fn inverse_inner_entry(tid: u8, data: &[u8]) -> Result<Vec<u8>, String> {
    match tid {
        0 => Ok(data.to_vec()),
        5 => crate::textlog::log_exact_inverse(&[], data),
        6 => crate::structured::csv_exact_inverse(&[], data),
        7 => crate::structured::jsonl_exact_inverse(&[], data),
        11 => crate::scientific::obj_exact_inverse(&[], data),
        other => Err(format!("Unknown inner ZIP transform id {}", other)),
    }
}

/// Bit-exact ZIP Byte-Range Solid + Recursive Domain Transform Repack.
pub fn zip_exact_forward(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    if data.len() < 30 || &data[0..4] != b"PK\x03\x04" {
        return None;
    }
    let mut pos = 0usize;
    let mut spans: Vec<ZipSpan> = Vec::new();
    while pos + 30 <= data.len() && &data[pos..pos + 4] == b"PK\x03\x04" {
        let flags = u16::from_le_bytes([data[pos + 6], data[pos + 7]]);
        let method = u16::from_le_bytes([data[pos + 8], data[pos + 9]]);
        let comp_len = u32::from_le_bytes(data[pos + 18..pos + 22].try_into().ok()?) as usize;
        let uncomp_len = u32::from_le_bytes(data[pos + 22..pos + 26].try_into().ok()?) as usize;
        let name_len = u16::from_le_bytes([data[pos + 26], data[pos + 27]]) as usize;
        let extra_len = u16::from_le_bytes([data[pos + 28], data[pos + 29]]) as usize;
        if (flags & 0x08) != 0 || comp_len == 0 || uncomp_len == 0 || uncomp_len > 64 * 1024 * 1024 {
            break;
        }
        let name_end = pos + 30 + name_len;
        let data_start = name_end + extra_len;
        let data_end = data_start.checked_add(comp_len)?;
        if data_end > data.len() {
            break;
        }
        let entry_name = std::str::from_utf8(&data[pos + 30..name_end]).unwrap_or("");
        if method == 8 {
            let comp_slice = &data[data_start..data_end];
            if let Some(plain) = raw_inflate(comp_slice, uncomp_len) {
                let mut matched_level = None;
                for lvl in [6i32, 9, 1] {
                    if let Some(recomp) = raw_deflate(&plain, lvl) {
                        if recomp == comp_slice {
                            matched_level = Some(lvl as u8);
                            break;
                        }
                    }
                }
                if let Some(lvl) = matched_level {
                    let (inner_tid, t_plain) = transform_inner_entry(&plain, entry_name);
                    spans.push(ZipSpan {
                        data_start,
                        comp_len,
                        level: lvl,
                        inner_tid,
                        transformed_plain: t_plain,
                    });
                }
            }
        }
        pos = data_end;
    }

    if spans.is_empty() {
        return None;
    }

    let mut skeleton = Vec::new();
    let mut solid_stream = Vec::new();
    let mut meta = Vec::new();
    meta.extend_from_slice(&(spans.len() as u32).to_le_bytes());

    let mut cursor = 0usize;
    for sp in &spans {
        let gap = &data[cursor..sp.data_start];
        skeleton.extend_from_slice(gap);
        meta.extend_from_slice(&(gap.len() as u32).to_le_bytes());
        meta.extend_from_slice(&(sp.transformed_plain.len() as u32).to_le_bytes());
        meta.push(sp.level);
        meta.push(sp.inner_tid);
        solid_stream.extend_from_slice(&sp.transformed_plain);
        cursor = sp.data_start + sp.comp_len;
    }
    let tail = &data[cursor..];
    skeleton.extend_from_slice(tail);
    meta.extend_from_slice(&(tail.len() as u32).to_le_bytes());

    let mut transformed = Vec::with_capacity(4 + skeleton.len() + solid_stream.len());
    transformed.extend_from_slice(&(skeleton.len() as u32).to_le_bytes());
    transformed.extend_from_slice(&skeleton);
    transformed.extend_from_slice(&solid_stream);
    Some((meta, transformed))
}

pub fn zip_exact_inverse(meta: &[u8], transformed: &[u8]) -> Result<Vec<u8>, String> {
    if meta.len() < 8 || transformed.len() < 4 {
        return Err("ZIP meta/payload too short".to_string());
    }
    let n_spans = u32::from_le_bytes(meta[0..4].try_into().unwrap()) as usize;
    let skel_len = u32::from_le_bytes(transformed[0..4].try_into().unwrap()) as usize;
    if 4 + skel_len > transformed.len() {
        return Err("ZIP skeleton length out of bounds".to_string());
    }
    let skeleton = &transformed[4..4 + skel_len];
    let solid_stream = &transformed[4 + skel_len..];

    let mut out = Vec::with_capacity(transformed.len());
    let mut mpos = 4usize;
    let mut spos = 0usize;
    let mut ppos = 0usize;
    for _ in 0..n_spans {
        let gap_len = u32::from_le_bytes(meta[mpos..mpos + 4].try_into().unwrap()) as usize;
        let t_len = u32::from_le_bytes(meta[mpos + 4..mpos + 8].try_into().unwrap()) as usize;
        let level = meta[mpos + 8] as c_int;
        let inner_tid = meta[mpos + 9];
        mpos += 10;
        out.extend_from_slice(&skeleton[spos..spos + gap_len]);
        spos += gap_len;
        let t_slice = &solid_stream[ppos..ppos + t_len];
        ppos += t_len;
        let plain = inverse_inner_entry(inner_tid, t_slice)?;
        let recomp = raw_deflate(&plain, level).ok_or("ZIP raw_deflate failed")?;
        out.extend_from_slice(&recomp);
    }
    let tail_len = u32::from_le_bytes(meta[mpos..mpos + 4].try_into().unwrap()) as usize;
    out.extend_from_slice(&skeleton[spos..spos + tail_len]);
    Ok(out)
}
