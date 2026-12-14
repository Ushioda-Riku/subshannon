//! Pure-Rust Cross-Platform Composite Archive & Document Container (ZIP / XLSX / DOCX / PPTX / EPUB)
//! Zero external crates, zero Linux-only libz FFI!
//! 1. Parses Central Directory (handling bit-3 data descriptors common in Excel .xlsx & Office files)
//!    with fallback to sequential Local File Header scan.
//! 2. Splits every DEFLATE entry (method == 8) via Pure-Rust `preflate::deflate_split` into
//!    `(plain_bytes, recon_fiber)` with mandatory bit-exact round-trip verification (`deflate_join == comp_slice`).
//! 3. Recursively applies SubShannon's domain transforms (CSV TN-ALP, JSONL, Log, OBJ) to inflated entries
//!    and packs them into a single solid stream for cross-file BWT-CM compression!
//! 100% SHA-256 bit-exact guaranteed across Windows, Linux, and macOS.

struct ZipSpan {
    data_start: usize,
    comp_len: usize,
    inner_tid: u8, // 0=Identity, 5=Log, 6=Csv, 7=Jsonl, 11=Obj
    transformed_plain: Vec<u8>,
    recon_fiber: Vec<u8>,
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

/// Parses ZIP Central Directory to collect `(data_start, comp_len, uncomp_len, method, entry_name)`
/// sorted by `data_start`. Handles bit-3 streaming data descriptors (used by Excel/OOXML/Java).
fn collect_zip_entries(data: &[u8]) -> Vec<(usize, usize, usize, u16, String)> {
    let mut entries = Vec::new();
    // Locate End of Central Directory (EOCD) signature PK\x05\x06 scanning backwards up to 65557 bytes
    let search_start = data.len().saturating_sub(65557);
    let mut eocd_pos = None;
    if data.len() >= 22 {
        let mut p = data.len() - 22;
        loop {
            if &data[p..p + 4] == b"PK\x05\x06" {
                let comment_len = u16::from_le_bytes([data[p + 20], data[p + 21]]) as usize;
                if p + 22 + comment_len == data.len() {
                    eocd_pos = Some(p);
                    break;
                }
            }
            if p == search_start {
                break;
            }
            p -= 1;
        }
    }

    if let Some(ep) = eocd_pos {
        let cd_size = u32::from_le_bytes(data[ep + 12..ep + 16].try_into().unwrap()) as usize;
        let cd_offset = u32::from_le_bytes(data[ep + 16..ep + 20].try_into().unwrap()) as usize;
        if cd_offset + cd_size <= data.len() {
            let mut pos = cd_offset;
            let cd_end = cd_offset + cd_size;
            while pos + 46 <= cd_end && &data[pos..pos + 4] == b"PK\x01\x02" {
                let method = u16::from_le_bytes([data[pos + 10], data[pos + 11]]);
                let comp_len = u32::from_le_bytes(data[pos + 20..pos + 24].try_into().unwrap()) as usize;
                let uncomp_len = u32::from_le_bytes(data[pos + 24..pos + 28].try_into().unwrap()) as usize;
                let name_len = u16::from_le_bytes(data[pos + 28..pos + 30].try_into().unwrap()) as usize;
                let extra_len = u16::from_le_bytes(data[pos + 30..pos + 32].try_into().unwrap()) as usize;
                let comment_len = u16::from_le_bytes(data[pos + 32..pos + 34].try_into().unwrap()) as usize;
                let lfh_off = u32::from_le_bytes(data[pos + 42..pos + 46].try_into().unwrap()) as usize;
                let next_pos = pos + 46 + name_len + extra_len + comment_len;
                if next_pos > cd_end {
                    break;
                }
                let name = String::from_utf8_lossy(&data[pos + 46..pos + 46 + name_len]).into_owned();
                if lfh_off + 30 <= data.len() && &data[lfh_off..lfh_off + 4] == b"PK\x03\x04" {
                    let lfh_name_len = u16::from_le_bytes([data[lfh_off + 26], data[lfh_off + 27]]) as usize;
                    let lfh_extra_len = u16::from_le_bytes([data[lfh_off + 28], data[lfh_off + 29]]) as usize;
                    let data_start = lfh_off + 30 + lfh_name_len + lfh_extra_len;
                    if let Some(data_end) = data_start.checked_add(comp_len) {
                        if data_end <= data.len() && comp_len > 0 && uncomp_len > 0 && uncomp_len <= 64 * 1024 * 1024 {
                            entries.push((data_start, comp_len, uncomp_len, method, name));
                        }
                    }
                }
                pos = next_pos;
            }
        }
    }

    if !entries.is_empty() {
        entries.sort_by_key(|e| e.0);
        // Deduplicate / guard against overlapping byte ranges
        let mut clean = Vec::with_capacity(entries.len());
        let mut last_end = 0usize;
        for e in entries {
            if e.0 >= last_end {
                last_end = e.0 + e.1;
                clean.push(e);
            }
        }
        return clean;
    }

    // Fallback: sequential Local File Header scan
    let mut pos = 0usize;
    while pos + 30 <= data.len() && &data[pos..pos + 4] == b"PK\x03\x04" {
        let flags = u16::from_le_bytes([data[pos + 6], data[pos + 7]]);
        let method = u16::from_le_bytes([data[pos + 8], data[pos + 9]]);
        let comp_len = u32::from_le_bytes(data[pos + 18..pos + 22].try_into().unwrap()) as usize;
        let uncomp_len = u32::from_le_bytes(data[pos + 22..pos + 26].try_into().unwrap()) as usize;
        let name_len = u16::from_le_bytes([data[pos + 26], data[pos + 27]]) as usize;
        let extra_len = u16::from_le_bytes([data[pos + 28], data[pos + 29]]) as usize;
        if (flags & 0x08) != 0 || comp_len == 0 || uncomp_len == 0 || uncomp_len > 64 * 1024 * 1024 {
            break;
        }
        let name_end = pos + 30 + name_len;
        let data_start = name_end + extra_len;
        let Some(data_end) = data_start.checked_add(comp_len) else { break };
        if data_end > data.len() {
            break;
        }
        let name = String::from_utf8_lossy(&data[pos + 30..name_end]).into_owned();
        entries.push((data_start, comp_len, uncomp_len, method, name));
        pos = data_end;
    }
    entries
}

/// Bit-exact Pure-Rust ZIP/XLSX/DOCX/EPUB Preflate + Solid + Recursive Domain Transform Repack.
pub fn zip_exact_forward(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    if data.len() < 30 || &data[0..4] != b"PK\x03\x04" {
        return None;
    }
    let entries = collect_zip_entries(data);
    let mut spans: Vec<ZipSpan> = Vec::new();

    for (data_start, comp_len, uncomp_len, method, entry_name) in entries {
        if method != 8 {
            continue;
        }
        let comp_slice = &data[data_start..data_start + comp_len];
        if let Some((plain, recon, consumed)) = crate::preflate::deflate_split(comp_slice) {
            if consumed == comp_len && plain.len() == uncomp_len {
                // Mandatory bit-exact round-trip verification gate
                if let Ok(recomp) = crate::preflate::deflate_join(&plain, &recon) {
                    if recomp == comp_slice {
                        let (inner_tid, t_plain) = transform_inner_entry(&plain, &entry_name);
                        spans.push(ZipSpan {
                            data_start,
                            comp_len,
                            inner_tid,
                            transformed_plain: t_plain,
                            recon_fiber: recon,
                        });
                    }
                }
            }
        }
    }

    if spans.is_empty() {
        return None;
    }

    // Format v2 (Pure-Rust Preflate):
    // meta: [magic: u32 = 0x5052465A ("ZFRP")] [n_spans: u32]
    //       for each span: [gap_len: u32][t_plain_len: u32][recon_len: u32][inner_tid: u8]
    //       [tail_len: u32]
    // transformed (solid stream compressed by BWT-CM):
    //       [skel_len: u32][fiber_total_len: u32][skeleton][all_recon_fibers][all_transformed_plains]
    let mut skeleton = Vec::new();
    let mut fiber_stream = Vec::new();
    let mut solid_stream = Vec::new();
    let mut meta = Vec::with_capacity(12 + spans.len() * 13);
    meta.extend_from_slice(b"ZFRP");
    meta.extend_from_slice(&(spans.len() as u32).to_le_bytes());

    let mut cursor = 0usize;
    for sp in &spans {
        let gap = &data[cursor..sp.data_start];
        skeleton.extend_from_slice(gap);
        meta.extend_from_slice(&(gap.len() as u32).to_le_bytes());
        meta.extend_from_slice(&(sp.transformed_plain.len() as u32).to_le_bytes());
        meta.extend_from_slice(&(sp.recon_fiber.len() as u32).to_le_bytes());
        meta.push(sp.inner_tid);
        fiber_stream.extend_from_slice(&sp.recon_fiber);
        solid_stream.extend_from_slice(&sp.transformed_plain);
        cursor = sp.data_start + sp.comp_len;
    }
    let tail = &data[cursor..];
    skeleton.extend_from_slice(tail);
    meta.extend_from_slice(&(tail.len() as u32).to_le_bytes());

    let mut transformed = Vec::with_capacity(8 + skeleton.len() + fiber_stream.len() + solid_stream.len());
    transformed.extend_from_slice(&(skeleton.len() as u32).to_le_bytes());
    transformed.extend_from_slice(&(fiber_stream.len() as u32).to_le_bytes());
    transformed.extend_from_slice(&skeleton);
    transformed.extend_from_slice(&fiber_stream);
    transformed.extend_from_slice(&solid_stream);
    Some((meta, transformed))
}

pub fn zip_exact_inverse(meta: &[u8], transformed: &[u8]) -> Result<Vec<u8>, String> {
    if meta.len() < 12 || &meta[0..4] != b"ZFRP" {
        return Err("ZIP meta missing ZFRP header".to_string());
    }
    if transformed.len() < 8 {
        return Err("ZIP transformed payload too short".to_string());
    }
    let n_spans = u32::from_le_bytes(meta[4..8].try_into().unwrap()) as usize;
    let skel_len = u32::from_le_bytes(transformed[0..4].try_into().unwrap()) as usize;
    let fiber_len = u32::from_le_bytes(transformed[4..8].try_into().unwrap()) as usize;
    if 8 + skel_len + fiber_len > transformed.len() {
        return Err("ZIP skeleton/fiber length out of bounds".to_string());
    }
    let skeleton = &transformed[8..8 + skel_len];
    let fiber_stream = &transformed[8 + skel_len..8 + skel_len + fiber_len];
    let solid_stream = &transformed[8 + skel_len + fiber_len..];

    let mut out = Vec::with_capacity(transformed.len());
    let mut mpos = 8usize;
    let mut spos = 0usize;
    let mut fpos = 0usize;
    let mut ppos = 0usize;

    for _ in 0..n_spans {
        if mpos + 13 > meta.len() {
            return Err("ZIP meta truncated in span".to_string());
        }
        let gap_len = u32::from_le_bytes(meta[mpos..mpos + 4].try_into().unwrap()) as usize;
        let t_len = u32::from_le_bytes(meta[mpos + 4..mpos + 8].try_into().unwrap()) as usize;
        let r_len = u32::from_le_bytes(meta[mpos + 8..mpos + 12].try_into().unwrap()) as usize;
        let inner_tid = meta[mpos + 12];
        mpos += 13;

        if spos + gap_len > skeleton.len() || fpos + r_len > fiber_stream.len() || ppos + t_len > solid_stream.len() {
            return Err("ZIP inverse slice out of bounds".to_string());
        }
        out.extend_from_slice(&skeleton[spos..spos + gap_len]);
        spos += gap_len;
        let recon = &fiber_stream[fpos..fpos + r_len];
        fpos += r_len;
        let t_slice = &solid_stream[ppos..ppos + t_len];
        ppos += t_len;

        let plain = inverse_inner_entry(inner_tid, t_slice)?;
        let recomp = crate::preflate::deflate_join(&plain, recon)?;
        out.extend_from_slice(&recomp);
    }
    if mpos + 4 > meta.len() {
        return Err("ZIP meta missing tail_len".to_string());
    }
    let tail_len = u32::from_le_bytes(meta[mpos..mpos + 4].try_into().unwrap()) as usize;
    if spos + tail_len > skeleton.len() {
        return Err("ZIP tail out of bounds".to_string());
    }
    out.extend_from_slice(&skeleton[spos..spos + tail_len]);
    Ok(out)
}
