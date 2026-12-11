//! Loop 6: Structured & Tabular Data Exact Transforms (CSV + JSONL)
//! - CSV: Columnar Transposition + Text-Native ALP (TN-ALP) decimal-scaling integerization
//!        + 1st/2nd-order Delta-ZigZag + String Dictionary + Dialect Patch Stream (100% bit-exact!)
//! - JSONL: Schema Template Shredding + per-slot columnar TN-ALP / Delta-ZigZag / StringDict (100% bit-exact!)

use std::collections::HashMap;

#[inline]
fn zigzag_i64(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
fn unzigzag_u64(u: u64) -> i64 {
    ((u >> 1) as i64) ^ (-((u & 1) as i64))
}

fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= data.len() {
            return Err("varint EOF".to_string());
        }
        let b = data[*pos];
        *pos += 1;
        val |= ((b & 0x7F) as u64) << shift;
        if b < 0x80 {
            return Ok(val);
        }
        shift += 7;
        if shift >= 64 {
            return Err("varint overflow".to_string());
        }
    }
}

/// Text-Native ALP (TN-ALP): parses canonical fixed-scale ASCII decimal (e.g. `21.50` with scale=2 -> `2150`).
/// Guarantees `format_tn_alp(val, scale) == raw` bit-for-bit; any non-canonical string returns None -> Dialect Patch!
fn parse_tn_alp(raw: &[u8], scale: u8) -> Option<i64> {
    if raw.is_empty() || raw.len() > 20 {
        return None;
    }
    let (neg, body) = if raw[0] == b'-' {
        (true, &raw[1..])
    } else {
        (false, raw)
    };
    if body.is_empty() {
        return None;
    }
    if scale == 0 {
        // Canonical integer: no leading zero unless "0", and no "-0"
        if body.len() > 1 && body[0] == b'0' {
            return None;
        }
        if neg && body == b"0" {
            return None;
        }
        let mut acc = 0i64;
        for &c in body {
            if !c.is_ascii_digit() {
                return None;
            }
            acc = acc.checked_mul(10)?.checked_add((c - b'0') as i64)?;
        }
        return Some(if neg { -acc } else { acc });
    }

    let dot_pos = body.iter().position(|&c| c == b'.')?;
    let int_part = &body[..dot_pos];
    let frac_part = &body[dot_pos + 1..];
    if int_part.is_empty() || frac_part.len() != scale as usize {
        return None;
    }
    if int_part.len() > 1 && int_part[0] == b'0' {
        return None;
    }
    let mut acc = 0i64;
    for &c in int_part {
        if !c.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((c - b'0') as i64)?;
    }
    for &c in frac_part {
        if !c.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((c - b'0') as i64)?;
    }
    if neg && acc == 0 {
        return None; // avoid -0.00 mismatch
    }
    Some(if neg { -acc } else { acc })
}

fn format_tn_alp(val: i64, scale: u8, out: &mut Vec<u8>) {
    if scale == 0 {
        out.extend_from_slice(val.to_string().as_bytes());
        return;
    }
    let neg = val < 0;
    let abs = val.unsigned_abs();
    let pow10 = 10u64.pow(scale as u32);
    let ip = abs / pow10;
    let fp = abs % pow10;
    if neg {
        out.push(b'-');
    }
    let s = format!("{}.{:0width$}", ip, fp, width = scale as usize);
    out.extend_from_slice(s.as_bytes());
}

/// Encodes a single typed column using the best of: TN-ALP (scale 0..4) + Delta/Delta2, StringDict, or Raw.
fn encode_column(col: &[&[u8]], out: &mut Vec<u8>) {
    let n = col.len();
    // Sample first 128 values to detect dominant decimal scale
    let sample_n = n.min(128);
    let mut scale_hits = [0usize; 5]; // scale 0..=4
    for &cell in &col[..sample_n] {
        for sc in 0u8..=4 {
            if parse_tn_alp(cell, sc).is_some() {
                scale_hits[sc as usize] += 1;
                break;
            }
        }
    }
    let (best_sc, best_hits) = scale_hits
        .iter()
        .enumerate()
        .max_by_key(|&(_, &h)| h)
        .unwrap();

    if *best_hits * 10 >= sample_n * 8 {
        // TN-ALP + Delta-of-Delta (or 1st-order Delta) + Dialect Patch Stream!
        let scale = best_sc as u8;
        let mut vals = Vec::with_capacity(n);
        let mut patches: Vec<(usize, &[u8])> = Vec::new();
        let mut last_valid = 0i64;
        for (i, &cell) in col.iter().enumerate() {
            if let Some(v) = parse_tn_alp(cell, scale) {
                vals.push(v);
                last_valid = v;
            } else {
                vals.push(last_valid);
                patches.push((i, cell));
            }
        }
        // Choose order 1 vs order 2 delta by L1 magnitude
        let mut l1_d1 = 0u128;
        let mut l1_d2 = 0u128;
        let mut p1 = 0i64;
        let mut pd1 = 0i64;
        for &v in &vals {
            let d1 = v.wrapping_sub(p1);
            let d2 = d1.wrapping_sub(pd1);
            l1_d1 += d1.unsigned_abs() as u128;
            l1_d2 += d2.unsigned_abs() as u128;
            p1 = v;
            pd1 = d1;
        }
        let order = if l1_d2 < l1_d1 { 2u8 } else { 1u8 };

        out.push(1u8); // codec = TN-ALP
        out.push(scale);
        out.push(order);
        let mut prev = 0i64;
        let mut prev_d = 0i64;
        for &v in &vals {
            let d1 = v.wrapping_sub(prev);
            let d = if order == 2 { d1.wrapping_sub(prev_d) } else { d1 };
            write_varint(out, zigzag_i64(d));
            prev = v;
            prev_d = d1;
        }
        // Dialect Patch Stream
        write_varint(out, patches.len() as u64);
        let mut prev_idx = 0usize;
        for (idx, raw) in patches {
            write_varint(out, (idx - prev_idx) as u64);
            prev_idx = idx;
            write_varint(out, raw.len() as u64);
            out.extend_from_slice(raw);
        }
        return;
    }

    // Check cardinality for String Dictionary
    let mut dict_map: HashMap<&[u8], u32> = HashMap::new();
    let mut dict_list: Vec<&[u8]> = Vec::new();
    let mut ids: Vec<u32> = Vec::with_capacity(n);
    for &cell in col {
        let id = if let Some(&existing) = dict_map.get(cell) {
            existing
        } else {
            let new_id = dict_list.len() as u32;
            dict_map.insert(cell, new_id);
            dict_list.push(cell);
            new_id
        };
        ids.push(id);
    }

    if dict_list.len() * 4 <= n && dict_list.len() <= 65536 {
        out.push(2u8); // codec = StringDict
        write_varint(out, dict_list.len() as u64);
        for &s in &dict_list {
            write_varint(out, s.len() as u64);
            out.extend_from_slice(s);
        }
        for id in ids {
            write_varint(out, id as u64);
        }
    } else {
        out.push(0u8); // codec = RawColumn (lengths lane then bytes lane)
        for &cell in col {
            write_varint(out, cell.len() as u64);
        }
        for &cell in col {
            out.extend_from_slice(cell);
        }
    }
}

fn decode_column(data: &[u8], pos: &mut usize, n: usize) -> Result<Vec<Vec<u8>>, String> {
    if *pos >= data.len() {
        return Err("Column EOF".to_string());
    }
    let codec = data[*pos];
    *pos += 1;
    match codec {
        1 => {
            let scale = data[*pos];
            let order = data[*pos + 1];
            *pos += 2;
            let mut vals = Vec::with_capacity(n);
            let mut prev = 0i64;
            let mut prev_d = 0i64;
            for _ in 0..n {
                let d = unzigzag_u64(read_varint(data, pos)?);
                let d1 = if order == 2 { prev_d.wrapping_add(d) } else { d };
                let v = prev.wrapping_add(d1);
                prev = v;
                prev_d = d1;
                let mut s = Vec::with_capacity(16);
                format_tn_alp(v, scale, &mut s);
                vals.push(s);
            }
            let n_patches = read_varint(data, pos)? as usize;
            let mut idx = 0usize;
            for _ in 0..n_patches {
                idx += read_varint(data, pos)? as usize;
                let rlen = read_varint(data, pos)? as usize;
                if *pos + rlen > data.len() || idx >= n {
                    return Err("Patch out of bounds".to_string());
                }
                vals[idx] = data[*pos..*pos + rlen].to_vec();
                *pos += rlen;
            }
            Ok(vals)
        }
        2 => {
            let dlen = read_varint(data, pos)? as usize;
            let mut dict = Vec::with_capacity(dlen);
            for _ in 0..dlen {
                let slen = read_varint(data, pos)? as usize;
                if *pos + slen > data.len() {
                    return Err("Dict EOF".to_string());
                }
                dict.push(&data[*pos..*pos + slen]);
                *pos += slen;
            }
            let mut vals = Vec::with_capacity(n);
            for _ in 0..n {
                let id = read_varint(data, pos)? as usize;
                if id >= dlen {
                    return Err("Dict ID out of bounds".to_string());
                }
                vals.push(dict[id].to_vec());
            }
            Ok(vals)
        }
        0 => {
            let mut lens = Vec::with_capacity(n);
            for _ in 0..n {
                lens.push(read_varint(data, pos)? as usize);
            }
            let mut vals = Vec::with_capacity(n);
            for l in lens {
                if *pos + l > data.len() {
                    return Err("Raw col EOF".to_string());
                }
                vals.push(data[*pos..*pos + l].to_vec());
                *pos += l;
            }
            Ok(vals)
        }
        _ => Err("Unknown column codec".to_string()),
    }
}

/// Bit-exact CSV Columnar + TN-ALP transform.
pub fn csv_exact_forward(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let mut lines: Vec<&[u8]> = Vec::new();
    let mut start = 0usize;
    let mut crlf_count = 0usize;
    for (i, &b) in data.iter().enumerate() {
        if b == b'\n' {
            if i > start && data[i - 1] == b'\r' {
                crlf_count += 1;
                lines.push(&data[start..i - 1]);
            } else {
                lines.push(&data[start..i]);
            }
            start = i + 1;
        }
    }
    let trailing_nl = start == data.len();
    if start < data.len() {
        lines.push(&data[start..]);
    }
    if lines.len() < 8 || (crlf_count > 0 && crlf_count != lines.len()) {
        return None;
    }
    let use_crlf = crlf_count == lines.len();

    let header = lines[0];
    let n_cols = header.iter().filter(|&&b| b == b',').count() + 1;
    if n_cols < 2 {
        return None;
    }

    let n_rows = lines.len() - 1;
    let mut cols: Vec<Vec<&[u8]>> = vec![Vec::with_capacity(n_rows); n_cols];
    for &line in &lines[1..] {
        // Reject quoted commas cleanly to stay 100% simple & exact
        if line.contains(&b'"') {
            return None;
        }
        let mut c_idx = 0usize;
        let mut s = 0usize;
        for (i, &b) in line.iter().enumerate() {
            if b == b',' {
                if c_idx >= n_cols {
                    return None;
                }
                cols[c_idx].push(&line[s..i]);
                c_idx += 1;
                s = i + 1;
            }
        }
        if c_idx + 1 != n_cols {
            return None;
        }
        cols[c_idx].push(&line[s..]);
    }

    let mut out = Vec::with_capacity(data.len());
    out.push((use_crlf as u8) | ((trailing_nl as u8) << 1));
    write_varint(&mut out, header.len() as u64);
    out.extend_from_slice(header);
    write_varint(&mut out, n_cols as u64);
    write_varint(&mut out, n_rows as u64);
    for col in &cols {
        encode_column(col, &mut out);
    }
    Some((Vec::new(), out))
}

pub fn csv_exact_inverse(_meta: &[u8], data: &[u8]) -> Result<Vec<u8>, String> {
    if data.is_empty() {
        return Err("CSV empty".to_string());
    }
    let flags = data[0];
    let use_crlf = (flags & 1) != 0;
    let trailing_nl = (flags & 2) != 0;
    let mut pos = 1usize;
    let hlen = read_varint(data, &mut pos)? as usize;
    let header = &data[pos..pos + hlen];
    pos += hlen;
    let n_cols = read_varint(data, &mut pos)? as usize;
    let n_rows = read_varint(data, &mut pos)? as usize;

    let mut cols = Vec::with_capacity(n_cols);
    for _ in 0..n_cols {
        cols.push(decode_column(data, &mut pos, n_rows)?);
    }

    let nl: &[u8] = if use_crlf { b"\r\n" } else { b"\n" };
    let mut out = Vec::with_capacity(data.len() * 2);
    out.extend_from_slice(header);
    out.extend_from_slice(nl);
    for r in 0..n_rows {
        for c in 0..n_cols {
            if c > 0 {
                out.push(b',');
            }
            out.extend_from_slice(&cols[c][r]);
        }
        if r + 1 < n_rows || trailing_nl {
            out.extend_from_slice(nl);
        }
    }
    Ok(out)
}

/// Zero-copy flat JSON object tokenizer: extracts structural skeleton + value byte slices.
fn shred_json_line<'a>(line: &'a [u8]) -> Option<(Vec<u8>, Vec<&'a [u8]>)> {
    let mut tpl = Vec::with_capacity(line.len());
    let mut vals: Vec<&'a [u8]> = Vec::new();
    let mut i = 0usize;
    while i < line.len() {
        if line[i] == b':' {
            tpl.push(b':');
            i += 1;
            while i < line.len() && line[i] == b' ' {
                tpl.push(b' ');
                i += 1;
            }
            if i >= line.len() {
                return None;
            }
            // Extract value (string, number, bool, null)
            let v_start = i;
            if line[i] == b'"' {
                i += 1;
                while i < line.len() {
                    if line[i] == b'\\' && i + 1 < line.len() {
                        i += 2;
                    } else if line[i] == b'"' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
            } else if line[i] == b'{' || line[i] == b'[' {
                // Nested object/array: skip shredding this line
                return None;
            } else {
                while i < line.len() && line[i] != b',' && line[i] != b'}' && line[i] != b'\r' && line[i] != b'\n' {
                    i += 1;
                }
            }
            tpl.push(0x01); // value placeholder
            vals.push(&line[v_start..i]);
        } else {
            if line[i] == 0x01 {
                return None;
            }
            tpl.push(line[i]);
            i += 1;
        }
    }
    if vals.is_empty() {
        return None;
    }
    Some((tpl, vals))
}

/// Bit-exact JSONL Schema Template Shredding + Columnar TN-ALP / StringDict transform.
pub fn jsonl_exact_forward(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let mut lines: Vec<&[u8]> = Vec::new();
    let mut start = 0usize;
    for (i, &b) in data.iter().enumerate() {
        if b == b'\n' {
            lines.push(&data[start..=i]);
            start = i + 1;
        }
    }
    if start < data.len() {
        lines.push(&data[start..]);
    }
    if lines.len() < 16 {
        return None;
    }

    let mut tpl_map: HashMap<Vec<u8>, u32> = HashMap::new();
    let mut templates: Vec<Vec<u8>> = Vec::new();
    let mut tpl_ids: Vec<u32> = Vec::with_capacity(lines.len());
    let mut col_vals: Vec<Vec<Vec<&[u8]>>> = Vec::new();

    for &line in &lines {
        let (tpl, vals) = shred_json_line(line)?;
        let tid = if let Some(&id) = tpl_map.get(&tpl) {
            id
        } else {
            let id = templates.len() as u32;
            tpl_map.insert(tpl.clone(), id);
            templates.push(tpl);
            col_vals.push(vec![Vec::new(); vals.len()]);
            id
        };
        tpl_ids.push(tid);
        for (s, v) in vals.into_iter().enumerate() {
            col_vals[tid as usize][s].push(v);
        }
    }

    if templates.len() * 4 > lines.len() {
        return None;
    }

    let mut out = Vec::with_capacity(data.len());
    write_varint(&mut out, lines.len() as u64);
    write_varint(&mut out, templates.len() as u64);
    for (tid, tpl) in templates.iter().enumerate() {
        write_varint(&mut out, tpl.len() as u64);
        out.extend_from_slice(tpl);
        write_varint(&mut out, col_vals[tid].len() as u64);
    }
    for &tid in &tpl_ids {
        write_varint(&mut out, tid as u64);
    }
    for slots in &col_vals {
        for col in slots {
            encode_column(col, &mut out);
        }
    }
    Some((Vec::new(), out))
}

pub fn jsonl_exact_inverse(_meta: &[u8], data: &[u8]) -> Result<Vec<u8>, String> {
    let mut pos = 0usize;
    let n_lines = read_varint(data, &mut pos)? as usize;
    let n_tpls = read_varint(data, &mut pos)? as usize;
    let mut templates = Vec::with_capacity(n_tpls);
    let mut n_slots = Vec::with_capacity(n_tpls);
    for _ in 0..n_tpls {
        let tlen = read_varint(data, &mut pos)? as usize;
        templates.push(&data[pos..pos + tlen]);
        pos += tlen;
        n_slots.push(read_varint(data, &mut pos)? as usize);
    }
    let mut tpl_ids = Vec::with_capacity(n_lines);
    let mut tpl_counts = vec![0usize; n_tpls];
    for _ in 0..n_lines {
        let tid = read_varint(data, &mut pos)? as usize;
        tpl_ids.push(tid);
        tpl_counts[tid] += 1;
    }
    let mut col_vals = Vec::with_capacity(n_tpls);
    for tid in 0..n_tpls {
        let mut slots = Vec::with_capacity(n_slots[tid]);
        for _ in 0..n_slots[tid] {
            slots.push(decode_column(data, &mut pos, tpl_counts[tid])?);
        }
        col_vals.push(slots);
    }

    let mut out = Vec::with_capacity(data.len() * 2);
    let mut cursors = vec![0usize; n_tpls];
    for tid in tpl_ids {
        let row = cursors[tid];
        cursors[tid] += 1;
        let mut slot = 0usize;
        for &b in templates[tid] {
            if b == 0x01 {
                out.extend_from_slice(&col_vals[tid][slot][row]);
                slot += 1;
            } else {
                out.push(b);
            }
        }
    }
    Ok(out)
}

// ============================================================================
// SubShannon v4 Generalized Nested-JSONL Template Columnar + UTF-8 1/2B Alias
// 100% Pure-Rust, 100% Byte-Exact Invertible on arbitrary nested JSONL!
// ============================================================================

/// Extract (skeleton, value_strings) from a single JSONL line.
/// Replaces JSON string values (immediately following `:`) with `\x00` in the skeleton.
fn extract_jsonl_template(line: &[u8]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut skel = Vec::with_capacity(line.len().min(256));
    let mut vals: Vec<Vec<u8>> = Vec::new();
    let n = line.len();
    let mut i = 0usize;
    let mut after_colon = false;

    while i < n {
        let b = line[i];
        if b == b'"' {
            // Find end of JSON string literal
            let start = i + 1;
            let mut j = start;
            let mut esc = false;
            while j < n {
                let c = line[j];
                if esc {
                    esc = false;
                } else if c == b'\\' {
                    esc = true;
                } else if c == b'"' {
                    break;
                }
                j += 1;
            }
            if j < n && after_colon {
                // This string is a JSON value! Replace its body with \x00 placeholder
                skel.push(b'"');
                skel.push(0u8);
                skel.push(b'"');
                vals.push(line[start..j].to_vec());
                i = j + 1;
                after_colon = false;
                continue;
            } else if j < n {
                // JSON key or array string: keep verbatim in skeleton
                skel.extend_from_slice(&line[i..=j]);
                i = j + 1;
                after_colon = false;
                continue;
            }
        }
        if b == b':' {
            after_colon = true;
        } else if !b.is_ascii_whitespace() {
            after_colon = false;
        }
        skel.push(b);
        i += 1;
    }
    (skel, vals)
}

/// Lossless UTF-8 Frequency 1/2-Byte Codepoint Aliasing.
/// Maps top 120 multi-byte UTF-8 codepoints to 1 byte (0x80..0xF7), next 1,536 to 2 bytes (0xF8..0xFD + u8).
fn utf8_freq_alias_forward(input: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let n = input.len();
    if n < 1024 {
        return None;
    }
    let mut non_ascii = 0usize;
    for &b in input {
        if b >= 0x80 { non_ascii += 1; }
    }
    if non_ascii * 4 < n {
        return None; // <25% multi-byte UTF-8 -> skip aliasing
    }

    // Count multi-byte UTF-8 codepoint frequencies
    let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut i = 0usize;
    while i < n {
        let b = input[i];
        if b < 0x80 {
            i += 1;
        } else if let Some((ch_len, cp)) = decode_utf8_at(input, i) {
            *counts.entry(cp).or_insert(0) += 1;
            i += ch_len;
        } else {
            i += 1;
        }
    }
    if counts.is_empty() {
        return None;
    }

    let mut freq_vec: Vec<(u32, u32)> = counts.into_iter().collect();
    freq_vec.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let n1 = freq_vec.len().min(120);
    let n2 = freq_vec.len().saturating_sub(120).min(6 * 256);
    let mut map1: std::collections::HashMap<u32, u8> = std::collections::HashMap::with_capacity(n1);
    let mut map2: std::collections::HashMap<u32, (u8, u8)> = std::collections::HashMap::with_capacity(n2);
    let mut dict_bytes = Vec::with_capacity((n1 + n2) * 4 + 8);
    dict_bytes.extend_from_slice(&(n1 as u16).to_le_bytes());
    dict_bytes.extend_from_slice(&(n2 as u16).to_le_bytes());
    for (idx, &(cp, _)) in freq_vec.iter().take(n1).enumerate() {
        map1.insert(cp, 0x80 + idx as u8);
        dict_bytes.extend_from_slice(&cp.to_le_bytes());
    }
    for (idx, &(cp, _)) in freq_vec.iter().skip(n1).take(n2).enumerate() {
        let hi = 0xF8 + (idx >> 8) as u8;
        let lo = (idx & 0xFF) as u8;
        map2.insert(cp, (hi, lo));
        dict_bytes.extend_from_slice(&cp.to_le_bytes());
    }

    let mut out = Vec::with_capacity(n / 2 + 64);
    let mut pos = 0usize;
    while pos < n {
        let b = input[pos];
        if b < 0x80 {
            out.push(b);
            pos += 1;
        } else if let Some((ch_len, cp)) = decode_utf8_at(input, pos) {
            if let Some(&t1) = map1.get(&cp) {
                out.push(t1);
            } else if let Some(&(hi, lo)) = map2.get(&cp) {
                out.push(hi);
                out.push(lo);
            } else {
                out.push(0xFE);
                out.push(ch_len as u8);
                out.extend_from_slice(&input[pos..pos + ch_len]);
            }
            pos += ch_len;
        } else {
            out.push(0xFF);
            out.push(b);
            pos += 1;
        }
    }
    Some((dict_bytes, out))
}

#[inline(always)]
fn decode_utf8_at(s: &[u8], i: usize) -> Option<(usize, u32)> {
    let b0 = s[i];
    if b0 < 0xC2 {
        return None;
    } else if b0 < 0xE0 {
        if i + 1 >= s.len() { return None; }
        let b1 = s[i + 1];
        if (b1 & 0xC0) != 0x80 { return None; }
        let cp = (((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32);
        Some((2, cp))
    } else if b0 < 0xF0 {
        if i + 2 >= s.len() { return None; }
        let (b1, b2) = (s[i + 1], s[i + 2]);
        if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 { return None; }
        let cp = (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32);
        if cp < 0x800 || (0xD800..=0xDFFF).contains(&cp) { return None; }
        Some((3, cp))
    } else if b0 <= 0xF4 {
        if i + 3 >= s.len() { return None; }
        let (b1, b2, b3) = (s[i + 1], s[i + 2], s[i + 3]);
        if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80 { return None; }
        let cp = (((b0 & 0x07) as u32) << 18) | (((b1 & 0x3F) as u32) << 12) | (((b2 & 0x3F) as u32) << 6) | ((b3 & 0x3F) as u32);
        if cp < 0x10000 || cp > 0x10FFFF { return None; }
        Some((4, cp))
    } else {
        None
    }
}

fn utf8_freq_alias_inverse(dict: &[u8], data: &[u8]) -> Result<Vec<u8>, String> {
    if dict.len() < 4 {
        return Err("UTF-8 alias dict too short".to_string());
    }
    let n1 = u16::from_le_bytes([dict[0], dict[1]]) as usize;
    let n2 = u16::from_le_bytes([dict[2], dict[3]]) as usize;
    if dict.len() < 4 + (n1 + n2) * 4 {
        return Err("UTF-8 alias dict truncated".to_string());
    }
    let mut tab1 = Vec::with_capacity(n1);
    let mut tab2 = Vec::with_capacity(n2);
    let mut pos = 4usize;
    for _ in 0..n1 {
        let cp = u32::from_le_bytes(dict[pos..pos + 4].try_into().unwrap());
        pos += 4;
        let ch = char::from_u32(cp).ok_or_else(|| "Invalid codepoint in dict1".to_string())?;
        let mut buf = [0u8; 4];
        tab1.push(ch.encode_utf8(&mut buf).as_bytes().to_vec());
    }
    for _ in 0..n2 {
        let cp = char::from_u32(u32::from_le_bytes(dict[pos..pos + 4].try_into().unwrap())).ok_or_else(|| "Invalid codepoint in dict2".to_string())?;
        pos += 4;
        let mut buf = [0u8; 4];
        tab2.push(cp.encode_utf8(&mut buf).as_bytes().to_vec());
    }

    let mut out = Vec::with_capacity(data.len() * 2);
    let mut i = 0usize;
    while i < data.len() {
        let b = data[i];
        if b < 0x80 {
            out.push(b);
            i += 1;
        } else if b < 0xF8 {
            let idx = (b - 0x80) as usize;
            if idx >= tab1.len() { return Err("UTF-8 alias1 OOB".to_string()); }
            out.extend_from_slice(&tab1[idx]);
            i += 1;
        } else if b <= 0xFD {
            if i + 1 >= data.len() { return Err("UTF-8 alias2 truncated".to_string()); }
            let idx = ((b - 0xF8) as usize) * 256 + (data[i + 1] as usize);
            if idx >= tab2.len() { return Err("UTF-8 alias2 OOB".to_string()); }
            out.extend_from_slice(&tab2[idx]);
            i += 2;
        } else if b == 0xFE {
            if i + 1 >= data.len() { return Err("UTF-8 esc truncated".to_string()); }
            let l = data[i + 1] as usize;
            if i + 2 + l > data.len() { return Err("UTF-8 esc body truncated".to_string()); }
            out.extend_from_slice(&data[i + 2..i + 2 + l]);
            i += 2 + l;
        } else {
            if i + 1 >= data.len() { return Err("UTF-8 raw truncated".to_string()); }
            out.push(data[i + 1]);
            i += 2;
        }
    }
    Ok(out)
}

/// Generalized Nested-JSONL Template Columnar + UTF-8 1/2B Aliasing forward transform.
pub fn jsonl_v4_forward(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    if data.len() < 512 || data[0] != b'{' {
        return None;
    }
    // Split into lines keeping exact line endings (\n or \r\n)
    let mut lines: Vec<&[u8]> = Vec::new();
    let mut start = 0usize;
    for (i, &b) in data.iter().enumerate() {
        if b == b'\n' {
            lines.push(&data[start..=i]);
            start = i + 1;
        }
    }
    if start < data.len() {
        lines.push(&data[start..]);
    }
    if lines.len() < 8 {
        return None;
    }

    let mut skel_map: std::collections::HashMap<Vec<u8>, u8> = std::collections::HashMap::new();
    let mut skels: Vec<(Vec<u8>, usize)> = Vec::new(); // (skeleton_bytes, n_slots)
    let mut line_tids: Vec<u8> = Vec::with_capacity(lines.len());
    let mut col_streams: Vec<Vec<u8>> = Vec::new(); // flat per-skeleton-slot streams
    let mut col_offsets: Vec<usize> = Vec::new();   // starting column index for each skeleton
    let mut raw_fallback: Vec<u8> = Vec::new();
    let mut matched_lines = 0usize;

    for &line in &lines {
        if !line.starts_with(b"{") {
            line_tids.push(255);
            raw_fallback.extend_from_slice(&(line.len() as u32).to_le_bytes());
            raw_fallback.extend_from_slice(line);
            continue;
        }
        let (skel, vals) = extract_jsonl_template(line);
        if vals.is_empty() {
            line_tids.push(255);
            raw_fallback.extend_from_slice(&(line.len() as u32).to_le_bytes());
            raw_fallback.extend_from_slice(line);
            continue;
        }
        let tid = if let Some(&id) = skel_map.get(&skel) {
            id
        } else if skels.len() < 64 {
            let id = skels.len() as u8;
            let off = col_streams.len();
            col_offsets.push(off);
            for _ in 0..vals.len() {
                col_streams.push(Vec::new());
            }
            skel_map.insert(skel.clone(), id);
            skels.push((skel, vals.len()));
            id
        } else {
            line_tids.push(255);
            raw_fallback.extend_from_slice(&(line.len() as u32).to_le_bytes());
            raw_fallback.extend_from_slice(line);
            continue;
        };
        line_tids.push(tid);
        matched_lines += 1;
        let off = col_offsets[tid as usize];
        for (k, v) in vals.into_iter().enumerate() {
            let st = &mut col_streams[off + k];
            // Escape \x01 and \x02 so \x01 is an unambiguous record separator
            for &b in &v {
                if b == 0x01 || b == 0x02 {
                    st.push(0x02);
                    st.push(b);
                } else {
                    st.push(b);
                }
            }
            st.push(0x01);
        }
    }

    if matched_lines * 5 < lines.len() * 4 {
        return None; // <80% matched -> not a regular JSONL
    }

    // Concatenate columnar streams
    let mut col_lens = Vec::with_capacity(col_streams.len());
    let mut joined = Vec::new();
    for st in &col_streams {
        col_lens.push(st.len() as u32);
        joined.extend_from_slice(st);
    }

    // Apply lossless UTF-8 Frequency 1/2B Aliasing if beneficial
    let (utf_flag, utf_dict, payload_body) = if let Some((dict, aliased)) = utf8_freq_alias_forward(&joined) {
        if aliased.len() + dict.len() < joined.len() {
            (1u8, dict, aliased)
        } else {
            (0u8, Vec::new(), joined)
        }
    } else {
        (0u8, Vec::new(), joined)
    };

    // Pack metadata
    let mut meta = Vec::with_capacity(512 + line_tids.len() + utf_dict.len() + raw_fallback.len());
    meta.push(utf_flag);
    meta.extend_from_slice(&(skels.len() as u16).to_le_bytes());
    for (sk, nslots) in &skels {
        meta.extend_from_slice(&(*nslots as u16).to_le_bytes());
        meta.extend_from_slice(&(sk.len() as u32).to_le_bytes());
        meta.extend_from_slice(sk);
    }
    meta.extend_from_slice(&(lines.len() as u32).to_le_bytes());
    meta.extend_from_slice(&line_tids);
    meta.extend_from_slice(&(col_lens.len() as u32).to_le_bytes());
    for &cl in &col_lens {
        meta.extend_from_slice(&cl.to_le_bytes());
    }
    meta.extend_from_slice(&(utf_dict.len() as u32).to_le_bytes());
    meta.extend_from_slice(&utf_dict);
    meta.extend_from_slice(&(raw_fallback.len() as u32).to_le_bytes());
    meta.extend_from_slice(&raw_fallback);

    Some((meta, payload_body))
}

pub fn jsonl_v4_inverse(meta: &[u8], payload: &[u8]) -> Result<Vec<u8>, String> {
    if meta.len() < 16 {
        return Err("JSONL v4 meta too short".to_string());
    }
    let utf_flag = meta[0];
    let mut pos = 1usize;
    let n_skels = u16::from_le_bytes([meta[pos], meta[pos + 1]]) as usize;
    pos += 2;
    let mut skels = Vec::with_capacity(n_skels);
    let mut col_offsets = Vec::with_capacity(n_skels);
    let mut total_cols = 0usize;
    for _ in 0..n_skels {
        let nslots = u16::from_le_bytes([meta[pos], meta[pos + 1]]) as usize;
        pos += 2;
        let slen = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        skels.push((&meta[pos..pos + slen], nslots));
        col_offsets.push(total_cols);
        total_cols += nslots;
        pos += slen;
    }
    let n_lines = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let line_tids = &meta[pos..pos + n_lines];
    pos += n_lines;
    let n_cols = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let mut col_lens = Vec::with_capacity(n_cols);
    for _ in 0..n_cols {
        col_lens.push(u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize);
        pos += 4;
    }
    let dict_len = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let utf_dict = &meta[pos..pos + dict_len];
    pos += dict_len;
    let fb_len = u32::from_le_bytes(meta[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let raw_fallback = &meta[pos..pos + fb_len];

    let joined = if utf_flag == 1 {
        utf8_freq_alias_inverse(utf_dict, payload)?
    } else {
        payload.to_vec()
    };

    // Slice columns
    let mut col_slices = Vec::with_capacity(n_cols);
    let mut col_cursors = vec![0usize; n_cols];
    let mut jpos = 0usize;
    for &cl in &col_lens {
        if jpos + cl > joined.len() {
            return Err("JSONL v4 column truncated".to_string());
        }
        col_slices.push(&joined[jpos..jpos + cl]);
        jpos += cl;
    }

    let mut out = Vec::with_capacity(joined.len() + n_lines * 64);
    let mut fb_pos = 0usize;
    for &tid in line_tids {
        if tid == 255 {
            let l = u32::from_le_bytes(raw_fallback[fb_pos..fb_pos + 4].try_into().unwrap()) as usize;
            fb_pos += 4;
            out.extend_from_slice(&raw_fallback[fb_pos..fb_pos + l]);
            fb_pos += l;
        } else {
            let (sk, _nslots) = skels[tid as usize];
            let off = col_offsets[tid as usize];
            let mut slot_k = 0usize;
            for &b in sk {
                if b == 0u8 {
                    let ci = off + slot_k;
                    let sl = col_slices[ci];
                    let mut p = col_cursors[ci];
                    while p < sl.len() {
                        let c = sl[p];
                        p += 1;
                        if c == 0x01 {
                            break;
                        } else if c == 0x02 {
                            if p < sl.len() {
                                out.push(sl[p]);
                                p += 1;
                            }
                        } else {
                            out.push(c);
                        }
                    }
                    col_cursors[ci] = p;
                    slot_k += 1;
                } else {
                    out.push(b);
                }
            }
        }
    }
    Ok(out)
}
