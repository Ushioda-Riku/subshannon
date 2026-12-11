use crate::format::{read_varint, write_varint};
use preflate_rs::{preflate_whole_deflate_stream, recreate_whole_deflate_stream, PreflateConfig};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TransformId {
    None = 0,
    ZipNnF32 = 1,
    WavPcmPred = 2,
    CsvColumnar = 3,
    NdjsonColumnar = 4,
    GzipRecursive = 5,
    PngMedYCoCg = 6,
    X86Bcj = 7,
}

impl TransformId {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::ZipNnF32),
            2 => Some(Self::WavPcmPred),
            3 => Some(Self::CsvColumnar),
            4 => Some(Self::NdjsonColumnar),
            5 => Some(Self::GzipRecursive),
            6 => Some(Self::PngMedYCoCg),
            7 => Some(Self::X86Bcj),
            _ => None,
        }
    }
}

#[inline(always)]
fn h1_sample(data: &[u8]) -> f64 {
    let n = data.len().min(32768);
    if n < 2 {
        return 8.0;
    }
    let slice = &data[..n];
    let mut pair = vec![0u32; 65536];
    let mut ctx = [0u32; 256];
    for w in slice.windows(2) {
        pair[((w[0] as usize) << 8) | (w[1] as usize)] += 1;
        ctx[w[0] as usize] += 1;
    }
    let tot = (n - 1) as f64;
    let mut h1 = 0.0;
    for prev in 0..256 {
        let cc = ctx[prev];
        if cc == 0 {
            continue;
        }
        let p_ctx = cc as f64 / tot;
        let ccf = cc as f64;
        let base = prev << 8;
        let mut sub = 0.0;
        for curr in 0..256 {
            let pc = pair[base | curr];
            if pc > 0 {
                let p = pc as f64 / ccf;
                sub -= p * p.log2();
            }
        }
        h1 += p_ctx * sub;
    }
    h1
}

#[inline(always)]
pub fn zigzag_i32(x: i32) -> u32 {
    ((x << 1) ^ (x >> 31)) as u32
}

#[inline(always)]
pub fn unzigzag_i32(u: u32) -> i32 {
    ((u >> 1) as i32) ^ -((u & 1) as i32)
}

#[inline(always)]
pub fn med_predict(w: i32, n: i32, nw: i32) -> i32 {
    let mn = w.min(n);
    let mx = w.max(n);
    if nw >= mx {
        mn
    } else if nw <= mn {
        mx
    } else {
        w + n - nw
    }
}

#[inline(always)]
pub fn rgb_to_ycocg_r(r: u8, g: u8, b: u8) -> (i16, i16, i16) {
    let (r, g, b) = (r as i32, g as i32, b as i32);
    let co = r - b;
    let t = b + (co >> 1);
    let cg = g - t;
    let y = t + (cg >> 1);
    (y as i16, co as i16, cg as i16)
}

#[inline(always)]
pub fn ycocg_r_to_rgb(y: i16, co: i16, cg: i16) -> (u8, u8, u8) {
    let (y, co, cg) = (y as i32, co as i32, cg as i32);
    let t = y - (cg >> 1);
    let g = cg + t;
    let b = t - (co >> 1);
    let r = b + co;
    (r as u8, g as u8, b as u8)
}

// ============================================================================
// 1. ZipNN Float32 Rotation + 4-Plane Split + Per-Plane Adaptive Delta
// ============================================================================
fn try_encode_zipnn_f32(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < 512 || (data.len() % 4) != 0 {
        return None;
    }
    let n = data.len() / 4;
    let sample_n = n.min(4096);
    let mut bad = 0usize;
    let mut exp_sample = Vec::with_capacity(sample_n);
    for i in 0..sample_n {
        let u = u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().ok()?);
        let exp = ((u >> 23) & 0xFF) as u8;
        if exp == 0xFF {
            bad += 1;
        }
        exp_sample.push(exp);
    }
    if bad * 100 > sample_n {
        return None;
    }
    let h_exp = h1_sample(&exp_sample);
    if h_exp > 4.5 {
        return None;
    }

    let mut planes = vec![vec![0u8; n]; 4];
    for i in 0..n {
        let u = u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().ok()?);
        let rot = u.rotate_left(1); // [exp(8) | mant(23) | sign(1)]
        let bytes = rot.to_be_bytes();
        planes[0][i] = bytes[0];
        planes[1][i] = bytes[1];
        planes[2][i] = bytes[2];
        planes[3][i] = bytes[3];
    }

    let mut delta_mask = 0u8;
    for p in 0..4 {
        let h_raw = h1_sample(&planes[p]);
        let mut diff = vec![0u8; n];
        let mut prev = 0u8;
        for i in 0..n {
            diff[i] = planes[p][i].wrapping_sub(prev);
            prev = planes[p][i];
        }
        let h_diff = h1_sample(&diff);
        if h_diff + 0.05 < h_raw {
            planes[p] = diff;
            delta_mask |= 1 << p;
        }
    }

    let mut out = Vec::with_capacity(1 + data.len());
    out.push(delta_mask);
    for p in 0..4 {
        out.extend_from_slice(&planes[p]);
    }
    Some(out)
}

fn decode_zipnn_f32(enc: &[u8]) -> Option<Vec<u8>> {
    if enc.is_empty() || ((enc.len() - 1) % 4) != 0 {
        return None;
    }
    let delta_mask = enc[0];
    let n = (enc.len() - 1) / 4;
    let mut planes = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for p in 0..4 {
        let start = 1 + p * n;
        let mut pl = enc[start..start + n].to_vec();
        if (delta_mask & (1 << p)) != 0 {
            let mut acc = 0u8;
            for b in &mut pl {
                acc = acc.wrapping_add(*b);
                *b = acc;
            }
        }
        planes[p] = pl;
    }
    let mut out = Vec::with_capacity(n * 4);
    for i in 0..n {
        let rot = u32::from_be_bytes([planes[0][i], planes[1][i], planes[2][i], planes[3][i]]);
        let u = rot.rotate_right(1);
        out.extend_from_slice(&u.to_le_bytes());
    }
    Some(out)
}

// ============================================================================
// 2. WAV 16-bit PCM Fixed-Point Predictor + ZigZag Byte-Plane Split
// ============================================================================
fn try_encode_wav_pcm(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < 64 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return None;
    }
    // Locate "fmt " and "data" chunks cleanly
    let mut pos = 12usize;
    let mut bits_per_sample = 0u16;
    let mut channels = 0u16;
    let mut audio_fmt = 0u16;
    let mut data_offset = None;
    let mut data_len = 0usize;

    while pos + 8 <= data.len() {
        let tag = &data[pos..pos + 4];
        let sz = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().ok()?) as usize;
        pos += 8;
        if pos + sz > data.len() {
            return None;
        }
        if tag == b"fmt " && sz >= 16 {
            audio_fmt = u16::from_le_bytes([data[pos], data[pos + 1]]);
            channels = u16::from_le_bytes([data[pos + 2], data[pos + 3]]);
            bits_per_sample = u16::from_le_bytes([data[pos + 14], data[pos + 15]]);
        } else if tag == b"data" {
            data_offset = Some(pos);
            data_len = sz;
            break;
        }
        pos += sz + (sz & 1);
    }

    if audio_fmt != 1 || bits_per_sample != 16 || channels == 0 || channels > 2 {
        return None;
    }
    let off = data_offset?;
    if data_len < 64 || (data_len % (2 * channels as usize)) != 0 {
        return None;
    }

    let n_samples = data_len / 2;
    let mut s = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let idx = off + i * 2;
        s.push(i16::from_le_bytes([data[idx], data[idx + 1]]) as i32);
    }

    // Order-3 fixed-point predictor (FLAC-style: 3*s[n-1] - 3*s[n-2] + s[n-3]) per channel
    let ch = channels as usize;
    let mut hi_bytes = Vec::with_capacity(n_samples);
    let mut lo_bytes = Vec::with_capacity(n_samples);
    let mut extra_sign = Vec::new();
    for i in 0..n_samples {
        let pred = if i >= 3 * ch {
            3 * s[i - ch] - 3 * s[i - 2 * ch] + s[i - 3 * ch]
        } else if i >= 2 * ch {
            2 * s[i - ch] - s[i - 2 * ch]
        } else if i >= ch {
            s[i - ch]
        } else {
            0
        };
        let err = s[i] - pred;
        let zz = zigzag_i32(err);
        lo_bytes.push((zz & 0xFF) as u8);
        hi_bytes.push(((zz >> 8) & 0xFF) as u8);
        if zz >= 65536 {
            write_varint(&mut extra_sign, i as u64);
            write_varint(&mut extra_sign, (zz >> 16) as u64);
        }
    }

    let trailer = &data[off + data_len..];
    let mut out = Vec::with_capacity(data.len() + 32);
    write_varint(&mut out, off as u64);
    out.extend_from_slice(&data[..off]);
    out.push(channels as u8);
    write_varint(&mut out, n_samples as u64);
    write_varint(&mut out, extra_sign.len() as u64);
    out.extend_from_slice(&extra_sign);
    out.extend_from_slice(&hi_bytes);
    out.extend_from_slice(&lo_bytes);
    write_varint(&mut out, trailer.len() as u64);
    out.extend_from_slice(trailer);
    Some(out)
}

fn decode_wav_pcm(enc: &[u8]) -> Option<Vec<u8>> {
    let mut pos = 0usize;
    let hdr_len = read_varint(enc, &mut pos).ok()? as usize;
    if pos + hdr_len + 1 > enc.len() {
        return None;
    }
    let header = &enc[pos..pos + hdr_len];
    pos += hdr_len;
    let ch = enc[pos] as usize;
    pos += 1;
    let n_samples = read_varint(enc, &mut pos).ok()? as usize;
    let extra_len = read_varint(enc, &mut pos).ok()? as usize;
    if pos + extra_len + 2 * n_samples > enc.len() {
        return None;
    }
    let extra_slice = &enc[pos..pos + extra_len];
    pos += extra_len;
    let hi_bytes = &enc[pos..pos + n_samples];
    pos += n_samples;
    let lo_bytes = &enc[pos..pos + n_samples];
    pos += n_samples;
    let trailer_len = read_varint(enc, &mut pos).ok()? as usize;
    if pos + trailer_len > enc.len() {
        return None;
    }
    let trailer = &enc[pos..pos + trailer_len];

    let mut extra_map = std::collections::HashMap::new();
    let mut epos = 0usize;
    while epos < extra_slice.len() {
        let idx = read_varint(extra_slice, &mut epos).ok()? as usize;
        let top = read_varint(extra_slice, &mut epos).ok()? as u32;
        extra_map.insert(idx, top);
    }

    let mut s = vec![0i32; n_samples];
    for i in 0..n_samples {
        let pred = if i >= 3 * ch {
            3 * s[i - ch] - 3 * s[i - 2 * ch] + s[i - 3 * ch]
        } else if i >= 2 * ch {
            2 * s[i - ch] - s[i - 2 * ch]
        } else if i >= ch {
            s[i - ch]
        } else {
            0
        };
        let top = extra_map.get(&i).copied().unwrap_or(0);
        let zz = (top << 16) | ((hi_bytes[i] as u32) << 8) | (lo_bytes[i] as u32);
        s[i] = pred + unzigzag_i32(zz);
    }

    let mut out = Vec::with_capacity(hdr_len + n_samples * 2 + trailer_len);
    out.extend_from_slice(header);
    for &v in &s {
        out.extend_from_slice(&(v as i16).to_le_bytes());
    }
    out.extend_from_slice(trailer);
    Some(out)
}

// ============================================================================
// 3. CSV Lossless Columnar Transpose + Canonical Int Delta/ZigZag (bit-exact)
// ============================================================================
fn parse_canonical_i64(bytes: &[u8]) -> Option<i64> {
    match bytes {
        [] => None,
        b"0" => Some(0),
        [b'-', rest @ ..] => {
            if rest.is_empty() || !matches!(rest[0], b'1'..=b'9') {
                return None;
            }
            let mut acc: i64 = 0;
            for &b in rest {
                let d = b.wrapping_sub(b'0');
                if d > 9 {
                    return None;
                }
                acc = acc.checked_mul(10)?.checked_sub(d as i64)?;
            }
            Some(acc)
        }
        [first, ..] => {
            if !matches!(first, b'1'..=b'9') {
                return None;
            }
            let mut acc: i64 = 0;
            for &b in bytes {
                let d = b.wrapping_sub(b'0');
                if d > 9 {
                    return None;
                }
                acc = acc.checked_mul(10)?.checked_add(d as i64)?;
            }
            Some(acc)
        }
    }
}

#[inline(always)]
fn zigzag_i64(d: i64) -> u64 {
    ((d << 1) ^ (d >> 63)) as u64
}

#[inline(always)]
fn unzigzag_i64(z: u64) -> i64 {
    ((z >> 1) as i64) ^ (-((z & 1) as i64))
}

fn try_encode_csv_columnar(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < 512 {
        return None;
    }
    let sample = &data[..data.len().min(8192)];
    if sample.iter().any(|&b| b < 9 || (b > 13 && b < 32) || b == b'"') {
        return None;
    }
    let mut lines: Vec<(&[u8], u8)> = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < data.len() {
        if data[i] == b'\n' {
            if i > start && data[i - 1] == b'\r' {
                lines.push((&data[start..i - 1], 2));
            } else {
                lines.push((&data[start..i], 1));
            }
            start = i + 1;
        }
        i += 1;
    }
    if start < data.len() {
        lines.push((&data[start..], 0));
    }
    if lines.len() < 16 {
        return None;
    }
    let expected_cols = lines[0].0.iter().filter(|&&b| b == b',').count() + 1;
    if !(2..=64).contains(&expected_cols) {
        return None;
    }
    for (line, _) in &lines {
        if line.iter().filter(|&&b| b == b',').count() + 1 != expected_cols {
            return None;
        }
    }

    let mut raw_cols: Vec<Vec<&[u8]>> = (0..expected_cols)
        .map(|_| Vec::with_capacity(lines.len()))
        .collect();
    let mut endings = Vec::with_capacity(lines.len());
    for (line, end_code) in &lines {
        endings.push(*end_code);
        let mut c = 0usize;
        let mut s_pos = 0usize;
        for (idx, &b) in line.iter().enumerate() {
            if b == b',' {
                raw_cols[c].push(&line[s_pos..idx]);
                c += 1;
                s_pos = idx + 1;
            }
        }
        raw_cols[c].push(&line[s_pos..]);
    }

    let mut out = Vec::with_capacity(data.len() + 64);
    write_varint(&mut out, lines.len() as u64);
    write_varint(&mut out, expected_cols as u64);
    out.extend_from_slice(&endings);

    for cells in &raw_cols {
        // Check if >= 80% of cells (excluding header row 0) are canonical i64
        let int_hits = cells.iter().skip(1).filter(|&&cell| parse_canonical_i64(cell).is_some()).count();
        if int_hits * 5 >= (cells.len() - 1) * 4 {
            out.push(1); // col_kind = 1 (Delta+ZigZag i64 + sparse exceptions)
            let mut deltas = Vec::new();
            let mut exc = Vec::new();
            let mut prev = 0i64;
            let mut last_exc_row = 0usize;
            for (row, &cell) in cells.iter().enumerate() {
                if let Some(val) = parse_canonical_i64(cell) {
                    write_varint(&mut deltas, zigzag_i64(val.wrapping_sub(prev)));
                    prev = val;
                } else {
                    write_varint(&mut exc, (row - last_exc_row) as u64);
                    last_exc_row = row;
                    write_varint(&mut exc, cell.len() as u64);
                    exc.extend_from_slice(cell);
                }
            }
            write_varint(&mut out, deltas.len() as u64);
            out.extend_from_slice(&deltas);
            write_varint(&mut out, exc.len() as u64);
            out.extend_from_slice(&exc);
        } else {
            out.push(0); // col_kind = 0 (raw newline-delimited cells)
            let mut cbuf = Vec::new();
            for &cell in cells {
                cbuf.extend_from_slice(cell);
                cbuf.push(b'\n');
            }
            write_varint(&mut out, cbuf.len() as u64);
            out.extend_from_slice(&cbuf);
        }
    }
    Some(out)
}

fn decode_csv_columnar(enc: &[u8]) -> Option<Vec<u8>> {
    let mut pos = 0usize;
    let n_lines = read_varint(enc, &mut pos).ok()? as usize;
    let n_cols = read_varint(enc, &mut pos).ok()? as usize;
    if pos + n_lines > enc.len() || n_cols == 0 {
        return None;
    }
    let endings = &enc[pos..pos + n_lines];
    pos += n_lines;

    let mut col_cells: Vec<Vec<Vec<u8>>> = Vec::with_capacity(n_cols);
    for _ in 0..n_cols {
        if pos >= enc.len() {
            return None;
        }
        let kind = enc[pos];
        pos += 1;
        if kind == 1 {
            let dlen = read_varint(enc, &mut pos).ok()? as usize;
            if pos + dlen > enc.len() {
                return None;
            }
            let dslice = &enc[pos..pos + dlen];
            pos += dlen;
            let elen = read_varint(enc, &mut pos).ok()? as usize;
            if pos + elen > enc.len() {
                return None;
            }
            let eslice = &enc[pos..pos + elen];
            pos += elen;

            // Parse sparse exceptions
            let mut exc_map: std::collections::HashMap<usize, &[u8]> = std::collections::HashMap::new();
            let mut ep = 0usize;
            let mut cur_row = 0usize;
            while ep < eslice.len() {
                let rdelta = read_varint(eslice, &mut ep).ok()? as usize;
                cur_row += rdelta;
                let clen = read_varint(eslice, &mut ep).ok()? as usize;
                if ep + clen > eslice.len() {
                    return None;
                }
                exc_map.insert(cur_row, &eslice[ep..ep + clen]);
                ep += clen;
            }

            let mut dp = 0usize;
            let mut prev = 0i64;
            let mut cells = Vec::with_capacity(n_lines);
            for r in 0..n_lines {
                if let Some(&raw_cell) = exc_map.get(&r) {
                    cells.push(raw_cell.to_vec());
                } else {
                    let zz = read_varint(dslice, &mut dp).ok()?;
                    let val = prev.wrapping_add(unzigzag_i64(zz));
                    prev = val;
                    cells.push(val.to_string().into_bytes());
                }
            }
            col_cells.push(cells);
        } else {
            let clen = read_varint(enc, &mut pos).ok()? as usize;
            if pos + clen > enc.len() {
                return None;
            }
            let cdata = &enc[pos..pos + clen];
            pos += clen;
            let mut cells = Vec::with_capacity(n_lines);
            let mut start = 0usize;
            for (idx, &b) in cdata.iter().enumerate() {
                if b == b'\n' {
                    cells.push(cdata[start..idx].to_vec());
                    start = idx + 1;
                }
            }
            if cells.len() != n_lines {
                return None;
            }
            col_cells.push(cells);
        }
    }

    let mut out = Vec::with_capacity(enc.len());
    for r in 0..n_lines {
        for c in 0..n_cols {
            if c > 0 {
                out.push(b',');
            }
            out.extend_from_slice(&col_cells[c][r]);
        }
        match endings[r] {
            1 => out.push(b'\n'),
            2 => out.extend_from_slice(b"\r\n"),
            _ => {}
        }
    }
    Some(out)
}

// ============================================================================
// 4. NDJSON Lossless Columnar Transpose (key-value split with exact formatting)
// ============================================================================
fn try_encode_ndjson_columnar(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < 512 || data[0] != b'{' {
        return None;
    }
    let mut lines: Vec<(&[u8], u8)> = Vec::new();
    let mut start = 0usize;
    for (i, &b) in data.iter().enumerate() {
        if b == b'\n' {
            if i > start && data[i - 1] == b'\r' {
                lines.push((&data[start..i - 1], 2));
            } else {
                lines.push((&data[start..i], 1));
            }
            start = i + 1;
        }
    }
    if start < data.len() {
        lines.push((&data[start..], 0));
    }
    if lines.len() < 16 {
        return None;
    }

    // Parse flat JSON object lines separated by "," at top level (exact token split)
    fn split_top_fields(line: &[u8]) -> Option<Vec<&[u8]>> {
        if line.len() < 2 || line[0] != b'{' || line[line.len() - 1] != b'}' {
            return None;
        }
        let inner = &line[1..line.len() - 1];
        let mut fields = Vec::new();
        let mut in_str = false;
        let mut esc = false;
        let mut depth = 0i32;
        let mut fstart = 0usize;
        for (i, &b) in inner.iter().enumerate() {
            if in_str {
                if esc {
                    esc = false;
                } else if b == b'\\' {
                    esc = true;
                } else if b == b'"' {
                    in_str = false;
                }
            } else {
                match b {
                    b'"' => in_str = true,
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => depth -= 1,
                    b',' if depth == 0 => {
                        fields.push(&inner[fstart..i]);
                        fstart = i + 1;
                    }
                    _ => {}
                }
            }
        }
        fields.push(&inner[fstart..]);
        Some(fields)
    }

    let first_fields = split_top_fields(lines[0].0)?;
    let n_fields = first_fields.len();
    if !(2..=64).contains(&n_fields) {
        return None;
    }

    let mut cols: Vec<Vec<u8>> = (0..n_fields).map(|_| Vec::new()).collect();
    let mut endings = Vec::with_capacity(lines.len());
    for (line, end_code) in &lines {
        let fields = split_top_fields(line)?;
        if fields.len() != n_fields {
            return None;
        }
        endings.push(*end_code);
        for (c, f) in fields.iter().enumerate() {
            if f.contains(&b'\n') {
                return None;
            }
            cols[c].extend_from_slice(f);
            cols[c].push(b'\n');
        }
    }

    let mut out = Vec::with_capacity(data.len() + 64);
    write_varint(&mut out, lines.len() as u64);
    write_varint(&mut out, n_fields as u64);
    out.extend_from_slice(&endings);
    for col in &cols {
        write_varint(&mut out, col.len() as u64);
        out.extend_from_slice(col);
    }
    Some(out)
}

fn decode_ndjson_columnar(enc: &[u8]) -> Option<Vec<u8>> {
    let mut pos = 0usize;
    let n_lines = read_varint(enc, &mut pos).ok()? as usize;
    let n_cols = read_varint(enc, &mut pos).ok()? as usize;
    if pos + n_lines > enc.len() || n_cols == 0 {
        return None;
    }
    let endings = &enc[pos..pos + n_lines];
    pos += n_lines;

    let mut col_slices: Vec<Vec<&[u8]>> = Vec::with_capacity(n_cols);
    for _ in 0..n_cols {
        let clen = read_varint(enc, &mut pos).ok()? as usize;
        if pos + clen > enc.len() {
            return None;
        }
        let cdata = &enc[pos..pos + clen];
        pos += clen;
        let mut cells = Vec::with_capacity(n_lines);
        let mut start = 0usize;
        for (idx, &b) in cdata.iter().enumerate() {
            if b == b'\n' {
                cells.push(&cdata[start..idx]);
                start = idx + 1;
            }
        }
        if cells.len() != n_lines {
            return None;
        }
        col_slices.push(cells);
    }

    let mut out = Vec::with_capacity(enc.len());
    for r in 0..n_lines {
        out.push(b'{');
        for c in 0..n_cols {
            if c > 0 {
                out.push(b',');
            }
            out.extend_from_slice(col_slices[c][r]);
        }
        out.push(b'}');
        match endings[r] {
            1 => out.push(b'\n'),
            2 => out.extend_from_slice(b"\r\n"),
            _ => {}
        }
    }
    Some(out)
}

// ============================================================================
// 5. GZIP Bit-Exact Preset Fingerprint Unpack + Recursive Transform
// ============================================================================
fn gzip_header_len(data: &[u8]) -> Option<usize> {
    if data.len() < 18 || data[0] != 0x1F || data[1] != 0x8B || data[2] != 0x08 {
        return None;
    }
    let flg = data[3];
    let mut pos = 10usize;
    if (flg & 0x04) != 0 {
        if pos + 2 > data.len() {
            return None;
        }
        let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
        pos += 2 + xlen;
    }
    if (flg & 0x08) != 0 {
        while pos < data.len() && data[pos] != 0 {
            pos += 1;
        }
        pos += 1;
    }
    if (flg & 0x10) != 0 {
        while pos < data.len() && data[pos] != 0 {
            pos += 1;
        }
        pos += 1;
    }
    if (flg & 0x02) != 0 {
        pos += 2;
    }
    if pos + 8 > data.len() {
        return None;
    }
    Some(pos)
}

fn try_encode_gzip_recursive(data: &[u8]) -> Option<Vec<u8>> {
    let hdr_len = gzip_header_len(data)?;
    let orig_deflate = &data[hdr_len..data.len() - 8];

    let cfg = PreflateConfig::default();
    let (res, plain) = preflate_whole_deflate_stream(orig_deflate, &cfg).ok()?;
    if res.compressed_size != orig_deflate.len() {
        return None;
    }
    let raw = plain.text();
    if raw.is_empty() {
        return None;
    }

    // Recursively transform inner payload (e.g. NDJSON/CSV inside GZIP!)
    let (inner_tf, inner_data) = apply_best_transform_inner(raw, false);

    let mut out = Vec::with_capacity(hdr_len + res.corrections.len() + inner_data.len() + 32);
    out.push(inner_tf as u8);
    write_varint(&mut out, hdr_len as u64);
    out.extend_from_slice(&data[..hdr_len]);
    out.extend_from_slice(&data[data.len() - 8..]); // CRC32 + ISIZE
    write_varint(&mut out, res.corrections.len() as u64);
    out.extend_from_slice(&res.corrections);
    out.extend_from_slice(&inner_data);
    Some(out)
}

fn decode_gzip_recursive(enc: &[u8]) -> Option<Vec<u8>> {
    if enc.len() < 12 {
        return None;
    }
    let inner_tf = TransformId::from_u8(enc[0])?;
    let mut pos = 1usize;
    let hdr_len = read_varint(enc, &mut pos).ok()? as usize;
    if pos + hdr_len + 8 > enc.len() {
        return None;
    }
    let orig_hdr = &enc[pos..pos + hdr_len];
    pos += hdr_len;
    let orig_trailer = &enc[pos..pos + 8];
    pos += 8;
    let corr_len = read_varint(enc, &mut pos).ok()? as usize;
    if pos + corr_len > enc.len() {
        return None;
    }
    let corrections = &enc[pos..pos + corr_len];
    pos += corr_len;
    let inner_raw = invert_transform(inner_tf, &enc[pos..])?;

    let deflate_body = recreate_whole_deflate_stream(&inner_raw, corrections).ok()?;

    let mut out = Vec::with_capacity(hdr_len + deflate_body.len() + 8);
    out.extend_from_slice(orig_hdr);
    out.extend_from_slice(&deflate_body);
    out.extend_from_slice(orig_trailer);
    Some(out)
}

// ============================================================================
// 6. PNG Bit-Exact Unpack + YCoCg-R + 2D MED Spatial Prediction
// ============================================================================
fn try_encode_png_med(data: &[u8]) -> Option<Vec<u8>> {
    const SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
    if data.len() < 64 || data[0..8] != SIG {
        return None;
    }
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;

    let mut idat_concat = Vec::new();
    let mut idat_sizes: Vec<u32> = Vec::new();
    let mut non_idat_chunks: Vec<(u32, Vec<u8>)> = Vec::new(); // (order_idx, raw_chunk_bytes)
    let mut first_idat_order: Option<u32> = None;
    let mut chunk_order = 0u32;

    while pos + 12 <= data.len() {
        let len = u32::from_be_bytes(data[pos..pos + 4].try_into().ok()?) as usize;
        let ctype = &data[pos + 4..pos + 8];
        if pos + 12 + len > data.len() {
            return None;
        }
        let body = &data[pos + 8..pos + 8 + len];
        if ctype == b"IHDR" && len == 13 {
            width = u32::from_be_bytes(body[0..4].try_into().ok()?);
            height = u32::from_be_bytes(body[4..8].try_into().ok()?);
            bit_depth = body[8];
            color_type = body[9];
            interlace = body[12];
        }
        if ctype == b"IDAT" {
            if first_idat_order.is_none() {
                first_idat_order = Some(chunk_order);
            }
            idat_sizes.push(len as u32);
            idat_concat.extend_from_slice(body);
        } else {
            non_idat_chunks.push((chunk_order, data[pos..pos + 12 + len].to_vec()));
        }
        chunk_order += 1;
        pos += 12 + len;
    }

    // Only handle 8-bit RGB (color_type == 2) non-interlaced for lossless YCoCg-R + MED
    if width == 0 || height == 0 || bit_depth != 8 || color_type != 2 || interlace != 0 {
        return None;
    }
    let first_idat = first_idat_order?;
    if idat_concat.len() < 6 {
        return None;
    }
    // Check FDICT bit (bit 5 of FLG) is 0 for standard 2-byte zlib header
    if (idat_concat[1] & 0x20) != 0 {
        return None;
    }
    let zlib_hdr = [idat_concat[0], idat_concat[1]];
    let zlib_adler = &idat_concat[idat_concat.len() - 4..];
    let raw_deflate = &idat_concat[2..idat_concat.len() - 4];

    let cfg = PreflateConfig::default();
    let (pf_res, plain) = preflate_whole_deflate_stream(raw_deflate, &cfg).ok()?;
    if pf_res.compressed_size != raw_deflate.len() {
        return None;
    }
    let scanlines = plain.text();

    let stride = (width as usize) * 3;
    let expected_len = (height as usize) * (1 + stride);
    if scanlines.len() != expected_len {
        return None;
    }

    // Undo PNG scanline filters (support filter 0..4) -> raw RGB
    let h = height as usize;
    let w = width as usize;
    let mut filter_types = Vec::with_capacity(h);
    let mut rgb = vec![0u8; h * stride];
    for y in 0..h {
        let row_in = &scanlines[y * (1 + stride)..(y + 1) * (1 + stride)];
        let ftype = row_in[0];
        if ftype > 4 {
            return None;
        }
        filter_types.push(ftype);
        for x in 0..stride {
            let raw_b = row_in[1 + x];
            let a = if x >= 3 { rgb[y * stride + x - 3] } else { 0 };
            let b = if y > 0 { rgb[(y - 1) * stride + x] } else { 0 };
            let c = if x >= 3 && y > 0 { rgb[(y - 1) * stride + x - 3] } else { 0 };
            let recon = match ftype {
                0 => raw_b,
                1 => raw_b.wrapping_add(a),
                2 => raw_b.wrapping_add(b),
                3 => raw_b.wrapping_add((((a as u16) + (b as u16)) >> 1) as u8),
                4 => {
                    let pa = (b as i32 - c as i32).abs();
                    let pb = (a as i32 - c as i32).abs();
                    let pc = (a as i32 + b as i32 - 2 * c as i32).abs();
                    let pr = if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c };
                    raw_b.wrapping_add(pr)
                }
                _ => return None,
            };
            rgb[y * stride + x] = recon;
        }
    }

    // YCoCg-R + 2D MED prediction -> compact residual planes
    let n_px = w * h;
    let mut y_plane = vec![0i16; n_px];
    let mut co_plane = vec![0i16; n_px];
    let mut cg_plane = vec![0i16; n_px];
    for idx in 0..n_px {
        let (yv, cov, cgv) = rgb_to_ycocg_r(rgb[idx * 3], rgb[idx * 3 + 1], rgb[idx * 3 + 2]);
        y_plane[idx] = yv;
        co_plane[idx] = cov;
        cg_plane[idx] = cgv;
    }

    let encode_plane_med = |pl: &[i16]| -> Vec<u8> {
        let mut res = Vec::with_capacity(n_px);
        let mut hi_extra = Vec::new();
        for yy in 0..h {
            for xx in 0..w {
                let idx = yy * w + xx;
                let left = if xx > 0 { pl[idx - 1] as i32 } else { 0 };
                let up = if yy > 0 { pl[idx - w] as i32 } else { 0 };
                let ul = if xx > 0 && yy > 0 { pl[idx - w - 1] as i32 } else { 0 };
                let pred = med_predict(left, up, ul);
                let err = (pl[idx] as i32) - pred;
                let zz = zigzag_i32(err);
                if zz < 255 {
                    res.push(zz as u8);
                } else {
                    res.push(255u8);
                    write_varint(&mut hi_extra, zz as u64);
                }
            }
        }
        let mut packed = Vec::with_capacity(res.len() + hi_extra.len() + 8);
        write_varint(&mut packed, hi_extra.len() as u64);
        packed.extend_from_slice(&hi_extra);
        packed.extend_from_slice(&res);
        packed
    };

    let enc_y = encode_plane_med(&y_plane);
    let enc_co = encode_plane_med(&co_plane);
    let enc_cg = encode_plane_med(&cg_plane);

    let mut out = Vec::with_capacity(n_px * 3 + pf_res.corrections.len() + 256);
    out.extend_from_slice(&zlib_hdr);
    out.extend_from_slice(zlib_adler);
    write_varint(&mut out, pf_res.corrections.len() as u64);
    out.extend_from_slice(&pf_res.corrections);
    write_varint(&mut out, width as u64);
    write_varint(&mut out, height as u64);
    write_varint(&mut out, first_idat as u64);
    write_varint(&mut out, idat_sizes.len() as u64);
    for &sz in &idat_sizes {
        write_varint(&mut out, sz as u64);
    }
    write_varint(&mut out, non_idat_chunks.len() as u64);
    for (ord, raw_c) in &non_idat_chunks {
        write_varint(&mut out, *ord as u64);
        write_varint(&mut out, raw_c.len() as u64);
        out.extend_from_slice(raw_c);
    }
    out.extend_from_slice(&filter_types);
    write_varint(&mut out, enc_y.len() as u64);
    out.extend_from_slice(&enc_y);
    write_varint(&mut out, enc_co.len() as u64);
    out.extend_from_slice(&enc_co);
    write_varint(&mut out, enc_cg.len() as u64);
    out.extend_from_slice(&enc_cg);
    Some(out)
}

fn decode_png_med(enc: &[u8]) -> Option<Vec<u8>> {
    if enc.len() < 16 {
        return None;
    }
    let zlib_hdr = [enc[0], enc[1]];
    let zlib_adler = &enc[2..6];
    let mut pos = 6usize;
    let corr_len = read_varint(enc, &mut pos).ok()? as usize;
    if pos + corr_len > enc.len() {
        return None;
    }
    let corrections = &enc[pos..pos + corr_len];
    pos += corr_len;
    let width = read_varint(enc, &mut pos).ok()? as usize;
    let height = read_varint(enc, &mut pos).ok()? as usize;
    let first_idat = read_varint(enc, &mut pos).ok()? as u32;
    let n_idat = read_varint(enc, &mut pos).ok()? as usize;
    let mut idat_sizes = Vec::with_capacity(n_idat);
    for _ in 0..n_idat {
        idat_sizes.push(read_varint(enc, &mut pos).ok()? as usize);
    }
    let n_non_idat = read_varint(enc, &mut pos).ok()? as usize;
    let mut non_idat = Vec::with_capacity(n_non_idat);
    for _ in 0..n_non_idat {
        let ord = read_varint(enc, &mut pos).ok()? as u32;
        let clen = read_varint(enc, &mut pos).ok()? as usize;
        if pos + clen > enc.len() {
            return None;
        }
        non_idat.push((ord, &enc[pos..pos + clen]));
        pos += clen;
    }
    if pos + height > enc.len() {
        return None;
    }
    let filter_types = &enc[pos..pos + height];
    pos += height;

    let n_px = width * height;
    let decode_plane_med = |p_slice: &[u8]| -> Option<Vec<i16>> {
        let mut ppos = 0usize;
        let ex_len = read_varint(p_slice, &mut ppos).ok()? as usize;
        if ppos + ex_len + n_px > p_slice.len() {
            return None;
        }
        let ex_data = &p_slice[ppos..ppos + ex_len];
        let res = &p_slice[ppos + ex_len..ppos + ex_len + n_px];
        let mut epos = 0usize;
        let mut pl = vec![0i16; n_px];
        for yy in 0..height {
            for xx in 0..width {
                let idx = yy * width + xx;
                let left = if xx > 0 { pl[idx - 1] as i32 } else { 0 };
                let up = if yy > 0 { pl[idx - width] as i32 } else { 0 };
                let ul = if xx > 0 && yy > 0 { pl[idx - width - 1] as i32 } else { 0 };
                let pred = med_predict(left, up, ul);
                let zz = if res[idx] < 255 {
                    res[idx] as u32
                } else {
                    read_varint(ex_data, &mut epos).ok()? as u32
                };
                pl[idx] = (pred + unzigzag_i32(zz)) as i16;
            }
        }
        Some(pl)
    };

    let y_len = read_varint(enc, &mut pos).ok()? as usize;
    let y_pl = decode_plane_med(&enc[pos..pos + y_len])?;
    pos += y_len;
    let co_len = read_varint(enc, &mut pos).ok()? as usize;
    let co_pl = decode_plane_med(&enc[pos..pos + co_len])?;
    pos += co_len;
    let cg_len = read_varint(enc, &mut pos).ok()? as usize;
    let cg_pl = decode_plane_med(&enc[pos..pos + cg_len])?;

    let stride = width * 3;
    let mut rgb = vec![0u8; height * stride];
    for idx in 0..n_px {
        let (r, g, b) = ycocg_r_to_rgb(y_pl[idx], co_pl[idx], cg_pl[idx]);
        rgb[idx * 3] = r;
        rgb[idx * 3 + 1] = g;
        rgb[idx * 3 + 2] = b;
    }

    // Re-apply original PNG scanline filters
    let mut scanlines = Vec::with_capacity(height * (1 + stride));
    for y in 0..height {
        let ftype = filter_types[y];
        scanlines.push(ftype);
        for x in 0..stride {
            let cur = rgb[y * stride + x];
            let a = if x >= 3 { rgb[y * stride + x - 3] } else { 0 };
            let b = if y > 0 { rgb[(y - 1) * stride + x] } else { 0 };
            let c = if x >= 3 && y > 0 { rgb[(y - 1) * stride + x - 3] } else { 0 };
            let filt = match ftype {
                0 => cur,
                1 => cur.wrapping_sub(a),
                2 => cur.wrapping_sub(b),
                3 => cur.wrapping_sub((((a as u16) + (b as u16)) >> 1) as u8),
                4 => {
                    let pa = (b as i32 - c as i32).abs();
                    let pb = (a as i32 - c as i32).abs();
                    let pc = (a as i32 + b as i32 - 2 * c as i32).abs();
                    let pr = if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c };
                    cur.wrapping_sub(pr)
                }
                _ => return None,
            };
            scanlines.push(filt);
        }
    }

    let raw_deflate = recreate_whole_deflate_stream(&scanlines, corrections).ok()?;
    let mut idat_all = Vec::with_capacity(2 + raw_deflate.len() + 4);
    idat_all.extend_from_slice(&zlib_hdr);
    idat_all.extend_from_slice(&raw_deflate);
    idat_all.extend_from_slice(zlib_adler);

    // Reassemble exact PNG file
    let mut out = Vec::with_capacity(idat_all.len() + 256);
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut idat_written = false;
    let write_idats = |dst: &mut Vec<u8>| -> Option<()> {
        let mut off = 0usize;
        for &sz in &idat_sizes {
            if off + sz > idat_all.len() {
                return None;
            }
            let slice = &idat_all[off..off + sz];
            off += sz;
            dst.extend_from_slice(&(sz as u32).to_be_bytes());
            dst.extend_from_slice(b"IDAT");
            dst.extend_from_slice(slice);
            let mut hasher = crc32fast::Hasher::new();
            hasher.update(b"IDAT");
            hasher.update(slice);
            dst.extend_from_slice(&hasher.finalize().to_be_bytes());
        }
        Some(())
    };

    for (ord, raw_c) in non_idat {
        if !idat_written && ord > first_idat {
            write_idats(&mut out)?;
            idat_written = true;
        }
        out.extend_from_slice(raw_c);
    }
    if !idat_written {
        write_idats(&mut out)?;
    }
    Some(out)
}

// ============================================================================
// Universal Auto-Router (Zero-False-Positive)
// ============================================================================
fn apply_best_transform_inner(data: &[u8], allow_containers: bool) -> (TransformId, Vec<u8>) {
    if allow_containers {
        if let Some(enc) = try_encode_gzip_recursive(data) {
            return (TransformId::GzipRecursive, enc);
        }
        if let Some(enc) = try_encode_png_med(data) {
            return (TransformId::PngMedYCoCg, enc);
        }
    }
    if let Some(enc) = try_encode_wav_pcm(data) {
        return (TransformId::WavPcmPred, enc);
    }
    if let Some(enc) = try_encode_ndjson_columnar(data) {
        return (TransformId::NdjsonColumnar, enc);
    }
    if let Some(enc) = try_encode_csv_columnar(data) {
        return (TransformId::CsvColumnar, enc);
    }
    if let Some(enc) = try_encode_zipnn_f32(data) {
        return (TransformId::ZipNnF32, enc);
    }
    (TransformId::None, data.to_vec())
}

pub fn apply_best_transform(data: &[u8]) -> (TransformId, Vec<u8>) {
    apply_best_transform_inner(data, true)
}

pub fn invert_transform(tf: TransformId, data: &[u8]) -> Option<Vec<u8>> {
    match tf {
        TransformId::None => Some(data.to_vec()),
        TransformId::ZipNnF32 => decode_zipnn_f32(data),
        TransformId::WavPcmPred => decode_wav_pcm(data),
        TransformId::CsvColumnar => decode_csv_columnar(data),
        TransformId::NdjsonColumnar => decode_ndjson_columnar(data),
        TransformId::GzipRecursive => decode_gzip_recursive(data),
        TransformId::PngMedYCoCg => decode_png_med(data),
        TransformId::X86Bcj => Some(data.to_vec()),
    }
}
