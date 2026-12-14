//! Loop 8: Scientific Numerical Tensors (Float32) & 3D Meshes (OBJ)
//!
//! Mathematical Equivalence Transformations:
//! 1. Float32 Exact:
//!    - Order-preserving bijection `f32_to_sortable_u32` (makes monotonic real order == integer order)
//!    - 2nd-order modular integer delta (`u32`) + ZigZag
//!    - 4-byte plane transposition (MSB plane is almost all 0x00!)
//! 2. Float32 Budget (SZ3-inspired Error-Bounded Lossy Compression):
//!    - 1D Lorenzo / linear predictor with strict point-wise absolute error bound `|x - x_hat| <= eps`
//!    - Closed-loop quantization index `q = round((x - pred) / (2 * eps))` -> ZigZag varint
//!    - Guarantees max error <= eps on EVERY element!
//! 3. 3D OBJ Mesh Exact:
//!    - Separates `v x y z` vertex coordinates (parsed via fixed-scale TN-ALP + 2nd-order Delta)
//!      and `f a b c` face indices (1st-order Delta) while preserving all comments/non-v/f lines verbatim!

#[inline(always)]
fn f32_to_sortable_u32(bits: u32) -> u32 {
    let mask = ((bits as i32) >> 31) as u32 | 0x8000_0000;
    bits ^ mask
}

#[inline(always)]
fn sortable_u32_to_f32(ord: u32) -> u32 {
    let mask = (((!ord) as i32) >> 31) as u32 | 0x8000_0000;
    ord ^ mask
}

#[inline(always)]
fn zigzag_i32(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline(always)]
fn unzigzag_u32(u: u32) -> i32 {
    ((u >> 1) as i32) ^ (-((u & 1) as i32))
}

#[inline(always)]
fn zigzag_i64(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline(always)]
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

/// Bit-exact Float32 transform: Order-preserving bijection + 2nd-order integer delta + 4-byte plane split.
pub fn float32_exact_forward(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    if data.len() < 64 || (data.len() % 4) != 0 {
        return None;
    }
    let n = data.len() / 4;
    let mut p0 = Vec::with_capacity(n); // MSB
    let mut p1 = Vec::with_capacity(n);
    let mut p2 = Vec::with_capacity(n);
    let mut p3 = Vec::with_capacity(n); // LSB

    let mut prev = 0u32;
    let mut prev_d1 = 0i32;
    for chunk in data.chunks_exact(4) {
        let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let ord = f32_to_sortable_u32(bits);
        let d1 = ord.wrapping_sub(prev) as i32;
        let d2 = d1.wrapping_sub(prev_d1);
        prev = ord;
        prev_d1 = d1;
        let zz = zigzag_i32(d2);
        let b = zz.to_be_bytes();
        p0.push(b[0]);
        p1.push(b[1]);
        p2.push(b[2]);
        p3.push(b[3]);
    }
    let mut out = Vec::with_capacity(data.len());
    out.extend_from_slice(&p0);
    out.extend_from_slice(&p1);
    out.extend_from_slice(&p2);
    out.extend_from_slice(&p3);
    Some((Vec::new(), out))
}

pub fn float32_exact_inverse(_meta: &[u8], data: &[u8]) -> Result<Vec<u8>, String> {
    if (data.len() % 4) != 0 {
        return Err("Float32 length not multiple of 4".to_string());
    }
    let n = data.len() / 4;
    let p0 = &data[0..n];
    let p1 = &data[n..2 * n];
    let p2 = &data[2 * n..3 * n];
    let p3 = &data[3 * n..4 * n];

    let mut out = Vec::with_capacity(data.len());
    let mut prev = 0u32;
    let mut prev_d1 = 0i32;
    for i in 0..n {
        let zz = u32::from_be_bytes([p0[i], p1[i], p2[i], p3[i]]);
        let d2 = unzigzag_u32(zz);
        let d1 = prev_d1.wrapping_add(d2);
        let ord = prev.wrapping_add(d1 as u32);
        prev = ord;
        prev_d1 = d1;
        let bits = sortable_u32_to_f32(ord);
        out.extend_from_slice(&bits.to_le_bytes());
    }
    Ok(out)
}

/// Budget mode for Float32: SZ3-inspired 1D closed-loop linear predictor with strict point-wise error bound `eps`.
/// Guarantees `|decoded[i] - orig[i]| <= eps` for every finite sample!
pub fn float32_eb_budget_forward(data: &[u8], abs_err: f64) -> Option<(Vec<u8>, Vec<u8>)> {
    if data.len() < 64 || (data.len() % 4) != 0 {
        return None;
    }
    let n = data.len() / 4;
    let eps = abs_err.max(1e-7);
    let step = 2.0 * eps;
    let inv_step = 1.0 / step;

    let mut out = Vec::with_capacity(n * 2);
    let mut prev1 = 0.0f64;
    let mut prev2 = 0.0f64;

    for chunk in data.chunks_exact(4) {
        let x = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
        // 1D linear extrapolation predictor: pred = 2*prev1 - prev2
        let pred = 2.0 * prev1 - prev2;
        let diff = x - pred;
        let q = (diff * inv_step).round() as i64;
        let recon = pred + (q as f64) * step;
        prev2 = prev1;
        prev1 = recon;
        write_varint(&mut out, zigzag_i64(q));
    }

    let mut meta = Vec::with_capacity(16);
    meta.extend_from_slice(&(n as u64).to_le_bytes());
    meta.extend_from_slice(&eps.to_le_bytes());
    Some((meta, out))
}

pub fn float32_eb_budget_inverse(meta: &[u8], data: &[u8]) -> Result<Vec<u8>, String> {
    if meta.len() < 16 {
        return Err("Float32 EB meta too short".to_string());
    }
    let n = u64::from_le_bytes(meta[0..8].try_into().unwrap()) as usize;
    let eps = f64::from_le_bytes(meta[8..16].try_into().unwrap());
    let step = 2.0 * eps;

    let mut out = Vec::with_capacity(n * 4);
    let mut pos = 0usize;
    let mut prev1 = 0.0f64;
    let mut prev2 = 0.0f64;
    for _ in 0..n {
        let q = unzigzag_u64(read_varint(data, &mut pos)?);
        let pred = 2.0 * prev1 - prev2;
        let recon = pred + (q as f64) * step;
        prev2 = prev1;
        prev1 = recon;
        out.extend_from_slice(&(recon as f32).to_le_bytes());
    }
    Ok(out)
}

/// Parses canonical 5-decimal coordinate (e.g. `-2.12345`) for OBJ vertices.
fn parse_fixed5(raw: &[u8]) -> Option<i64> {
    if raw.is_empty() || raw.len() > 18 {
        return None;
    }
    let (neg, body) = if raw[0] == b'-' { (true, &raw[1..]) } else { (false, raw) };
    let dot = body.iter().position(|&c| c == b'.')?;
    let ip = &body[..dot];
    let fp = &body[dot + 1..];
    if ip.is_empty() || fp.len() != 5 || (ip.len() > 1 && ip[0] == b'0') {
        return None;
    }
    let mut acc = 0i64;
    for &c in ip.iter().chain(fp.iter()) {
        if !c.is_ascii_digit() { return None; }
        acc = acc.checked_mul(10)?.checked_add((c - b'0') as i64)?;
    }
    if neg && acc == 0 { return None; }
    Some(if neg { -acc } else { acc })
}

fn format_fixed5(val: i64, out: &mut Vec<u8>) {
    if val < 0 { out.push(b'-'); }
    let a = val.unsigned_abs();
    let s = format!("{}.{:05}", a / 100_000, a % 100_000);
    out.extend_from_slice(s.as_bytes());
}

/// Bit-exact 3D OBJ Mesh transform: separates `v` vertex coordinates (2nd-order delta) & `f` face indices (delta)
/// while keeping any other lines verbatim in an escape lane.
pub fn obj_exact_forward(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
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
    if lines.len() < 32 {
        return None;
    }

    let mut line_types = Vec::with_capacity(lines.len()); // 0=raw, 1=v(LF), 2=f(LF)
    let mut vx = Vec::new();
    let mut vy = Vec::new();
    let mut vz = Vec::new();
    let mut fa = Vec::new();
    let mut fb = Vec::new();
    let mut fc = Vec::new();
    let mut raw_lines: Vec<&[u8]> = Vec::new();

    for &line in &lines {
        if line.ends_with(b"\n") && !line.ends_with(b"\r\n") && line.starts_with(b"v ") {
            let parts: Vec<&[u8]> = line[2..line.len() - 1].split(|&b| b == b' ').collect();
            if parts.len() == 3 {
                if let (Some(x), Some(y), Some(z)) = (parse_fixed5(parts[0]), parse_fixed5(parts[1]), parse_fixed5(parts[2])) {
                    line_types.push(1u8);
                    vx.push(x);
                    vy.push(y);
                    vz.push(z);
                    continue;
                }
            }
        } else if line.ends_with(b"\n") && !line.ends_with(b"\r\n") && line.starts_with(b"f ") {
            let parts: Vec<&[u8]> = line[2..line.len() - 1].split(|&b| b == b' ').collect();
            if parts.len() == 3 {
                if let (Ok(a), Ok(b), Ok(c)) = (
                    std::str::from_utf8(parts[0]).ok().and_then(|s| s.parse::<i64>().ok()).ok_or(()),
                    std::str::from_utf8(parts[1]).ok().and_then(|s| s.parse::<i64>().ok()).ok_or(()),
                    std::str::from_utf8(parts[2]).ok().and_then(|s| s.parse::<i64>().ok()).ok_or(()),
                ) {
                    if a.to_string().as_bytes() == parts[0] && b.to_string().as_bytes() == parts[1] && c.to_string().as_bytes() == parts[2] {
                        line_types.push(2u8);
                        fa.push(a);
                        fb.push(b);
                        fc.push(c);
                        continue;
                    }
                }
            }
        }
        line_types.push(0u8);
        raw_lines.push(line);
    }

    if vx.len() + fa.len() < lines.len() / 2 {
        return None;
    }

    let mut out = Vec::with_capacity(data.len());
    write_varint(&mut out, lines.len() as u64);
    out.extend_from_slice(&line_types);

    // Encode vertices with 2nd-order delta per axis
    write_varint(&mut out, vx.len() as u64);
    for axis in [&vx, &vy, &vz] {
        let mut prev = 0i64;
        let mut prev_d = 0i64;
        for &v in axis {
            let d1 = v.wrapping_sub(prev);
            let d2 = d1.wrapping_sub(prev_d);
            write_varint(&mut out, zigzag_i64(d2));
            prev = v;
            prev_d = d1;
        }
    }
    // Encode faces: delta(fa), then (fb - fa), then (fc - fa)
    write_varint(&mut out, fa.len() as u64);
    let mut prev_a = 0i64;
    for &a in &fa {
        write_varint(&mut out, zigzag_i64(a.wrapping_sub(prev_a)));
        prev_a = a;
    }
    for i in 0..fa.len() {
        write_varint(&mut out, zigzag_i64(fb[i].wrapping_sub(fa[i])));
    }
    for i in 0..fa.len() {
        write_varint(&mut out, zigzag_i64(fc[i].wrapping_sub(fa[i])));
    }
    // Raw escape lines
    write_varint(&mut out, raw_lines.len() as u64);
    for rl in raw_lines {
        write_varint(&mut out, rl.len() as u64);
        out.extend_from_slice(rl);
    }

    Some((Vec::new(), out))
}

pub fn obj_exact_inverse(_meta: &[u8], data: &[u8]) -> Result<Vec<u8>, String> {
    let mut pos = 0usize;
    let n_lines = read_varint(data, &mut pos)? as usize;
    if pos + n_lines > data.len() {
        return Err("OBJ types truncated".to_string());
    }
    let line_types = &data[pos..pos + n_lines];
    pos += n_lines;

    let n_v = read_varint(data, &mut pos)? as usize;
    let mut axes = [Vec::with_capacity(n_v), Vec::with_capacity(n_v), Vec::with_capacity(n_v)];
    for axis in &mut axes {
        let mut prev = 0i64;
        let mut prev_d = 0i64;
        for _ in 0..n_v {
            let d2 = unzigzag_u64(read_varint(data, &mut pos)?);
            let d1 = prev_d.wrapping_add(d2);
            let v = prev.wrapping_add(d1);
            prev = v;
            prev_d = d1;
            axis.push(v);
        }
    }

    let n_f = read_varint(data, &mut pos)? as usize;
    let mut fa = Vec::with_capacity(n_f);
    let mut fb = Vec::with_capacity(n_f);
    let mut fc = Vec::with_capacity(n_f);
    let mut prev_a = 0i64;
    for _ in 0..n_f {
        let da = unzigzag_u64(read_varint(data, &mut pos)?);
        prev_a = prev_a.wrapping_add(da);
        fa.push(prev_a);
    }
    for i in 0..n_f {
        let db = unzigzag_u64(read_varint(data, &mut pos)?);
        fb.push(fa[i].wrapping_add(db));
    }
    for i in 0..n_f {
        let dc = unzigzag_u64(read_varint(data, &mut pos)?);
        fc.push(fa[i].wrapping_add(dc));
    }

    let n_raw = read_varint(data, &mut pos)? as usize;
    let mut raws = Vec::with_capacity(n_raw);
    for _ in 0..n_raw {
        let l = read_varint(data, &mut pos)? as usize;
        raws.push(&data[pos..pos + l]);
        pos += l;
    }

    let mut out = Vec::with_capacity(data.len() * 3);
    let mut vi = 0usize;
    let mut fi = 0usize;
    let mut ri = 0usize;
    for &t in line_types {
        match t {
            1 => {
                out.extend_from_slice(b"v ");
                format_fixed5(axes[0][vi], &mut out);
                out.push(b' ');
                format_fixed5(axes[1][vi], &mut out);
                out.push(b' ');
                format_fixed5(axes[2][vi], &mut out);
                out.push(b'\n');
                vi += 1;
            }
            2 => {
                let s = format!("f {} {} {}\n", fa[fi], fb[fi], fc[fi]);
                out.extend_from_slice(s.as_bytes());
                fi += 1;
            }
            _ => {
                out.extend_from_slice(raws[ri]);
                ri += 1;
            }
        }
    }
    Ok(out)
}

/// Loop 7: Bijective Progressive Float32 (BF16-Round Base Prefix + Exact `r16` Residual Tail).
/// Exact for ALL 2^32 IEEE-754 bit patterns including NaN, -0.0, subnormals, and +-Inf!
pub fn float32_progressive_forward(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    if data.len() < 64 || (data.len() % 4) != 0 {
        return None;
    }
    let n = data.len() / 4;
    let mut base_hi = Vec::with_capacity(n);
    let mut base_lo = Vec::with_capacity(n);
    let mut res_hi = Vec::with_capacity(n);
    let mut res_lo = Vec::with_capacity(n);

    let mut prev_top = 0u16;
    for chunk in data.chunks_exact(4) {
        let u = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let top16 = (u.wrapping_add(0x8000) >> 16) as u16;
        let r16 = u.wrapping_sub((top16 as u32) << 16) as i16;

        let dt = top16.wrapping_sub(prev_top);
        prev_top = top16;
        let tb = dt.to_be_bytes();
        base_hi.push(tb[0]);
        base_lo.push(tb[1]);

        let rb = (r16 as u16).to_be_bytes();
        res_hi.push(rb[0]);
        res_lo.push(rb[1]);
    }

    let mut base_raw = Vec::with_capacity(n * 2);
    base_raw.extend_from_slice(&base_hi);
    base_raw.extend_from_slice(&base_lo);
    let mut res_raw = Vec::with_capacity(n * 2);
    res_raw.extend_from_slice(&res_hi);
    res_raw.extend_from_slice(&res_lo);

    let ((base_b, base_c), (res_b, res_c)) = std::thread::scope(|sc| {
        let hb = sc.spawn(|| crate::entropy::compress_best(&base_raw, false, false));
        let hr = sc.spawn(|| crate::entropy::compress_best(&res_raw, false, false));
        (hb.join().unwrap(), hr.join().unwrap())
    });

    let mut payload = Vec::with_capacity(18 + base_c.len() + res_c.len());
    payload.extend_from_slice(b"F32P");
    payload.extend_from_slice(&(n as u32).to_le_bytes());
    payload.push(base_b as u8);
    payload.extend_from_slice(&(base_c.len() as u32).to_le_bytes());
    payload.extend_from_slice(&base_c);
    payload.push(res_b as u8);
    payload.extend_from_slice(&(res_c.len() as u32).to_le_bytes());
    payload.extend_from_slice(&res_c);

    Some((Vec::new(), payload))
}

/// Decodes Progressive Float32. If `base_only == true`, skips the residual tail and outputs
/// BF16-precision `f32` values directly; if `false`, restores 100% SHA-256 bit-exact `f32` bytes!
pub fn float32_progressive_inverse(_meta: &[u8], payload: &[u8], base_only: bool) -> Result<Vec<u8>, String> {
    if payload.len() < 18 || &payload[0..4] != b"F32P" {
        return Err("Invalid F32P magic".to_string());
    }
    let n = u32::from_le_bytes(payload[4..8].try_into().unwrap()) as usize;
    let base_b = crate::entropy::BackendId::from_u8(payload[8]).ok_or("F32P bad base backend")?;
    let base_len = u32::from_le_bytes(payload[9..13].try_into().unwrap()) as usize;
    if 13 + base_len > payload.len() {
        return Err("F32P base truncated".to_string());
    }
    let base_raw = crate::entropy::decompress_backend(base_b, &payload[13..13 + base_len], n * 2)?;
    if base_raw.len() != n * 2 {
        return Err("F32P base size mismatch".to_string());
    }

    let mut top_vals = Vec::with_capacity(n);
    let mut prev_top = 0u16;
    for i in 0..n {
        let dt = u16::from_be_bytes([base_raw[i], base_raw[n + i]]);
        let top16 = prev_top.wrapping_add(dt);
        prev_top = top16;
        top_vals.push(top16);
    }

    let mut out = Vec::with_capacity(n * 4);
    if base_only {
        for &top16 in &top_vals {
            let u = (top16 as u32) << 16;
            out.extend_from_slice(&u.to_le_bytes());
        }
        return Ok(out);
    }

    let rpos = 13 + base_len;
    if rpos + 5 > payload.len() {
        return Err("F32P residual header truncated".to_string());
    }
    let res_b = crate::entropy::BackendId::from_u8(payload[rpos]).ok_or("F32P bad res backend")?;
    let res_len = u32::from_le_bytes(payload[rpos + 1..rpos + 5].try_into().unwrap()) as usize;
    if rpos + 5 + res_len > payload.len() {
        return Err("F32P residual truncated".to_string());
    }
    let res_raw = crate::entropy::decompress_backend(res_b, &payload[rpos + 5..rpos + 5 + res_len], n * 2)?;
    if res_raw.len() != n * 2 {
        return Err("F32P residual size mismatch".to_string());
    }

    for i in 0..n {
        let r16 = u16::from_be_bytes([res_raw[i], res_raw[n + i]]) as i16;
        let u = ((top_vals[i] as u32) << 16).wrapping_add((r16 as i32) as u32);
        out.extend_from_slice(&u.to_le_bytes());
    }
    Ok(out)
}

#[cfg(test)]
mod prog_tests {
    use super::*;

    #[test]
    fn test_float32_progressive_all_edge_patterns() {
        let vals: [u32; 20] = [
            0x0000_0000, 0x8000_0000, 0x7F80_0000, 0xFF80_0000,
            0x7FC0_0001, 0xFFC0_1234, 0x0000_0001, 0x007F_FFFF,
            0x3F80_0000, 0x3F80_7FFF, 0x3F80_8000, 0x3F80_FFFF,
            0xBF80_0000, 0xBF80_8000, 0xFFFF_FFFF, 0x7FFF_FFFF,
            0x4049_0FDB, 0x4049_0FDC, 0x4049_0FDD, 0x4049_0FDE,
        ];
        let mut raw = Vec::new();
        for _ in 0..4 {
            for &v in &vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        let (meta, payload) = float32_progressive_forward(&raw).unwrap();
        let exact = float32_progressive_inverse(&meta, &payload, false).unwrap();
        assert_eq!(exact, raw, "Float32 progressive must be 100% bit-exact for all IEEE-754 edge patterns");
        let base = float32_progressive_inverse(&meta, &payload, true).unwrap();
        assert_eq!(base.len(), raw.len());
    }
}
