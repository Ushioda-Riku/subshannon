/// Pure Rust BWT (Burrows-Wheeler Transform) + MTF (Move-To-Front) + RLE0 (Bijective RUNA/RUNB)
/// 100% bit-exact reversible, zero unsafe code, fast O(N log N) suffix doubling for blocks up to 512KB.

use crate::format::{read_varint, write_varint};

pub fn bwt_forward(input: &[u8]) -> (Vec<u8>, u32) {
    let n = input.len();
    if n == 0 {
        return (Vec::new(), 0);
    }
    if n == 1 {
        return (input.to_vec(), 0);
    }

    // Prefix-doubling suffix array on circular string (clean, deterministic, fast for <= 512KB)
    let mut sa: Vec<usize> = (0..n).collect();
    let mut rank: Vec<i32> = input.iter().map(|&b| b as i32).collect();
    let mut tmp: Vec<i32> = vec![0; n];
    let mut cnt = vec![0usize; n.max(256) + 1];
    let mut sa_tmp = vec![0usize; n];

    // Initial counting sort by first byte
    for &b in input {
        cnt[b as usize] += 1;
    }
    let mut sum = 0usize;
    for c in cnt.iter_mut().take(256) {
        let t = *c;
        *c = sum;
        sum += t;
    }
    for i in 0..n {
        let b = input[i] as usize;
        sa[cnt[b]] = i;
        cnt[b] += 1;
    }

    // Re-rank
    tmp[sa[0]] = 0;
    let mut classes = 1usize;
    for i in 1..n {
        if input[sa[i]] != input[sa[i - 1]] {
            classes += 1;
        }
        tmp[sa[i]] = (classes - 1) as i32;
    }
    rank.copy_from_slice(&tmp);

    let mut k = 1usize;
    while k < n && classes < n {
        // Sort by second half (i + k) % n using existing SA order
        for i in 0..n {
            let mut p = sa[i];
            if p >= k {
                p -= k;
            } else {
                p = p + n - k;
            }
            sa_tmp[i] = p;
        }

        // Radix pass on first half rank[p]
        for c in cnt.iter_mut().take(classes) {
            *c = 0;
        }
        for &p in &sa_tmp {
            cnt[rank[p] as usize] += 1;
        }
        let mut s = 0usize;
        for c in cnt.iter_mut().take(classes) {
            let t = *c;
            *c = s;
            s += t;
        }
        for &p in &sa_tmp {
            let r = rank[p] as usize;
            sa[cnt[r]] = p;
            cnt[r] += 1;
        }

        tmp[sa[0]] = 0;
        classes = 1;
        for i in 1..n {
            let cur = sa[i];
            let prev = sa[i - 1];
            let cur2 = if cur + k < n { cur + k } else { cur + k - n };
            let prev2 = if prev + k < n { prev + k } else { prev + k - n };
            if rank[cur] != rank[prev] || rank[cur2] != rank[prev2] {
                classes += 1;
            }
            tmp[cur] = (classes - 1) as i32;
        }
        rank.copy_from_slice(&tmp);
        k <<= 1;
    }

    let mut last_col = Vec::with_capacity(n);
    let mut primary = 0u32;
    for (idx, &p) in sa.iter().enumerate() {
        if p == 0 {
            primary = idx as u32;
            last_col.push(input[n - 1]);
        } else {
            last_col.push(input[p - 1]);
        }
    }
    (last_col, primary)
}

pub fn bwt_inverse(last_col: &[u8], primary: u32) -> Option<Vec<u8>> {
    let n = last_col.len();
    if n == 0 {
        return Some(Vec::new());
    }
    let primary = primary as usize;
    if primary >= n {
        return None;
    }
    let mut counts = [0usize; 256];
    for &b in last_col {
        counts[b as usize] += 1;
    }
    let mut starts = [0usize; 256];
    let mut sum = 0usize;
    for i in 0..256 {
        starts[i] = sum;
        sum += counts[i];
    }
    let mut lf = vec![0usize; n];
    let mut cur = starts;
    for (i, &b) in last_col.iter().enumerate() {
        lf[i] = cur[b as usize];
        cur[b as usize] += 1;
    }

    let mut out = vec![0u8; n];
    let mut idx = primary;
    for i in (0..n).rev() {
        out[i] = last_col[idx];
        idx = lf[idx];
    }
    Some(out)
}

/// MTF + Zero-Run Encoding (bijective base-2 for zero runs using symbols 0 and 1, shifting non-zeros by +1)
/// Output alphabet stays in 0..=255 by escaping 255 -> [255, 0] and 254 -> [255, 1] when needed.
pub fn mtf_encode(input: &[u8]) -> Vec<u8> {
    let mut table = [0u8; 256];
    for i in 0..256 {
        table[i] = i as u8;
    }
    let mut out = Vec::with_capacity(input.len());
    for &b in input {
        let mut pos = 0usize;
        while table[pos] != b {
            pos += 1;
        }
        out.push(pos as u8);
        if pos > 0 {
            table.copy_within(0..pos, 1);
            table[0] = b;
        }
    }
    out
}

pub fn mtf_decode(input: &[u8]) -> Vec<u8> {
    let mut table = [0u8; 256];
    for i in 0..256 {
        table[i] = i as u8;
    }
    let mut out = Vec::with_capacity(input.len());
    for &p in input {
        let pos = p as usize;
        let b = table[pos];
        out.push(b);
        if pos > 0 {
            table.copy_within(0..pos, 1);
            table[0] = b;
        }
    }
    out
}

/// Bijective zero-run encoding (RLE0) on MTF output:
/// Runs of 0 are encoded using symbols 0 (RUNA) and 1 (RUNB) in bijective base-2;
/// non-zero MTF values v in 1..=253 are shifted to v+1 (2..=254);
/// v=254 -> [255, 0], v=255 -> [255, 1]. 100% bit-exact over full byte alphabet 0..=255.
pub fn rle0_encode(mtf: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(mtf.len());
    let mut zeros = 0usize;
    let flush_zeros = |z: &mut usize, dst: &mut Vec<u8>| {
        let mut n = *z;
        while n > 0 {
            if (n & 1) == 1 {
                dst.push(0); // RUNA
                n = (n - 1) >> 1;
            } else {
                dst.push(1); // RUNB
                n = (n - 2) >> 1;
            }
        }
        *z = 0;
    };
    for &v in mtf {
        if v == 0 {
            zeros += 1;
        } else {
            flush_zeros(&mut zeros, &mut out);
            if v <= 253 {
                out.push(v + 1);
            } else {
                out.push(255);
                out.push(v - 254);
            }
        }
    }
    flush_zeros(&mut zeros, &mut out);
    out
}

pub fn rle0_decode(enc: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(enc.len());
    let mut i = 0usize;
    while i < enc.len() {
        let b = enc[i];
        if b <= 1 {
            let mut run = 0usize;
            let mut power = 1usize;
            while i < enc.len() && enc[i] <= 1 {
                run += (if enc[i] == 0 { 1 } else { 2 }) * power;
                power <<= 1;
                i += 1;
            }
            out.resize(out.len() + run, 0u8);
        } else if b <= 254 {
            out.push(b - 1);
            i += 1;
        } else {
            i += 1;
            if i >= enc.len() {
                return None;
            }
            out.push(254u8.checked_add(enc[i])?);
            i += 1;
        }
    }
    Some(out)
}

pub fn bwt_mtf_encode(input: &[u8]) -> Vec<u8> {
    let (bwt, primary) = bwt_forward(input);
    let mtf = mtf_encode(&bwt);
    let rle = rle0_encode(&mtf);
    let mut out = Vec::with_capacity(rle.len() + 8);
    write_varint(&mut out, primary as u64);
    out.extend_from_slice(&rle);
    out
}

pub fn bwt_mtf_decode(enc: &[u8]) -> Option<Vec<u8>> {
    let mut pos = 0usize;
    let primary = read_varint(enc, &mut pos).ok()? as u32;
    let mtf = rle0_decode(&enc[pos..])?;
    let bwt = mtf_decode(&mtf);
    bwt_inverse(&bwt, primary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_bwt_mtf() {
        let s = b"banana_bandana_cabana_12345_banana_bandana!";
        let enc = bwt_mtf_encode(s);
        let dec = bwt_mtf_decode(&enc).unwrap();
        assert_eq!(dec.as_slice(), s);
    }
}
