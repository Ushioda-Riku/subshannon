//! Pure-Rust O(N) SA-IS Burrows-Wheeler Transform (BWT) + MTF + Context-Adaptive Range Coder
//! Inspired by bzip3 / libbsc with zero external dependencies and 100% bit-exact invertibility.

use crate::rangecoder::{BinModel, RangeDecoder, RangeEncoder};

/// O(N) SA-IS suffix array construction over integer alphabet `s` with values in `0..alphabet_size`.
/// `s` must end with a unique sentinel `0` (strictly smaller than all other symbols).
fn sais(s: &[u32], alphabet_size: usize) -> Vec<usize> {
    let n = s.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }
    if n == 2 {
        return if s[0] < s[1] { vec![0, 1] } else { vec![1, 0] };
    }

    // 1. Classify suffixes as S-type (true) or L-type (false)
    let mut is_s = vec![false; n];
    is_s[n - 1] = true;
    for i in (0..n - 1).rev() {
        is_s[i] = if s[i] < s[i + 1] {
            true
        } else if s[i] > s[i + 1] {
            false
        } else {
            is_s[i + 1]
        };
    }
    let is_lms = |i: usize| -> bool { i > 0 && is_s[i] && !is_s[i - 1] };

    // 2. Bucket sizes
    let mut bkt_cnt = vec![0usize; alphabet_size];
    for &c in s {
        bkt_cnt[c as usize] += 1;
    }
    let mut bkt_head = vec![0usize; alphabet_size];
    let mut bkt_tail = vec![0usize; alphabet_size];
    let mut sum = 0usize;
    for i in 0..alphabet_size {
        bkt_head[i] = sum;
        sum += bkt_cnt[i];
        bkt_tail[i] = sum;
    }

    let induce = |sa: &mut [usize]| {
        // Induce L-type suffixes from left to right
        let mut head = bkt_head.clone();
        for i in 0..n {
            let p = sa[i];
            if p != usize::MAX && p > 0 && !is_s[p - 1] {
                let c = s[p - 1] as usize;
                sa[head[c]] = p - 1;
                head[c] += 1;
            }
        }
        // Induce S-type suffixes from right to left
        let mut tail = bkt_tail.clone();
        for i in (0..n).rev() {
            let p = sa[i];
            if p != usize::MAX && p > 0 && is_s[p - 1] {
                let c = s[p - 1] as usize;
                tail[c] -= 1;
                sa[tail[c]] = p - 1;
            }
        }
    };

    // 3. Place LMS suffixes at the end of their buckets and induce
    let mut sa = vec![usize::MAX; n];
    let mut tail = bkt_tail.clone();
    for i in 1..n {
        if is_lms(i) {
            let c = s[i] as usize;
            tail[c] -= 1;
            sa[tail[c]] = i;
        }
    }
    induce(&mut sa);

    // 4. Compact sorted LMS suffixes and assign names
    let mut lms_sorted = Vec::new();
    for &p in &sa {
        if is_lms(p) {
            lms_sorted.push(p);
        }
    }
    let m = lms_sorted.len();
    let mut lms_names = vec![u32::MAX; n];
    let mut cur_name = 0u32;
    lms_names[lms_sorted[0]] = 0;
    for k in 1..m {
        let prev = lms_sorted[k - 1];
        let curr = lms_sorted[k];
        let mut diff = false;
        for d in 0..n {
            if s[prev + d] != s[curr + d] || is_s[prev + d] != is_s[curr + d] {
                diff = true;
                break;
            }
            if d > 0 && (is_lms(prev + d) || is_lms(curr + d)) {
                break;
            }
        }
        if diff {
            cur_name += 1;
        }
        lms_names[curr] = cur_name;
    }

    let mut lms_pos = Vec::with_capacity(m);
    let mut s1 = Vec::with_capacity(m);
    for i in 0..n {
        if lms_names[i] != u32::MAX {
            lms_pos.push(i);
            s1.push(lms_names[i]);
        }
    }

    // 5. Recursively sort reduced string if names are not all unique
    let sa1 = if (cur_name as usize + 1) < m {
        sais(&s1, cur_name as usize + 1)
    } else {
        let mut v = vec![0usize; m];
        for (idx, &name) in s1.iter().enumerate() {
            v[name as usize] = idx;
        }
        v
    };

    // 6. Place LMS suffixes in final exact order and induce final SA
    sa.fill(usize::MAX);
    let mut tail = bkt_tail.clone();
    for k in (0..m).rev() {
        let p = lms_pos[sa1[k]];
        let c = s[p] as usize;
        tail[c] -= 1;
        sa[tail[c]] = p;
    }
    induce(&mut sa);
    sa
}

/// Forward BWT using O(N) SA-IS. Returns `(bwt_bytes, primary_index)`.
pub fn bwt_forward(input: &[u8]) -> (Vec<u8>, u32) {
    let n = input.len();
    if n == 0 {
        return (Vec::new(), 0);
    }
    // Shift bytes by +1 and append unique sentinel 0 at the end
    let mut s = Vec::with_capacity(n + 1);
    for &b in input {
        s.push(b as u32 + 1);
    }
    s.push(0);
    let sa = sais(&s, 257);
    let mut out = Vec::with_capacity(n);
    let mut primary = 0u32;
    // sa has length n+1; sa[k] == 0 is the only row whose preceding char is the sentinel (omitted from out)
    for (k, &p) in sa.iter().enumerate() {
        if p == 0 {
            primary = k as u32;
        } else {
            out.push(input[p - 1]);
        }
    }
    (out, primary)
}

/// Inverse BWT via O(N) LF-mapping.
pub fn bwt_inverse(bwt: &[u8], primary: u32) -> Result<Vec<u8>, String> {
    let n = bwt.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let p_idx = primary as usize;
    if p_idx > n {
        return Err("BWT primary index out of bounds".to_string());
    }
    let mut counts = [0usize; 256];
    for &b in bwt {
        counts[b as usize] += 1;
    }
    // Row 0 is the sentinel suffix; real byte buckets start at row 1
    let mut starts = [0usize; 256];
    let mut sum = 1usize;
    for c in 0..256 {
        starts[c] = sum;
        sum += counts[c];
    }
    let mut lf = vec![0u32; n + 1];
    let mut next_pos = starts;
    for k in 0..=n {
        if k == p_idx {
            lf[k] = 0;
        } else {
            let bi = if k < p_idx { k } else { k - 1 };
            let c = bwt[bi] as usize;
            lf[k] = next_pos[c] as u32;
            next_pos[c] += 1;
        }
    }
    let mut out = vec![0u8; n];
    let mut idx = 0usize; // start at row 0 (sa[0] == n, whose preceding char is input[n-1])
    for i in (0..n).rev() {
        let bi = if idx < p_idx { idx } else { idx - 1 };
        out[i] = bwt[bi];
        idx = lf[idx] as usize;
    }
    Ok(out)
}

/// Binary-tree adaptive byte model for MTF+RLE-0/1 BWT stream.
struct MtfByteModel {
    zero_run_m: [BinModel; 8],
    top_m: [[BinModel; 16]; 8], // fast binary tree for MTF ranks 1..15 conditioned on prev rank bucket
    high_m: [[BinModel; 256]; 4], // binary tree for MTF ranks 16..255
}

impl MtfByteModel {
    fn new() -> Self {
        Self {
            zero_run_m: [BinModel::new(); 8],
            top_m: [[BinModel::new(); 16]; 8],
            high_m: [[BinModel::new(); 256]; 4],
        }
    }

    #[inline(always)]
    fn encode_rank(&mut self, enc: &mut RangeEncoder, rank: u8, zrun_ctx: usize, prev_ctx: usize) {
        if rank == 0 {
            enc.encode_model(0, &mut self.zero_run_m[zrun_ctx.min(7)]);
            return;
        }
        enc.encode_model(1, &mut self.zero_run_m[zrun_ctx.min(7)]);
        let pc = prev_ctx.min(7);
        if rank < 16 {
            enc.encode_model(0, &mut self.top_m[pc][0]);
            let r = rank - 1; // 0..14
            let mut node = 1usize;
            for sh in (0..4).rev() {
                let bit = (r >> sh) & 1;
                enc.encode_model(bit, &mut self.top_m[pc][node]);
                node = (node << 1) | (bit as usize);
            }
        } else {
            enc.encode_model(1, &mut self.top_m[pc][0]);
            let hc = prev_ctx.min(3);
            let mut node = 1usize;
            for sh in (0..8).rev() {
                let bit = (rank >> sh) & 1;
                enc.encode_model(bit, &mut self.high_m[hc][node]);
                node = (node << 1) | (bit as usize);
            }
        }
    }

    #[inline(always)]
    fn decode_rank(&mut self, dec: &mut RangeDecoder, zrun_ctx: usize, prev_ctx: usize) -> u8 {
        if dec.decode_model(&mut self.zero_run_m[zrun_ctx.min(7)]) == 0 {
            return 0;
        }
        let pc = prev_ctx.min(7);
        if dec.decode_model(&mut self.top_m[pc][0]) == 0 {
            let mut node = 1usize;
            for _ in 0..4 {
                let bit = dec.decode_model(&mut self.top_m[pc][node]);
                node = (node << 1) | (bit as usize);
            }
            (node - 16) as u8 + 1
        } else {
            let hc = prev_ctx.min(3);
            let mut node = 1usize;
            for _ in 0..8 {
                let bit = dec.decode_model(&mut self.high_m[hc][node]);
                node = (node << 1) | (bit as usize);
            }
            (node - 256) as u8
        }
    }
}

/// Compress arbitrary bytes with Pure-Rust BWT (SA-IS) + MTF + Context-Adaptive Range Coder.
pub fn bwt_cm_compress(input: &[u8]) -> Vec<u8> {
    let n = input.len();
    let (bwt, primary) = bwt_forward(input);
    let mut mtf_table = [0u8; 256];
    for i in 0..256 {
        mtf_table[i] = i as u8;
    }
    let mut enc = RangeEncoder::new(n / 2 + 64);
    let mut mdl = MtfByteModel::new();
    let mut zrun = 0usize;
    let mut prev_rank = 0u8;

    for &b in &bwt {
        let pos = mtf_table.iter().position(|&x| x == b).unwrap();
        if pos > 0 {
            mtf_table.copy_within(0..pos, 1);
            mtf_table[0] = b;
        }
        let rank = pos as u8;
        let zctx = if zrun == 0 { 0 } else if zrun == 1 { 1 } else if zrun < 4 { 2 } else if zrun < 8 { 3 } else if zrun < 16 { 4 } else if zrun < 32 { 5 } else if zrun < 64 { 6 } else { 7 };
        let pctx = if prev_rank == 0 { 0 } else if prev_rank == 1 { 1 } else if prev_rank == 2 { 2 } else if prev_rank < 5 { 3 } else if prev_rank < 9 { 4 } else if prev_rank < 16 { 5 } else if prev_rank < 64 { 6 } else { 7 };
        mdl.encode_rank(&mut enc, rank, zctx, pctx);
        if rank == 0 {
            zrun = zrun.saturating_add(1);
        } else {
            zrun = 0;
        }
        prev_rank = rank;
    }

    let body = enc.finish();
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&primary.to_le_bytes());
    out.extend_from_slice(&body);
    out
}

pub fn bwt_cm_decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() < 8 {
        return Err("BWT-CM payload too short".to_string());
    }
    let n = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    let primary = u32::from_le_bytes(data[4..8].try_into().unwrap());
    let mut dec = RangeDecoder::new(&data[8..]);
    let mut mdl = MtfByteModel::new();
    let mut mtf_table = [0u8; 256];
    for i in 0..256 {
        mtf_table[i] = i as u8;
    }
    let mut bwt = Vec::with_capacity(n);
    let mut zrun = 0usize;
    let mut prev_rank = 0u8;

    for _ in 0..n {
        let zctx = if zrun == 0 { 0 } else if zrun == 1 { 1 } else if zrun < 4 { 2 } else if zrun < 8 { 3 } else if zrun < 16 { 4 } else if zrun < 32 { 5 } else if zrun < 64 { 6 } else { 7 };
        let pctx = if prev_rank == 0 { 0 } else if prev_rank == 1 { 1 } else if prev_rank == 2 { 2 } else if prev_rank < 5 { 3 } else if prev_rank < 9 { 4 } else if prev_rank < 16 { 5 } else if prev_rank < 64 { 6 } else { 7 };
        let rank = mdl.decode_rank(&mut dec, zctx, pctx);
        let pos = rank as usize;
        let b = mtf_table[pos];
        if pos > 0 {
            mtf_table.copy_within(0..pos, 1);
            mtf_table[0] = b;
        }
        bwt.push(b);
        if rank == 0 {
            zrun = zrun.saturating_add(1);
        } else {
            zrun = 0;
        }
        prev_rank = rank;
    }
    bwt_inverse(&bwt, primary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sais_bwt_cm_roundtrip() {
        let samples: &[&[u8]] = &[
            b"banana",
            b"mississippi",
            b"{\"messages\":[{\"role\":\"user\",\"content\":\"hello world hello world\"}]}\n",
            "こんにちは世界、これは日本語のBWT圧縮テストです。繰り返すテキスト、繰り返すテキスト。".as_bytes(),
        ];
        for &s in samples {
            let c = bwt_cm_compress(s);
            let d = bwt_cm_decompress(&c).unwrap();
            assert_eq!(d.as_slice(), s);
        }
    }
}
