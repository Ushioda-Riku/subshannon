use crate::range_coder::{BinaryDecoder, BinaryEncoder};

/// Next-Generation Fixed-Point Adaptive Context Mixer v2 (PAQ8PX / CMIX inspired).
/// Features:
/// - 100% deterministic integer arithmetic (zero floating-point in hot loop)
/// - 22-bit adaptive StateMap with reciprocal count table (fast cold-start + long-term precision)
/// - 9 diverse models: Order 0, 1, 2, 3, 4, 6, Sparse(b2,b4), Word-hash, MatchModel
/// - Multi-context Logistic Mixer + 33-bin SSE/APM linear-interpolated post-calibration.

struct LookupTables {
    stretch_tab: [i16; 4096],
    squash_tab: [u16; 4096],
    dt: [i32; 1024],
}

impl LookupTables {
    fn new() -> Self {
        let mut stretch_tab = [0i16; 4096];
        for i in 0..4096 {
            let pf = (i.clamp(1, 4095) as f64) / 4096.0;
            stretch_tab[i] = ((pf / (1.0 - pf)).ln() * 256.0).round().clamp(-2047.0, 2047.0) as i16;
        }
        let mut squash_tab = [2048u16; 4096];
        for i in 0..4096 {
            let xf = ((i as i32) - 2048) as f64 / 256.0;
            let p = 1.0 / (1.0 + (-xf).exp());
            squash_tab[i] = (p * 4096.0).round().clamp(1.0, 4095.0) as u16;
        }
        let mut dt = [0i32; 1024];
        for n in 0..1024 {
            dt[n] = (16384 / (n as i32 + 3)).max(1);
        }
        Self {
            stretch_tab,
            squash_tab,
            dt,
        }
    }

    #[inline(always)]
    fn st(&self, p: u16) -> i16 {
        self.stretch_tab[p.clamp(1, 4095) as usize]
    }

    #[inline(always)]
    fn sq(&self, x: i32) -> u16 {
        self.squash_tab[(x.clamp(-2047, 2047) + 2048) as usize]
    }
}

/// 22-bit probability + 10-bit count packed StateMap entry
struct AdaptiveTable {
    entries: Vec<u32>,
    mask: usize,
    limit: u32,
}

impl AdaptiveTable {
    fn new(bits: u32, limit: u32) -> Self {
        let size = 1usize << bits;
        Self {
            entries: vec![1u32 << 31; size],
            mask: size - 1,
            limit: limit.min(1023),
        }
    }

    #[inline(always)]
    fn get(&self, idx: usize) -> u16 {
        let p12 = (self.entries[idx & self.mask] >> 20) as u16;
        p12.clamp(1, 4095)
    }

    #[inline(always)]
    fn update(&mut self, idx: usize, bit: u8, dt: &[i32; 1024]) {
        let slot = &mut self.entries[idx & self.mask];
        let entry = *slot;
        let n = (entry & 1023).min(self.limit);
        let next_n = (n + 1).min(self.limit);
        let p22 = (entry >> 10) as i32;
        let target = -(bit as i32) & ((1i32 << 22) - 1);
        let err = (target - p22) >> 3;
        let delta = ((err as i64 * dt[next_n as usize] as i64) >> 11) as i32;
        let new_p22 = (p22 + delta).clamp(1, (1i32 << 22) - 1) as u32;
        *slot = (new_p22 << 10) | next_n;
    }
}

/// 33-bin SSE / Adaptive Probability Map with linear interpolation
struct ApmSse {
    table: Vec<[u32; 33]>,
    rate_shift: u32,
}

impl ApmSse {
    fn new(num_ctx: usize, rate_shift: u32, squash_tab: &[u16; 4096]) -> Self {
        let mut init_row = [0u32; 33];
        for j in 0..33 {
            let idx = (j * 128).min(4095);
            init_row[j] = (squash_tab[idx] as u32) << 12;
        }
        Self {
            table: vec![init_row; num_ctx],
            rate_shift,
        }
    }

    #[inline(always)]
    fn predict(&self, ctx: usize, logit: i32) -> (u16, usize, u32) {
        let x = (logit + 2048).clamp(0, 4095) as usize;
        let bin = x >> 7;
        let w = (x & 127) as u32;
        let row = &self.table[ctx];
        let p0 = row[bin] >> 12;
        let p1 = row[bin + 1] >> 12;
        let interp = (p0 * (128 - w) + p1 * w) >> 7;
        ((interp as u16).clamp(1, 4095), bin, w)
    }

    #[inline(always)]
    fn update(&mut self, ctx: usize, bin: usize, w: u32, bit: u8) {
        let target = if bit != 0 { (1i64 << 24) - 1 } else { 0 };
        let row = &mut self.table[ctx];
        let w0 = (128 - w) as i64;
        let w1 = w as i64;
        let cur0 = row[bin] as i64;
        let d0 = ((target - cur0) * w0) >> (self.rate_shift + 7);
        row[bin] = (cur0 + d0).clamp(1, (1i64 << 24) - 1) as u32;
        let cur1 = row[bin + 1] as i64;
        let d1 = ((target - cur1) * w1) >> (self.rate_shift + 7);
        row[bin + 1] = (cur1 + d1).clamp(1, (1i64 << 24) - 1) as u32;
    }
}

struct MatchModel {
    buf: Vec<u8>,
    hash4: Vec<u32>,
    hash8: Vec<u32>,
    mask: usize,
    match_pos: usize,
    match_len: usize,
}

impl MatchModel {
    fn new() -> Self {
        let size = 1usize << 17;
        Self {
            buf: Vec::with_capacity(65536),
            hash4: vec![0u32; size],
            hash8: vec![0u32; size],
            mask: size - 1,
            match_pos: 0,
            match_len: 0,
        }
    }

    #[inline(always)]
    fn predict(&self, c0: u32, bit_pos: u8) -> u16 {
        if self.match_len == 0 || self.match_pos >= self.buf.len() {
            return 2048;
        }
        let expected_byte = self.buf[self.match_pos];
        let shift = 7 - bit_pos;
        let mask_prefix = !((1u32 << (shift + 1)) - 1);
        let cur_partial = (c0 << (shift + 1)) & 0xFF;
        if ((expected_byte as u32) & mask_prefix) != (cur_partial & mask_prefix) {
            return 2048;
        }
        let pred_bit = (expected_byte >> shift) & 1;
        // Sharper confidence curve for long matches
        let conf = if self.match_len >= 16 {
            2020u16
        } else {
            ((self.match_len * 180).min(2000)) as u16
        };
        if pred_bit != 0 {
            2048 + conf
        } else {
            2048 - conf
        }
    }

    #[inline]
    fn update_byte(&mut self, byte: u8) {
        let pos = self.buf.len();
        if self.match_len > 0 && self.match_pos < pos {
            if self.buf[self.match_pos] == byte {
                self.match_pos += 1;
                self.match_len = (self.match_len + 1).min(512);
            } else {
                self.match_len = 0;
            }
        }
        self.buf.push(byte);
        let len = self.buf.len();
        if len >= 8 {
            let mut h8 = 0usize;
            for k in (len - 8)..len {
                h8 = h8.wrapping_mul(131).wrapping_add(self.buf[k] as usize);
            }
            let idx8 = h8 & self.mask;
            let prev8 = self.hash8[idx8] as usize;
            self.hash8[idx8] = len as u32;
            if self.match_len == 0 && prev8 >= 8 && prev8 < len {
                if self.buf[prev8 - 8..prev8] == self.buf[len - 8..len] {
                    self.match_pos = prev8;
                    self.match_len = 8;
                }
            }
        }
        if len >= 4 {
            let h4 = ((self.buf[len - 4] as usize) * 31
                ^ (self.buf[len - 3] as usize) * 131
                ^ (self.buf[len - 2] as usize) * 1313
                ^ (self.buf[len - 1] as usize) * 13131)
                & self.mask;
            let prev4 = self.hash4[h4] as usize;
            self.hash4[h4] = len as u32;
            if self.match_len == 0 && prev4 >= 4 && prev4 < len {
                if self.buf[prev4 - 4..prev4] == self.buf[len - 4..len] {
                    self.match_pos = prev4;
                    self.match_len = 4;
                }
            }
        }
    }
}

const NUM_MODELS: usize = 9;

pub struct ContextMixer {
    lut: LookupTables,
    o0: AdaptiveTable,
    o1: AdaptiveTable,
    o2: AdaptiveTable,
    o3: AdaptiveTable,
    o4: AdaptiveTable,
    o6: AdaptiveTable,
    sparse: AdaptiveTable,
    word_tbl: AdaptiveTable,
    match_model: MatchModel,
    weights: Vec<[i32; NUM_MODELS]>,
    sse: ApmSse,
    c0: u32,
    c4: u32,
    c8_hi: u32,
    word_hash: usize,
    bit_pos: u8,
}

impl ContextMixer {
    pub fn new() -> Self {
        let lut = LookupTables::new();
        let sse = ApmSse::new(256, 6, &lut.squash_tab);
        let init_w = [256, 384, 512, 512, 448, 384, 256, 320, 640];
        Self {
            lut,
            o0: AdaptiveTable::new(8, 1023),
            o1: AdaptiveTable::new(16, 512),
            o2: AdaptiveTable::new(17, 255),
            o3: AdaptiveTable::new(18, 255),
            o4: AdaptiveTable::new(18, 255),
            o6: AdaptiveTable::new(18, 255),
            sparse: AdaptiveTable::new(16, 255),
            word_tbl: AdaptiveTable::new(17, 255),
            match_model: MatchModel::new(),
            weights: vec![init_w; 256],
            sse,
            c0: 1,
            c4: 0,
            c8_hi: 0,
            word_hash: 0,
            bit_pos: 0,
        }
    }

    #[inline(always)]
    fn context_indices(&self) -> [usize; 8] {
        let b1 = (self.c4 & 0xFF) as usize;
        let b2 = ((self.c4 >> 8) & 0xFF) as usize;
        let b3 = ((self.c4 >> 16) & 0xFF) as usize;
        let b4 = ((self.c4 >> 24) & 0xFF) as usize;
        let b5 = (self.c8_hi & 0xFF) as usize;
        let b6 = ((self.c8_hi >> 8) & 0xFF) as usize;
        let c0 = self.c0 as usize;

        let i0 = c0;
        let i1 = (b1 << 8) | c0;
        let h2 = b2.wrapping_mul(131) ^ b1;
        let i2 = (h2 << 8) ^ c0;
        let h3 = h2.wrapping_mul(131) ^ b3;
        let i3 = (h3 << 8) ^ c0;
        let h4 = h3.wrapping_mul(131) ^ b4;
        let i4 = (h4 << 8) ^ c0;
        let h6 = (h4.wrapping_mul(131) ^ b5).wrapping_mul(131) ^ b6;
        let i6 = (h6 << 8) ^ c0;
        let isp = ((b4 << 8) ^ (b2 << 4) ^ c0) ^ (b2.wrapping_mul(31));
        let iw = (self.word_hash << 8) ^ c0;
        [i0, i1, i2, i3, i4, i6, isp, iw]
    }

    #[inline(always)]
    pub fn predict_step(&self) -> (u16, u16, [i16; NUM_MODELS], [usize; 8], usize, usize, u32) {
        let idxs = self.context_indices();
        let xs = [
            self.lut.st(self.o0.get(idxs[0])),
            self.lut.st(self.o1.get(idxs[1])),
            self.lut.st(self.o2.get(idxs[2])),
            self.lut.st(self.o3.get(idxs[3])),
            self.lut.st(self.o4.get(idxs[4])),
            self.lut.st(self.o6.get(idxs[5])),
            self.lut.st(self.sparse.get(idxs[6])),
            self.lut.st(self.word_tbl.get(idxs[7])),
            self.lut.st(self.match_model.predict(self.c0, self.bit_pos)),
        ];

        let w_ctx = (self.c4 & 0xFF) as usize;
        let w = &self.weights[w_ctx];
        let mut sum = 0i64;
        for k in 0..NUM_MODELS {
            sum += (xs[k] as i64) * (w[k] as i64);
        }
        let logit = (sum >> 10).clamp(-2047, 2047) as i32;
        let p_mix = self.lut.sq(logit);

        let sse_ctx = ((self.c0 as usize) & 0xFF) ^ (((self.c4 & 0x0F) as usize) << 4);
        let (p_sse, sse_bin, sse_w) = self.sse.predict(sse_ctx, logit);
        // 25% Mixer + 75% SSE calibrated blend
        let p_final = (((p_mix as u32) + 3 * (p_sse as u32) + 2) >> 2).clamp(1, 4095) as u16;
        (p_final, p_mix, xs, idxs, sse_ctx, sse_bin, sse_w)
    }

    #[inline(always)]
    pub fn update_step(
        &mut self,
        bit: u8,
        p_mix: u16,
        xs: [i16; NUM_MODELS],
        idxs: [usize; 8],
        sse_ctx: usize,
        sse_bin: usize,
        sse_w: u32,
    ) {
        let dt = &self.lut.dt;
        self.o0.update(idxs[0], bit, dt);
        self.o1.update(idxs[1], bit, dt);
        self.o2.update(idxs[2], bit, dt);
        self.o3.update(idxs[3], bit, dt);
        self.o4.update(idxs[4], bit, dt);
        self.o6.update(idxs[5], bit, dt);
        self.sparse.update(idxs[6], bit, dt);
        self.word_tbl.update(idxs[7], bit, dt);
        self.sse.update(sse_ctx, sse_bin, sse_w, bit);

        let err = ((bit as i32) << 12) - (p_mix as i32);
        let w = &mut self.weights[(self.c4 & 0xFF) as usize];
        for k in 0..NUM_MODELS {
            let grad = ((err as i64) * (xs[k] as i64)) >> 17;
            w[k] = (w[k] + grad as i32).clamp(-4096, 8192);
        }

        self.c0 = (self.c0 << 1) | (bit as u32);
        self.bit_pos += 1;
        if self.c0 >= 256 {
            let byte = (self.c0 & 0xFF) as u8;
            let top = (self.c4 >> 24) & 0xFF;
            self.c8_hi = (self.c8_hi << 8) | top;
            self.c4 = (self.c4 << 8) | (byte as u32);
            if byte.is_ascii_alphanumeric() || byte == b'_' {
                self.word_hash = self.word_hash.wrapping_mul(31).wrapping_add(byte as usize);
            } else {
                self.word_hash = 0;
            }
            self.match_model.update_byte(byte);
            self.c0 = 1;
            self.bit_pos = 0;
        }
    }

    pub fn compress_bytes(&mut self, input: &[u8]) -> Vec<u8> {
        let mut enc = BinaryEncoder::new();
        for &byte in input {
            for shift in (0..8).rev() {
                let bit = (byte >> shift) & 1;
                let (p_fin, p_mix, xs, idxs, sctx, sbin, sw) = self.predict_step();
                enc.encode_bit(bit, p_fin);
                self.update_step(bit, p_mix, xs, idxs, sctx, sbin, sw);
            }
        }
        enc.finish()
    }

    pub fn decompress_bytes(&mut self, compressed: &[u8], out_len: usize) -> Vec<u8> {
        let mut dec = BinaryDecoder::new(compressed);
        let mut out = Vec::with_capacity(out_len);
        for _ in 0..out_len {
            let mut byte = 0u8;
            for _ in 0..8 {
                let (p_fin, p_mix, xs, idxs, sctx, sbin, sw) = self.predict_step();
                let bit = dec.decode_bit(p_fin);
                self.update_step(bit, p_mix, xs, idxs, sctx, sbin, sw);
                byte = (byte << 1) | bit;
            }
            out.push(byte);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_cm_v2() {
        let sample = b"The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog! 1234567890";
        let mut enc_cm = ContextMixer::new();
        let compressed = enc_cm.compress_bytes(sample);
        let mut dec_cm = ContextMixer::new();
        let recovered = dec_cm.decompress_bytes(&compressed, sample.len());
        assert_eq!(recovered.as_slice(), sample);
        assert!(compressed.len() < sample.len());
    }
}
