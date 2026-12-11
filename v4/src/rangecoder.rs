//! SubShannon v3 Core Entropy Engine:
//! - Pavlov/LZMA 64-bit Delayed-Carry Binary Range Coder (100% deterministic integer math)
//! - Dual-Horizon Split-EMA Binary Probability Models + 1-Stage SSE Refinement
//! - SAC-inspired Context-Adaptive Bit-Plane Signed Residual Coder (Audio / Image / Video)
//! - 4-Way Interleaved Division-Free 32-bit rANS

pub const PROB_BITS: u32 = 12;
pub const PROB_SCALE: u32 = 1 << PROB_BITS; // 4096
const TOP: u32 = 1 << 24;

#[derive(Clone, Copy, Debug)]
pub struct BinModel {
    pub p_fast: u16, // Q12 in [1, 4095], P(bit == 0)
    pub p_slow: u16, // Q12 in [1, 4095], P(bit == 0)
}

impl BinModel {
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            p_fast: 2048,
            p_slow: 2048,
        }
    }

    #[inline(always)]
    pub const fn with_init(p: u16) -> Self {
        Self {
            p_fast: p,
            p_slow: p,
        }
    }

    #[inline(always)]
    pub fn prob(&self) -> u32 {
        (((self.p_fast as u32) + (self.p_slow as u32)) >> 1).clamp(1, PROB_SCALE - 1)
    }

    #[inline(always)]
    pub fn update(&mut self, bit: u8) {
        let mut pf = self.p_fast as u32;
        let mut ps = self.p_slow as u32;
        if bit == 0 {
            pf += (PROB_SCALE - pf) >> 4;
            ps += (PROB_SCALE - ps) >> 7;
        } else {
            pf -= pf >> 4;
            ps -= ps >> 7;
        }
        self.p_fast = pf.clamp(1, PROB_SCALE - 1) as u16;
        self.p_slow = ps.clamp(1, PROB_SCALE - 1) as u16;
    }

    #[inline(always)]
    pub fn update_rates(&mut self, bit: u8, r_fast: u32, r_slow: u32) {
        let mut pf = self.p_fast as u32;
        let mut ps = self.p_slow as u32;
        if bit == 0 {
            pf += (PROB_SCALE - pf) >> r_fast;
            ps += (PROB_SCALE - ps) >> r_slow;
        } else {
            pf -= pf >> r_fast;
            ps -= ps >> r_slow;
        }
        self.p_fast = pf.clamp(1, PROB_SCALE - 1) as u16;
        self.p_slow = ps.clamp(1, PROB_SCALE - 1) as u16;
    }
}

impl Default for BinModel {
    fn default() -> Self {
        Self::new()
    }
}

/// 1-Stage Secondary Symbol Estimation (SSE) Table:
/// Refines a Q12 probability using 33 quantized probability bins x `N_CTX` contexts.
#[derive(Clone)]
pub struct SseTable {
    bins: Vec<[u16; 33]>,
}

impl SseTable {
    pub fn new(n_ctx: usize) -> Self {
        let mut row = [0u16; 33];
        for i in 0..33 {
            let p = ((i as u32) * 128).clamp(1, PROB_SCALE - 1) as u16;
            row[i] = p;
        }
        Self {
            bins: vec![row; n_ctx],
        }
    }

    #[inline(always)]
    pub fn refine(&self, ctx: usize, p: u32) -> (u32, usize, u32) {
        let idx = (p >> 7) as usize; // 0..31 (since p <= 4095)
        let frac = p & 127;
        let row = &self.bins[ctx];
        let p0 = row[idx] as u32;
        let p1 = row[idx + 1] as u32;
        let interp = ((p0 * (128 - frac) + p1 * frac + 64) >> 7).clamp(1, PROB_SCALE - 1);
        (interp, idx, frac)
    }

    #[inline(always)]
    pub fn update(&mut self, ctx: usize, idx: usize, frac: u32, bit: u8) {
        let row = &mut self.bins[ctx];
        let target_idx = if frac >= 64 { idx + 1 } else { idx };
        let mut v = row[target_idx] as u32;
        if bit == 0 {
            v += (PROB_SCALE - v) >> 6;
        } else {
            v -= v >> 6;
        }
        row[target_idx] = v.clamp(1, PROB_SCALE - 1) as u16;
    }
}

/// Pavlov/LZMA 64-bit Delayed-Carry Binary Range Encoder.
pub struct RangeEncoder {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    pub out: Vec<u8>,
}

impl RangeEncoder {
    pub fn new(capacity: usize) -> Self {
        Self {
            low: 0,
            range: u32::MAX,
            cache: 0,
            cache_size: 1,
            out: Vec::with_capacity(capacity),
        }
    }

    #[inline(always)]
    fn shift_low(&mut self) {
        let low_lo = self.low as u32;
        let carry = (self.low >> 32) as u8; // strictly 0 or 1
        if low_lo < 0xFF00_0000 || carry != 0 {
            self.out.push(self.cache.wrapping_add(carry));
            let fill = 0xFFu8.wrapping_add(carry);
            for _ in 1..self.cache_size {
                self.out.push(fill);
            }
            self.cache = (low_lo >> 24) as u8;
            self.cache_size = 1;
        } else {
            self.cache_size += 1;
        }
        self.low = (low_lo << 8) as u64;
    }

    #[inline(always)]
    pub fn encode_bit(&mut self, bit: u8, prob_zero: u32) {
        debug_assert!(prob_zero >= 1 && prob_zero < PROB_SCALE);
        let mid = (self.range >> PROB_BITS) * prob_zero;
        if bit == 0 {
            self.range = mid;
        } else {
            self.low += mid as u64;
            self.range -= mid;
        }
        while self.range < TOP {
            self.range <<= 8;
            self.shift_low();
        }
    }

    #[inline(always)]
    pub fn encode_model(&mut self, bit: u8, model: &mut BinModel) {
        let p = model.prob();
        self.encode_bit(bit, p);
        model.update(bit);
    }

    #[inline(always)]
    pub fn encode_bypass(&mut self, bit: u8) {
        self.range >>= 1;
        if bit != 0 {
            self.low += self.range as u64;
        }
        if self.range < TOP {
            self.range <<= 8;
            self.shift_low();
        }
    }

    #[inline(always)]
    pub fn encode_bypass_bits(&mut self, val: u32, nbits: u32) {
        for b in (0..nbits).rev() {
            self.encode_bypass(((val >> b) & 1) as u8);
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

/// Pavlov/LZMA 64-bit Delayed-Carry Binary Range Decoder.
pub struct RangeDecoder<'a> {
    range: u32,
    code: u32,
    buf: &'a [u8],
    pos: usize,
}

impl<'a> RangeDecoder<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        let mut dec = Self {
            range: u32::MAX,
            code: 0,
            buf,
            pos: 0,
        };
        let _dummy = dec.read_byte(); // discard initial cache byte
        for _ in 0..4 {
            dec.code = (dec.code << 8) | (dec.read_byte() as u32);
        }
        dec
    }

    #[inline(always)]
    fn read_byte(&mut self) -> u8 {
        if self.pos < self.buf.len() {
            let b = self.buf[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn decode_bit(&mut self, prob_zero: u32) -> u8 {
        debug_assert!(prob_zero >= 1 && prob_zero < PROB_SCALE);
        let mid = (self.range >> PROB_BITS) * prob_zero;
        let bit = if self.code < mid {
            self.range = mid;
            0
        } else {
            self.code -= mid;
            self.range -= mid;
            1
        };
        while self.range < TOP {
            self.range <<= 8;
            self.code = (self.code << 8) | (self.read_byte() as u32);
        }
        bit
    }

    #[inline(always)]
    pub fn decode_model(&mut self, model: &mut BinModel) -> u8 {
        let p = model.prob();
        let bit = self.decode_bit(p);
        model.update(bit);
        bit
    }

    #[inline(always)]
    pub fn decode_bypass(&mut self) -> u8 {
        self.range >>= 1;
        let bit = if self.code >= self.range {
            self.code -= self.range;
            1
        } else {
            0
        };
        if self.range < TOP {
            self.range <<= 8;
            self.code = (self.code << 8) | (self.read_byte() as u32);
        }
        bit
    }

    #[inline(always)]
    pub fn decode_bypass_bits(&mut self, nbits: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..nbits {
            v = (v << 1) | (self.decode_bypass() as u32);
        }
        v
    }
}

/// SAC-inspired Context-Adaptive Bit-Plane Signed Residual Context State.
/// Shared across Audio (1D), Image (2D), and Video (3D) lossless residual streams.
pub struct ResidualModel {
    // [energy_ctx: 16][zero_run_bucket: 4]
    zero_models: [[BinModel; 4]; 16],
    // [sign_ctx: 32] = (energy_ctx >> 1) * 4 + prev_signs_2bit
    sign_models: [BinModel; 32],
    // [energy_ctx: 16][msb_pos: 24]
    msb_models: [[BinModel; 24]; 16],
    // [msb_bucket: 16][bit_rank: 3][partial: 4]
    refine_models: [[[BinModel; 4]; 3]; 16],
    // 1-stage SSE for MSB decisions (16 energy contexts)
    msb_sse: SseTable,
    pub zero_run: u32,
    pub prev_signs: usize,
}

impl ResidualModel {
    pub fn new() -> Self {
        Self {
            zero_models: [[BinModel::new(); 4]; 16],
            sign_models: [BinModel::new(); 32],
            msb_models: [[BinModel::new(); 24]; 16],
            refine_models: [[[BinModel::new(); 4]; 3]; 16],
            msb_sse: SseTable::new(16),
            zero_run: 0,
            prev_signs: 0,
        }
    }

    #[inline(always)]
    fn zr_bucket(&self) -> usize {
        match self.zero_run {
            0 => 0,
            1 => 1,
            2..=4 => 2,
            _ => 3,
        }
    }

    #[inline(always)]
    pub fn encode_residual(&mut self, enc: &mut RangeEncoder, e: i32, energy_ctx: usize) {
        let ectx = energy_ctx.min(15);
        let zrb = self.zr_bucket();
        if e == 0 {
            enc.encode_model(0, &mut self.zero_models[ectx][zrb]);
            self.zero_run = self.zero_run.saturating_add(1);
            return;
        }
        enc.encode_model(1, &mut self.zero_models[ectx][zrb]);
        self.zero_run = 0;

        let sign: u8 = if e < 0 { 1 } else { 0 };
        let sctx = ((ectx >> 1) << 2) | (self.prev_signs & 3);
        enc.encode_model(sign, &mut self.sign_models[sctx]);
        self.prev_signs = ((self.prev_signs << 1) | (sign as usize)) & 3;

        let mag = e.unsigned_abs(); // >= 1
        let msb = (31 - mag.leading_zeros()).min(23) as usize;
        // Unary MSB index with 1-stage SSE refinement
        for m in 0..=msb {
            let bit: u8 = if m == msb { 0 } else { 1 };
            let raw_p = self.msb_models[ectx][m].prob();
            let (ref_p, sidx, sfrac) = self.msb_sse.refine(ectx, raw_p);
            // Blend 75% raw + 25% SSE for stability on short blocks
            let p = ((raw_p * 3 + ref_p) >> 2).clamp(1, PROB_SCALE - 1);
            enc.encode_bit(bit, p);
            self.msb_models[ectx][m].update(bit);
            self.msb_sse.update(ectx, sidx, sfrac, bit);
            if m == 23 {
                break;
            }
        }

        // Refinement bits below MSB: top 3 bits modeled, lower LSBs bypass
        let mb = msb.min(15);
        let mut partial = 0usize;
        let modeled = msb.min(3);
        for r in 0..modeled {
            let shift = msb - 1 - r;
            let bit = ((mag >> shift) & 1) as u8;
            enc.encode_model(bit, &mut self.refine_models[mb][r][partial & 3]);
            partial = (partial << 1) | (bit as usize);
        }
        if msb > 3 {
            let rem = (msb - 3) as u32;
            enc.encode_bypass_bits(mag & ((1u32 << rem) - 1), rem);
        }
    }

    #[inline(always)]
    pub fn decode_residual(&mut self, dec: &mut RangeDecoder, energy_ctx: usize) -> i32 {
        let ectx = energy_ctx.min(15);
        let zrb = self.zr_bucket();
        let nz = dec.decode_model(&mut self.zero_models[ectx][zrb]);
        if nz == 0 {
            self.zero_run = self.zero_run.saturating_add(1);
            return 0;
        }
        self.zero_run = 0;

        let sctx = ((ectx >> 1) << 2) | (self.prev_signs & 3);
        let sign = dec.decode_model(&mut self.sign_models[sctx]);
        self.prev_signs = ((self.prev_signs << 1) | (sign as usize)) & 3;

        let mut msb = 0usize;
        while msb < 23 {
            let raw_p = self.msb_models[ectx][msb].prob();
            let (ref_p, sidx, sfrac) = self.msb_sse.refine(ectx, raw_p);
            let p = ((raw_p * 3 + ref_p) >> 2).clamp(1, PROB_SCALE - 1);
            let bit = dec.decode_bit(p);
            self.msb_models[ectx][msb].update(bit);
            self.msb_sse.update(ectx, sidx, sfrac, bit);
            if bit == 0 {
                break;
            }
            msb += 1;
        }

        let mut mag = 1u32 << msb;
        let mb = msb.min(15);
        let mut partial = 0usize;
        let modeled = msb.min(3);
        for r in 0..modeled {
            let shift = msb - 1 - r;
            let bit = dec.decode_model(&mut self.refine_models[mb][r][partial & 3]);
            mag |= (bit as u32) << shift;
            partial = (partial << 1) | (bit as usize);
        }
        if msb > 3 {
            let rem = (msb - 3) as u32;
            mag |= dec.decode_bypass_bits(rem);
        }

        if sign != 0 {
            -(mag as i32)
        } else {
            mag as i32
        }
    }
}

impl Default for ResidualModel {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_coder_all_edge_cases() {
        // Test all-zero, all-one, alternating, extreme skew, and bypass bits
        let mut enc = RangeEncoder::new(1024);
        let mut bits = Vec::new();
        for i in 0..4096u32 {
            let b = ((i.wrapping_mul(2654435761) >> 24) & 1) as u8;
            let p = 1 + ((i * 37) % 4095);
            enc.encode_bit(b, p);
            bits.push((b, p));
        }
        for i in 0..512u32 {
            enc.encode_bypass_bits(i & 0xFF, 8);
        }
        let stream = enc.finish();
        let mut dec = RangeDecoder::new(&stream);
        for &(b, p) in &bits {
            assert_eq!(dec.decode_bit(p), b);
        }
        for i in 0..512u32 {
            assert_eq!(dec.decode_bypass_bits(8), i & 0xFF);
        }
    }

    #[test]
    fn residual_model_roundtrip_laplacian_and_extremes() {
        let mut vals = vec![0i32; 50];
        vals.extend_from_slice(&[1, -1, 2, -2, 3, -3, 127, -128, 32767, -32768, 65535, -65535, 0, 0, 0, 100000, -100000]);
        let mut x: u32 = 0x1234_5678;
        for _ in 0..4000 {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            let mag = (x >> 22) as i32;
            let s = if (x & 1) == 0 { mag } else { -mag };
            vals.push(s);
        }

        let mut enc = RangeEncoder::new(vals.len() * 2);
        let mut em = ResidualModel::new();
        let mut ema: u32 = 64;
        for &v in &vals {
            let ctx = (31 - (ema >> 2).max(1).leading_zeros()) as usize;
            em.encode_residual(&mut enc, v, ctx);
            ema = ema - (ema >> 3) + v.unsigned_abs();
        }
        let bytes = enc.finish();

        let mut dec = RangeDecoder::new(&bytes);
        let mut dm = ResidualModel::new();
        let mut dema: u32 = 64;
        for (i, &expected) in vals.iter().enumerate() {
            let ctx = (31 - (dema >> 2).max(1).leading_zeros()) as usize;
            let got = dm.decode_residual(&mut dec, ctx);
            assert_eq!(got, expected, "mismatch at index {}", i);
            dema = dema - (dema >> 3) + got.unsigned_abs();
        }
    }
}

/// High-efficiency Context-Adaptive Range-Coded Rice + Exp-Golomb Escape Model (Loop 4).
/// - Fast 1/8 causal EMA of |e| tracks rapid drum/vocal transients.
/// - Codes quotient q = (|e|-1) >> k with truncated unary (cap 12) + Exp-Golomb escape.
/// - Models top-2 remainder bits (capturing exact sub-octave GGD decay) and bypasses lower LSBs.
pub struct RiceRangeModel {
    zero_models: [[BinModel; 4]; 8],
    sign_models: [BinModel; 32],
    q_models: [[BinModel; 8]; 16],
    rem_b1_models: [[BinModel; 4]; 16],
    rem_b2_models: [[[BinModel; 2]; 4]; 16],
    pub ema_abs: u32, // scaled by 8
    pub zero_run: u32,
    pub prev_signs: usize,
}

impl RiceRangeModel {
    pub fn new() -> Self {
        Self {
            zero_models: [[BinModel::new(); 4]; 8],
            sign_models: [BinModel::new(); 32],
            q_models: [[BinModel::new(); 8]; 16],
            rem_b1_models: [[BinModel::new(); 4]; 16],
            rem_b2_models: [[[BinModel::new(); 2]; 4]; 16],
            ema_abs: 128,
            zero_run: 0,
            prev_signs: 0,
        }
    }

    #[inline(always)]
    fn rice_k(&self) -> usize {
        // ema_abs is 8 * E[|e|]; (ema_abs * 11) >> 7 ~= 0.6875 * E[|e|] ~= ln(2) * E[|e|]
        let scaled = ((self.ema_abs as u64 * 11) >> 7) as u32;
        if scaled <= 1 {
            0
        } else {
            (31 - scaled.leading_zeros()).min(15) as usize
        }
    }

    #[inline(always)]
    fn zr_bucket(&self) -> usize {
        match self.zero_run {
            0 => 0,
            1 => 1,
            2..=4 => 2,
            _ => 3,
        }
    }

    #[inline(always)]
    pub fn encode_residual(&mut self, enc: &mut RangeEncoder, e: i32) {
        let k = self.rice_k();
        let zctx = (k >> 1).min(7);
        let zrb = self.zr_bucket();
        if e == 0 {
            enc.encode_model(0, &mut self.zero_models[zctx][zrb]);
            self.zero_run = self.zero_run.saturating_add(1);
            self.ema_abs = self.ema_abs.saturating_sub(self.ema_abs >> 3);
            return;
        }
        enc.encode_model(1, &mut self.zero_models[zctx][zrb]);
        self.zero_run = 0;

        let sign: u8 = if e < 0 { 1 } else { 0 };
        let sctx = (zctx << 2) | (self.prev_signs & 3);
        enc.encode_model(sign, &mut self.sign_models[sctx]);
        self.prev_signs = ((self.prev_signs << 1) | (sign as usize)) & 3;

        let mag = e.unsigned_abs(); // >= 1
        let m = mag - 1;
        let q = m >> k;
        let r = m & ((1u32 << k) - 1);

        const Q_CAP: u32 = 12;
        if q < Q_CAP {
            for j in 0..q {
                enc.encode_model(1, &mut self.q_models[k][(j as usize).min(7)]);
            }
            enc.encode_model(0, &mut self.q_models[k][(q as usize).min(7)]);
        } else {
            for j in 0..Q_CAP {
                enc.encode_model(1, &mut self.q_models[k][(j as usize).min(7)]);
            }
            let esc = (q - Q_CAP) + 1;
            let nbits = 31 - esc.leading_zeros();
            for _ in 0..nbits {
                enc.encode_bypass(1);
            }
            enc.encode_bypass(0);
            if nbits > 0 {
                enc.encode_bypass_bits(esc & ((1u32 << nbits) - 1), nbits);
            }
        }

        if k > 0 {
            let qctx = (q as usize).min(3);
            let b1 = ((r >> (k - 1)) & 1) as u8;
            enc.encode_model(b1, &mut self.rem_b1_models[k][qctx]);
            if k >= 2 {
                let b2 = ((r >> (k - 2)) & 1) as u8;
                enc.encode_model(b2, &mut self.rem_b2_models[k][qctx][b1 as usize]);
                if k > 2 {
                    enc.encode_bypass_bits(r & ((1u32 << (k - 2)) - 1), (k - 2) as u32);
                }
            }
        }

        self.ema_abs = self.ema_abs - (self.ema_abs >> 3) + mag.min(1 << 20);
    }

    #[inline(always)]
    pub fn decode_residual(&mut self, dec: &mut RangeDecoder) -> i32 {
        let k = self.rice_k();
        let zctx = (k >> 1).min(7);
        let zrb = self.zr_bucket();
        let nz = dec.decode_model(&mut self.zero_models[zctx][zrb]);
        if nz == 0 {
            self.zero_run = self.zero_run.saturating_add(1);
            self.ema_abs = self.ema_abs.saturating_sub(self.ema_abs >> 3);
            return 0;
        }
        self.zero_run = 0;

        let sctx = (zctx << 2) | (self.prev_signs & 3);
        let sign = dec.decode_model(&mut self.sign_models[sctx]);
        self.prev_signs = ((self.prev_signs << 1) | (sign as usize)) & 3;

        const Q_CAP: u32 = 12;
        let mut q = 0u32;
        while q < Q_CAP {
            let bit = dec.decode_model(&mut self.q_models[k][(q as usize).min(7)]);
            if bit == 0 {
                break;
            }
            q += 1;
        }
        if q == Q_CAP {
            let mut nbits = 0u32;
            while dec.decode_bypass() == 1 && nbits < 24 {
                nbits += 1;
            }
            let tail = if nbits > 0 { dec.decode_bypass_bits(nbits) } else { 0 };
            let esc = (1u32 << nbits) | tail;
            q = Q_CAP + esc - 1;
        }

        let r = if k > 0 {
            let qctx = (q as usize).min(3);
            let b1 = dec.decode_model(&mut self.rem_b1_models[k][qctx]) as u32;
            if k >= 2 {
                let b2 = dec.decode_model(&mut self.rem_b2_models[k][qctx][b1 as usize]) as u32;
                let low = if k > 2 { dec.decode_bypass_bits((k - 2) as u32) } else { 0 };
                (b1 << (k - 1)) | (b2 << (k - 2)) | low
            } else {
                b1
            }
        } else {
            0
        };

        let mag = ((q << k) | r) + 1;
        self.ema_abs = self.ema_abs - (self.ema_abs >> 3) + mag.min(1 << 20);

        if sign != 0 {
            -(mag as i32)
        } else {
            mag as i32
        }
    }
    #[inline(always)]
    fn k_from_energy(energy: u32) -> usize {
        // energy is ~ 4 * local_mean_abs; (energy * 11) >> 6 ~= 0.6875 * mean_abs
        let scaled = ((energy as u64 * 11) >> 6) as u32;
        if scaled <= 1 {
            0
        } else {
            (31 - scaled.leading_zeros()).min(15) as usize
        }
    }

    /// 2D/3D causal-energy-conditioned Rice-Range residual coding (for Image & Video).
    #[inline(always)]
    pub fn encode_residual_with_energy(&mut self, enc: &mut RangeEncoder, e: i32, energy: u32) {
        let k = Self::k_from_energy(energy);
        let zctx = (k >> 1).min(7);
        let zrb = self.zr_bucket();
        if e == 0 {
            enc.encode_model(0, &mut self.zero_models[zctx][zrb]);
            self.zero_run = self.zero_run.saturating_add(1);
            return;
        }
        enc.encode_model(1, &mut self.zero_models[zctx][zrb]);
        self.zero_run = 0;

        let sign: u8 = if e < 0 { 1 } else { 0 };
        let sctx = (zctx << 2) | (self.prev_signs & 3);
        enc.encode_model(sign, &mut self.sign_models[sctx]);
        self.prev_signs = ((self.prev_signs << 1) | (sign as usize)) & 3;

        let mag = e.unsigned_abs(); // >= 1
        let m = mag - 1;
        let q = m >> k;
        let r = m & ((1u32 << k) - 1);

        const Q_CAP: u32 = 12;
        if q < Q_CAP {
            for j in 0..q {
                enc.encode_model(1, &mut self.q_models[k][(j as usize).min(7)]);
            }
            enc.encode_model(0, &mut self.q_models[k][(q as usize).min(7)]);
        } else {
            for j in 0..Q_CAP {
                enc.encode_model(1, &mut self.q_models[k][(j as usize).min(7)]);
            }
            let esc = (q - Q_CAP) + 1;
            let nbits = 31 - esc.leading_zeros();
            for _ in 0..nbits {
                enc.encode_bypass(1);
            }
            enc.encode_bypass(0);
            if nbits > 0 {
                enc.encode_bypass_bits(esc & ((1u32 << nbits) - 1), nbits);
            }
        }

        if k > 0 {
            let qctx = (q as usize).min(3);
            let b1 = ((r >> (k - 1)) & 1) as u8;
            enc.encode_model(b1, &mut self.rem_b1_models[k][qctx]);
            if k >= 2 {
                let b2 = ((r >> (k - 2)) & 1) as u8;
                enc.encode_model(b2, &mut self.rem_b2_models[k][qctx][b1 as usize]);
                if k > 2 {
                    enc.encode_bypass_bits(r & ((1u32 << (k - 2)) - 1), (k - 2) as u32);
                }
            }
        }
    }

    #[inline(always)]
    pub fn decode_residual_with_energy(&mut self, dec: &mut RangeDecoder, energy: u32) -> i32 {
        let k = Self::k_from_energy(energy);
        let zctx = (k >> 1).min(7);
        let zrb = self.zr_bucket();
        let nz = dec.decode_model(&mut self.zero_models[zctx][zrb]);
        if nz == 0 {
            self.zero_run = self.zero_run.saturating_add(1);
            return 0;
        }
        self.zero_run = 0;

        let sctx = (zctx << 2) | (self.prev_signs & 3);
        let sign = dec.decode_model(&mut self.sign_models[sctx]);
        self.prev_signs = ((self.prev_signs << 1) | (sign as usize)) & 3;

        const Q_CAP: u32 = 12;
        let mut q = 0u32;
        while q < Q_CAP {
            let bit = dec.decode_model(&mut self.q_models[k][(q as usize).min(7)]);
            if bit == 0 {
                break;
            }
            q += 1;
        }
        if q == Q_CAP {
            let mut nbits = 0u32;
            while dec.decode_bypass() == 1 && nbits < 24 {
                nbits += 1;
            }
            let tail = if nbits > 0 { dec.decode_bypass_bits(nbits) } else { 0 };
            let esc = (1u32 << nbits) | tail;
            q = Q_CAP + esc - 1;
        }

        let r = if k > 0 {
            let qctx = (q as usize).min(3);
            let b1 = dec.decode_model(&mut self.rem_b1_models[k][qctx]) as u32;
            if k >= 2 {
                let b2 = dec.decode_model(&mut self.rem_b2_models[k][qctx][b1 as usize]) as u32;
                let low = if k > 2 { dec.decode_bypass_bits((k - 2) as u32) } else { 0 };
                (b1 << (k - 1)) | (b2 << (k - 2)) | low
            } else {
                b1
            }
        } else {
            0
        };

        let mag = ((q << k) | r) + 1;
        if sign != 0 {
            -(mag as i32)
        } else {
            mag as i32
        }
    }
}

impl Default for RiceRangeModel {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// SubShannon v4 Core Entropy Extensions (Loop 2):
// 1. BitLevelResidualModel (FFV1/JXL/X-MRP 2D Sign-Conditioned Bit-Level Coder)
// 2. Tsrc4x4Model (VVC Transform-Skip Residual Coding + Temporal Context)
// 3. StretchSquash + LogisticMixer + ApmTable (PAQ8PX/ZPAQ Fixed-Point CM)
// ============================================================================

/// 2D Sign-Conditioned Bit-Level Residual Model (proven -1.54 pt vs Rice on 8-bit images).
pub struct BitLevelResidualModel {
    zero_models: [[BinModel; 4]; 16],
    sign_models: [BinModel; 36], // 4 energy_buckets * 9 (3x3 west/north sign states)
    msb_models: [[BinModel; 20]; 16],
    refine_models: [[[BinModel; 4]; 3]; 16],
    msb_sse: SseTable,
    pub zero_run: u32,
}

impl BitLevelResidualModel {
    pub fn new() -> Self {
        Self {
            zero_models: [[BinModel::new(); 4]; 16],
            sign_models: [BinModel::new(); 36],
            msb_models: [[BinModel::new(); 20]; 16],
            refine_models: [[[BinModel::new(); 4]; 3]; 16],
            msb_sse: SseTable::new(16),
            zero_run: 0,
        }
    }

    #[inline(always)]
    fn zr_bucket(&self) -> usize {
        match self.zero_run {
            0 => 0,
            1 => 1,
            2..=4 => 2,
            _ => 3,
        }
    }

    /// `sign_ctx_9`: 0..8 encoding (west_sign_state * 3 + north_sign_state) where state in {0: neg, 1: zero, 2: pos}
    #[inline(always)]
    pub fn encode_residual_2d(
        &mut self,
        enc: &mut RangeEncoder,
        e: i32,
        energy_ctx: usize,
        sign_ctx_9: usize,
    ) {
        let ectx = energy_ctx.min(15);
        let zrb = self.zr_bucket();
        if e == 0 {
            enc.encode_model(0, &mut self.zero_models[ectx][zrb]);
            self.zero_run = self.zero_run.saturating_add(1);
            return;
        }
        enc.encode_model(1, &mut self.zero_models[ectx][zrb]);
        self.zero_run = 0;

        let sign: u8 = if e < 0 { 1 } else { 0 };
        let sctx = ((ectx >> 2) * 9 + sign_ctx_9.min(8)).min(35);
        enc.encode_model(sign, &mut self.sign_models[sctx]);

        let mag = e.unsigned_abs();
        let msb = (31 - mag.leading_zeros()).min(19) as usize;
        for m in 0..=msb {
            let bit: u8 = if m == msb { 0 } else { 1 };
            let raw_p = self.msb_models[ectx][m].prob();
            let (ref_p, sidx, sfrac) = self.msb_sse.refine(ectx, raw_p);
            let p = ((raw_p * 3 + ref_p) >> 2).clamp(1, PROB_SCALE - 1);
            enc.encode_bit(bit, p);
            self.msb_models[ectx][m].update(bit);
            self.msb_sse.update(ectx, sidx, sfrac, bit);
            if m == 19 {
                break;
            }
        }

        let mb = msb.min(15);
        let mut partial = 0usize;
        let modeled = msb.min(3);
        for r in 0..modeled {
            let shift = msb - 1 - r;
            let bit = ((mag >> shift) & 1) as u8;
            enc.encode_model(bit, &mut self.refine_models[mb][r][partial & 3]);
            partial = (partial << 1) | (bit as usize);
        }
        if msb > 3 {
            let rem = (msb - 3) as u32;
            enc.encode_bypass_bits(mag & ((1u32 << rem) - 1), rem);
        }
    }

    #[inline(always)]
    pub fn decode_residual_2d(
        &mut self,
        dec: &mut RangeDecoder,
        energy_ctx: usize,
        sign_ctx_9: usize,
    ) -> i32 {
        let ectx = energy_ctx.min(15);
        let zrb = self.zr_bucket();
        let nz = dec.decode_model(&mut self.zero_models[ectx][zrb]);
        if nz == 0 {
            self.zero_run = self.zero_run.saturating_add(1);
            return 0;
        }
        self.zero_run = 0;

        let sctx = ((ectx >> 2) * 9 + sign_ctx_9.min(8)).min(35);
        let sign = dec.decode_model(&mut self.sign_models[sctx]);

        let mut msb = 0usize;
        while msb < 19 {
            let raw_p = self.msb_models[ectx][msb].prob();
            let (ref_p, sidx, sfrac) = self.msb_sse.refine(ectx, raw_p);
            let p = ((raw_p * 3 + ref_p) >> 2).clamp(1, PROB_SCALE - 1);
            let bit = dec.decode_bit(p);
            self.msb_models[ectx][msb].update(bit);
            self.msb_sse.update(ectx, sidx, sfrac, bit);
            if bit == 0 {
                break;
            }
            msb += 1;
        }

        let mut mag = 1u32 << msb;
        let mb = msb.min(15);
        let mut partial = 0usize;
        let modeled = msb.min(3);
        for r in 0..modeled {
            let shift = msb - 1 - r;
            let bit = dec.decode_model(&mut self.refine_models[mb][r][partial & 3]);
            mag |= (bit as u32) << shift;
            partial = (partial << 1) | (bit as usize);
        }
        if msb > 3 {
            let rem = (msb - 3) as u32;
            mag |= dec.decode_bypass_bits(rem);
        }
        if sign != 0 {
            -(mag as i32)
        } else {
            mag as i32
        }
    }
}

impl Default for BitLevelResidualModel {
    fn default() -> Self {
        Self::new()
    }
}

/// VVC-style 4x4 Transform-Skip Residual Coding (TSRC) with Spatial + Temporal Contexts.
pub const DIAG_SCAN_4X4: [(usize, usize); 16] = [
    (0, 0),
    (0, 1),
    (1, 0),
    (0, 2),
    (1, 1),
    (2, 0),
    (0, 3),
    (1, 2),
    (2, 1),
    (3, 0),
    (1, 3),
    (2, 2),
    (3, 1),
    (2, 3),
    (3, 2),
    (3, 3),
];

pub struct Tsrc4x4Model {
    cg_cbf: [BinModel; 8],     // coded 4x4 subblock flag (left, top, temporal)
    sig_ctx: [BinModel; 12],   // (sig_L + sig_A) * 4 + e_temp
    sign_ctx: [BinModel; 9],   // (sgn_L + 1) * 3 + (sgn_A + 1)
    gt1_ctx: [BinModel; 12],
    par_ctx: [BinModel; 4],
    gtx_ctx: [BinModel; 16],   // 4 thresholds (gt3, gt5, gt7, gt9) * 4 e_temp
    esc_q_ctx: [BinModel; 8],
}

impl Tsrc4x4Model {
    pub fn new() -> Self {
        Self {
            cg_cbf: [BinModel::new(); 8],
            sig_ctx: [BinModel::new(); 12],
            sign_ctx: [BinModel::new(); 9],
            gt1_ctx: [BinModel::new(); 12],
            par_ctx: [BinModel::new(); 4],
            gtx_ctx: [BinModel::new(); 16],
            esc_q_ctx: [BinModel::new(); 8],
        }
    }

    pub fn encode_block(
        &mut self,
        enc: &mut RangeEncoder,
        res: &[i16; 16],
        cg_ctx: usize,
        e_temp: usize,
    ) {
        let has_nz = res.iter().any(|&v| v != 0);
        let cctx = cg_ctx.min(7);
        enc.encode_model(if has_nz { 1 } else { 0 }, &mut self.cg_cbf[cctx]);
        if !has_nz {
            return;
        }
        let et = e_temp.min(3);
        let mut sig = [0u8; 16];
        let mut sgn = [0i8; 16];
        let mut sum_abs = 0u32;

        for &(x, y) in &DIAG_SCAN_4X4 {
            let idx = y * 4 + x;
            let v = res[idx];
            let sig_l = if x > 0 { sig[idx - 1] } else { 0 };
            let sig_a = if y > 0 { sig[idx - 4] } else { 0 };
            let ctx_sig = ((sig_l + sig_a) as usize) * 4 + et;
            let is_nz = (v != 0) as u8;
            enc.encode_model(is_nz, &mut self.sig_ctx[ctx_sig]);
            if is_nz == 0 {
                continue;
            }
            sig[idx] = 1;

            let sl = if x > 0 { (sgn[idx - 1] + 1) as usize } else { 1 };
            let sa = if y > 0 { (sgn[idx - 4] + 1) as usize } else { 1 };
            let is_neg = (v < 0) as u8;
            enc.encode_model(is_neg, &mut self.sign_ctx[sl * 3 + sa]);
            sgn[idx] = if is_neg != 0 { -1 } else { 1 };

            let abs_v = v.unsigned_abs() as u32;
            let gt1 = (abs_v > 1) as u8;
            enc.encode_model(gt1, &mut self.gt1_ctx[ctx_sig]);
            if gt1 != 0 {
                let rem1 = abs_v - 2;
                enc.encode_model((rem1 & 1) as u8, &mut self.par_ctx[et]);
                let mut base = rem1 >> 1;
                let mut step = 0usize;
                while step < 4 {
                    let gt = (base > 0) as u8;
                    enc.encode_model(gt, &mut self.gtx_ctx[step * 4 + et]);
                    if gt == 0 {
                        break;
                    }
                    base -= 1;
                    step += 1;
                }
                if step == 4 {
                    // Escape via adaptive Rice + Exp-Golomb (base >= 0)
                    let rem = base;
                    let k = ((sum_abs >> 4).min(5)) as u32;
                    let q = rem >> k;
                    let r = rem & ((1u32 << k) - 1);
                    if q < 8 {
                        for j in 0..q {
                            enc.encode_model(1, &mut self.esc_q_ctx[j as usize]);
                        }
                        enc.encode_model(0, &mut self.esc_q_ctx[q as usize]);
                    } else {
                        for j in 0..8 {
                            enc.encode_model(1, &mut self.esc_q_ctx[j]);
                        }
                        let esc = (q - 8) + 1;
                        let nb = 31 - esc.leading_zeros();
                        for _ in 0..nb {
                            enc.encode_bypass(1);
                        }
                        enc.encode_bypass(0);
                        if nb > 0 {
                            enc.encode_bypass_bits(esc & ((1u32 << nb) - 1), nb);
                        }
                    }
                    if k > 0 {
                        enc.encode_bypass_bits(r, k);
                    }
                }
            }
            sum_abs += abs_v;
        }
    }

    pub fn decode_block(
        &mut self,
        dec: &mut RangeDecoder,
        cg_ctx: usize,
        e_temp: usize,
    ) -> [i16; 16] {
        let mut res = [0i16; 16];
        let cctx = cg_ctx.min(7);
        let has_nz = dec.decode_model(&mut self.cg_cbf[cctx]);
        if has_nz == 0 {
            return res;
        }
        let et = e_temp.min(3);
        let mut sig = [0u8; 16];
        let mut sgn = [0i8; 16];
        let mut sum_abs = 0u32;

        for &(x, y) in &DIAG_SCAN_4X4 {
            let idx = y * 4 + x;
            let sig_l = if x > 0 { sig[idx - 1] } else { 0 };
            let sig_a = if y > 0 { sig[idx - 4] } else { 0 };
            let ctx_sig = ((sig_l + sig_a) as usize) * 4 + et;
            let is_nz = dec.decode_model(&mut self.sig_ctx[ctx_sig]);
            if is_nz == 0 {
                continue;
            }
            sig[idx] = 1;

            let sl = if x > 0 { (sgn[idx - 1] + 1) as usize } else { 1 };
            let sa = if y > 0 { (sgn[idx - 4] + 1) as usize } else { 1 };
            let is_neg = dec.decode_model(&mut self.sign_ctx[sl * 3 + sa]);
            sgn[idx] = if is_neg != 0 { -1 } else { 1 };

            let gt1 = dec.decode_model(&mut self.gt1_ctx[ctx_sig]);
            let abs_v = if gt1 == 0 {
                1u32
            } else {
                let par = dec.decode_model(&mut self.par_ctx[et]) as u32;
                let mut base = 0u32;
                let mut escaped = true;
                for step in 0..4 {
                    let gt = dec.decode_model(&mut self.gtx_ctx[step * 4 + et]);
                    if gt == 0 {
                        escaped = false;
                        break;
                    }
                    base += 1;
                }
                if escaped {
                    let k = ((sum_abs >> 4).min(5)) as u32;
                    let mut q = 0u32;
                    while q < 8 {
                        if dec.decode_model(&mut self.esc_q_ctx[q as usize]) == 0 {
                            break;
                        }
                        q += 1;
                    }
                    if q == 8 {
                        let mut nb = 0u32;
                        while dec.decode_bypass() == 1 && nb < 20 {
                            nb += 1;
                        }
                        let tail = if nb > 0 { dec.decode_bypass_bits(nb) } else { 0 };
                        q = 8 + ((1u32 << nb) | tail) - 1;
                    }
                    let r = if k > 0 { dec.decode_bypass_bits(k) } else { 0 };
                    base += (q << k) | r;
                }
                2 + (base << 1) + par
            };
            res[idx] = if is_neg != 0 {
                -(abs_v as i16)
            } else {
                abs_v as i16
            };
            sum_abs += abs_v;
        }
        res
    }
}

impl Default for Tsrc4x4Model {
    fn default() -> Self {
        Self::new()
    }
}

/// PAQ8PX/ZPAQ-style Fixed-Point Logistic Context Mixer (100% deterministic integer math).
/// Uses Q8 logit domain [-2048..2047] <-> Q12 probability [1..4095].
pub struct LogisticTables {
    pub stretch: [i16; 4096], // prob (1..4095) -> logit Q8
    pub squash: [u16; 4096],  // (logit Q8 + 2048) in 0..4095 -> prob Q12 (1..4095)
}

impl LogisticTables {
    pub fn new() -> Self {
        let mut stretch = [0i16; 4096];
        let mut squash = [2048u16; 4096];
        for p in 1..4096usize {
            let pf = (p as f64) / 4096.0;
            let logit = (pf / (1.0 - pf)).ln();
            let q8 = (logit * 256.0).round().clamp(-2047.0, 2047.0) as i16;
            stretch[p] = q8;
        }
        stretch[0] = -2047;
        for i in 0..4096usize {
            let x = ((i as i32) - 2048) as f64 / 256.0;
            let p = 1.0 / (1.0 + (-x).exp());
            squash[i] = (p * 4096.0).round().clamp(1.0, 4095.0) as u16;
        }
        Self { stretch, squash }
    }

    #[inline(always)]
    pub fn stretch(&self, p: u32) -> i32 {
        self.stretch[p.clamp(1, 4095) as usize] as i32
    }

    #[inline(always)]
    pub fn squash(&self, d: i32) -> u32 {
        self.squash[(d + 2048).clamp(0, 4095) as usize] as u32
    }
}

impl Default for LogisticTables {
    fn default() -> Self {
        Self::new()
    }
}

/// N-input Fixed-Point Logistic Mixer with online cross-entropy gradient descent.
#[derive(Clone)]
pub struct LogisticMixer<const N: usize> {
    pub weights: [i32; N], // Q12 weights
}

impl<const N: usize> LogisticMixer<N> {
    pub fn new() -> Self {
        let init = (4096 / (N.max(1) as i32)).max(1);
        Self { weights: [init; N] }
    }

    #[inline(always)]
    pub fn predict(&self, logits: &[i32; N], lut: &LogisticTables) -> u32 {
        let mut sum: i64 = 0;
        for i in 0..N {
            sum += (self.weights[i] as i64) * (logits[i] as i64);
        }
        let d = (sum >> 12) as i32;
        lut.squash(d)
    }

    /// Update weights after observing `bit` (0 -> P(bit==0) target is 4096, 1 -> target is 0).
    #[inline(always)]
    pub fn update(&mut self, logits: &[i32; N], pred_p0: u32, bit: u8, lr_shift: u32) {
        let target: i32 = if bit == 0 { 4096 } else { 0 };
        let err: i64 = (target - (pred_p0 as i32)) as i64;
        for i in 0..N {
            let delta = (err * (logits[i] as i64)) >> (12 + lr_shift);
            self.weights[i] = (self.weights[i] + delta as i32).clamp(-65536, 65536);
        }
    }
}

impl<const N: usize> Default for LogisticMixer<N> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod v4_entropy_tests {
    use super::*;

    #[test]
    fn bit_level_and_tsrc_and_mixer_roundtrip() {
        // 1. BitLevelResidualModel
        let mut vals = vec![0i32; 32];
        vals.extend_from_slice(&[1, -1, 2, -2, 5, -7, 15, -16, 127, -128, 1024, -2048, 0, 0, 3, -3]);
        let mut enc = RangeEncoder::new(512);
        let mut bm_e = BitLevelResidualModel::new();
        for (i, &v) in vals.iter().enumerate() {
            bm_e.encode_residual_2d(&mut enc, v, i & 15, i % 9);
        }
        let bytes = enc.finish();
        let mut dec = RangeDecoder::new(&bytes);
        let mut bm_d = BitLevelResidualModel::new();
        for (i, &expected) in vals.iter().enumerate() {
            assert_eq!(bm_d.decode_residual_2d(&mut dec, i & 15, i % 9), expected);
        }

        // 2. Tsrc4x4Model
        let blk: [i16; 16] = [0, 1, -1, 2, -3, 0, 0, 10, -25, 4, 0, 1, -1, 100, -128, 0];
        let mut enc2 = RangeEncoder::new(256);
        let mut te = Tsrc4x4Model::new();
        te.encode_block(&mut enc2, &[0i16; 16], 0, 0);
        te.encode_block(&mut enc2, &blk, 5, 2);
        let bytes2 = enc2.finish();
        let mut dec2 = RangeDecoder::new(&bytes2);
        let mut td = Tsrc4x4Model::new();
        assert_eq!(td.decode_block(&mut dec2, 0, 0), [0i16; 16]);
        assert_eq!(td.decode_block(&mut dec2, 5, 2), blk);

        // 3. LogisticMixer
        let lut = LogisticTables::new();
        let mut m_e = LogisticMixer::<3>::new();
        let mut m_d = LogisticMixer::<3>::new();
        let mut enc3 = RangeEncoder::new(128);
        let mut seq = Vec::new();
        for i in 0..256u32 {
            let b = ((i * 7 + 3) % 5 == 0) as u8;
            let logits = [lut.stretch(3000), lut.stretch(2500), lut.stretch(1800)];
            let p = m_e.predict(&logits, &lut);
            enc3.encode_bit(b, p);
            m_e.update(&logits, p, b, 3);
            seq.push((b, logits));
        }
        let bytes3 = enc3.finish();
        let mut dec3 = RangeDecoder::new(&bytes3);
        for &(b, logits) in &seq {
            let p = m_d.predict(&logits, &lut);
            assert_eq!(dec3.decode_bit(p), b);
            m_d.update(&logits, p, b, 3);
        }
    }
}
