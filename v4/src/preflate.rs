//! Pure-Rust Bit-Exact RFC 1951 DEFLATE / zlib / GZIP Splitter & Reconstructor.
//!
//! Splits any valid DEFLATE bitstream into:
//!   1. `plain`: the exact uncompressed payload (ready for SubShannon domain codecs:
//!      BWT-CM, img-v4-subgreen-2drc, jsonl-v4, csv-alp, etc.)
//!   2. `recon`: compact columnar reconstruction metadata (block headers, Huffman trees,
//!      padding bits, and LZ77 (lit_run, len_sym, dist_sym) parsing decisions — NO literals!)
//!
//! Reconstructing from `(plain, recon)` reproduces the EXACT original DEFLATE bitstream
//! bit-for-bit (100% SHA-256 identical) regardless of which encoder produced it (zlib,
//! libdeflate, zopfli, .NET, Java, Office/XLSX, Adobe PDF, libpng, gzip/pigz).

const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline(always)]
    fn refill(&mut self) {
        while self.bit_cnt <= 56 && self.byte_pos < self.data.len() {
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        if self.bit_cnt < n {
            self.refill();
            if self.bit_cnt < n {
                return None;
            }
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Some(val)
    }

    /// Consumes bits needed to reach next byte boundary and returns (num_pad_bits, pad_val).
    fn align_byte_record(&mut self) -> (u8, u8) {
        let rem = (self.bit_cnt & 7) as u8;
        if rem == 0 {
            return (0, 0);
        }
        let pad = (self.bit_buf & ((1u64 << rem) - 1)) as u8;
        self.bit_buf >>= rem;
        self.bit_cnt -= rem as u32;
        (rem, pad)
    }

    fn read_aligned_u16(&mut self) -> Option<u16> {
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Some(lo | (hi << 8))
    }

    fn read_aligned_bytes(&mut self, len: usize) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_bits(8)? as u8);
        }
        Some(out)
    }

    fn total_bytes_consumed(&self) -> usize {
        self.byte_pos - (self.bit_cnt as usize / 8)
    }
}

struct BitWriter {
    out: Vec<u8>,
    bit_buf: u64,
    bit_cnt: u32,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline(always)]
    fn write_bits(&mut self, val: u32, n: u32) {
        if n == 0 {
            return;
        }
        self.bit_buf |= ((val as u64) & ((1u64 << n) - 1)) << self.bit_cnt;
        self.bit_cnt += n;
        while self.bit_cnt >= 8 {
            self.out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
        }
    }

    fn finish_with_pad(mut self, pad_bits: u8, pad_val: u8) -> Vec<u8> {
        if pad_bits > 0 {
            self.write_bits(pad_val as u32, pad_bits as u32);
        }
        if self.bit_cnt > 0 {
            self.out.push((self.bit_buf & 0xFF) as u8);
        }
        self.out
    }
}

#[derive(Clone)]
struct HuffDec {
    counts: [u16; 16],
    symbols: Vec<u16>,
    // Fast 9-bit lookup table: (sym << 4) | len, or 0 if len > 9
    fast: [u32; 512],
}

#[derive(Clone)]
struct HuffEnc {
    codes: Vec<u16>, // LSB-first reversed bit code
    lens: Vec<u8>,
}

fn bit_reverse(mut v: u16, len: u8) -> u16 {
    let mut r = 0u16;
    for _ in 0..len {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

fn build_huff_dec(lengths: &[u8]) -> Option<HuffDec> {
    let mut counts = [0u16; 16];
    for &l in lengths {
        if l > 15 {
            return None;
        }
        if l > 0 {
            counts[l as usize] += 1;
        }
    }
    // Check oversubscribed tree
    let mut left: i32 = 1;
    for bits in 1..=15 {
        left = (left << 1) - (counts[bits] as i32);
        if left < 0 {
            return None;
        }
    }
    let mut offs = [0usize; 16];
    let mut total = 0usize;
    for bits in 1..=15 {
        offs[bits] = total;
        total += counts[bits] as usize;
    }
    let mut symbols = vec![0u16; total];
    let mut next_off = offs;
    for (sym, &l) in lengths.iter().enumerate() {
        if l > 0 {
            symbols[next_off[l as usize]] = sym as u16;
            next_off[l as usize] += 1;
        }
    }
    let mut fast = [0u32; 512];
    let mut code = 0u16;
    let mut idx = 0usize;
    for bits in 1..=9u8 {
        let cnt = counts[bits as usize] as usize;
        for _ in 0..cnt {
            let sym = symbols[idx] as u32;
            let rev = bit_reverse(code, bits) as usize;
            let step = 1usize << bits;
            let mut slot = rev;
            while slot < 512 {
                fast[slot] = (sym << 4) | (bits as u32);
                slot += step;
            }
            code += 1;
            idx += 1;
        }
        code <<= 1;
    }
    Some(HuffDec {
        counts,
        symbols,
        fast,
    })
}

fn build_huff_enc(lengths: &[u8]) -> Option<HuffEnc> {
    let mut counts = [0u16; 16];
    for &l in lengths {
        if l > 15 {
            return None;
        }
        if l > 0 {
            counts[l as usize] += 1;
        }
    }
    let mut next_code = [0u16; 16];
    let mut code = 0u16;
    for bits in 1..=15 {
        code = (code + counts[bits - 1]) << 1;
        next_code[bits] = code;
    }
    let mut codes = vec![0u16; lengths.len()];
    for (sym, &l) in lengths.iter().enumerate() {
        if l > 0 {
            let c = next_code[l as usize];
            next_code[l as usize] += 1;
            codes[sym] = bit_reverse(c, l);
        }
    }
    Some(HuffEnc {
        codes,
        lens: lengths.to_vec(),
    })
}

impl HuffDec {
    #[inline(always)]
    fn decode(&self, br: &mut BitReader) -> Option<u16> {
        if br.bit_cnt < 15 {
            br.refill();
        }
        if br.bit_cnt > 0 {
            let entry = self.fast[(br.bit_buf & 511) as usize];
            if entry != 0 {
                let len = (entry & 15) as u32;
                if br.bit_cnt >= len {
                    br.bit_buf >>= len;
                    br.bit_cnt -= len;
                    return Some((entry >> 4) as u16);
                }
            }
        }
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for bits in 1..=15 {
            let bit = br.read_bits(1)? as i32;
            code |= bit;
            let count = self.counts[bits] as i32;
            if code - count < first {
                return Some(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        None
    }
}

fn fixed_litlen_lengths() -> [u8; 288] {
    let mut l = [0u8; 288];
    for i in 0..=143 {
        l[i] = 8;
    }
    for i in 144..=255 {
        l[i] = 9;
    }
    for i in 256..=279 {
        l[i] = 7;
    }
    for i in 280..=287 {
        l[i] = 8;
    }
    l
}

fn fixed_dist_lengths() -> [u8; 32] {
    [5u8; 32]
}

#[allow(dead_code)]
fn push_varint(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push(((v & 0x7F) as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[allow(dead_code)]
fn read_varint(data: &[u8], pos: &mut usize) -> Option<u32> {
    let mut v = 0u32;
    let mut shift = 0u32;
    while *pos < data.len() {
        let b = data[*pos];
        *pos += 1;
        v |= ((b & 0x7F) as u32) << shift;
        if (b & 0x80) == 0 {
            return Some(v);
        }
        shift += 7;
        if shift >= 35 {
            return None;
        }
    }
    None
}

// ============================================================================
// Lite-Preflate Hash-Chain Predictor + 5-Opcode Context-Adaptive Range Coder
// ============================================================================
use crate::rangecoder::{BinModel, RangeDecoder, RangeEncoder};

const PF_WIN_SIZE: usize = 32_768;
const PF_WIN_MASK: usize = PF_WIN_SIZE - 1;
const PF_HASH_SIZE: usize = 32_768;
const PF_HASH_MASK: usize = PF_HASH_SIZE - 1;
const PF_CHAIN_DEPTH: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeflateToken {
    Lit(u8),
    Match { len: u16, dist: u16, len258_alt: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ZlibStrategy {
    Default = 0,
    Filtered = 1,
    Rle = 2,
}

#[derive(Clone, Copy, Debug)]
struct PredParams {
    enabled: bool,
    strategy: ZlibStrategy,
    lazy_match: bool,
    max_lazy: u16,
    nice_len: u16,
    max_insert_len: u16,
}

const PF_PRESETS: [PredParams; 4] = [
    // 0: zlib level 6 default
    PredParams { enabled: true, strategy: ZlibStrategy::Default, lazy_match: true,  max_lazy: 16,  nice_len: 128, max_insert_len: 258 },
    // 1: zlib level 1-3 fast/greedy
    PredParams { enabled: true, strategy: ZlibStrategy::Default, lazy_match: false, max_lazy: 0,   nice_len: 32,  max_insert_len: 16  },
    // 2: zlib level 7-9 max lazy
    PredParams { enabled: true, strategy: ZlibStrategy::Default, lazy_match: true,  max_lazy: 258, nice_len: 258, max_insert_len: 258 },
    // 3: zlib level 4-5 medium lazy
    PredParams { enabled: true, strategy: ZlibStrategy::Default, lazy_match: true,  max_lazy: 8,   nice_len: 64,  max_insert_len: 258 },
];

impl PredParams {
    fn pack_u8(self) -> u8 {
        if !self.enabled {
            return 0xFF;
        }
        let preset_idx = if !self.lazy_match {
            1u8
        } else if self.max_lazy >= 200 {
            2u8
        } else if self.max_lazy <= 8 {
            3u8
        } else {
            0u8
        };
        ((self.strategy as u8) << 4) | preset_idx
    }

    fn unpack_u8(v: u8) -> Self {
        if v == 0xFF {
            return PredParams { enabled: false, ..PF_PRESETS[0] };
        }
        let strat = match v >> 4 {
            1 => ZlibStrategy::Filtered,
            2 => ZlibStrategy::Rle,
            _ => ZlibStrategy::Default,
        };
        let p = PF_PRESETS[(v & 3) as usize];
        PredParams { strategy: strat, ..p }
    }
}

#[inline]
fn pf_match_len_swar(data: &[u8], a: usize, b: usize, max_len: usize) -> usize {
    let mut l = 3usize;
    while l + 8 <= max_len {
        let va = u64::from_ne_bytes(data[a + l..a + l + 8].try_into().unwrap());
        let vb = u64::from_ne_bytes(data[b + l..b + l + 8].try_into().unwrap());
        let diff = va ^ vb;
        if diff != 0 {
            return l + (diff.trailing_zeros() as usize >> 3);
        }
        l += 8;
    }
    while l < max_len && data[a + l] == data[b + l] {
        l += 1;
    }
    l
}

struct LiteHashChain {
    head: Vec<u32>,
    prev: Vec<u32>,
}

impl LiteHashChain {
    fn new() -> Self {
        Self {
            head: vec![0; PF_HASH_SIZE],
            prev: vec![0; PF_WIN_SIZE],
        }
    }

    #[inline(always)]
    fn hash3(data: &[u8], pos: usize) -> usize {
        (((data[pos] as usize) << 10)
            ^ ((data[pos + 1] as usize) << 5)
            ^ (data[pos + 2] as usize))
            & PF_HASH_MASK
    }

    #[inline(always)]
    fn insert(&mut self, data: &[u8], pos: usize) {
        if pos + 2 >= data.len() {
            return;
        }
        let h = Self::hash3(data, pos);
        self.prev[pos & PF_WIN_MASK] = self.head[h];
        self.head[h] = (pos + 1) as u32;
    }

    #[inline]
    fn advance(&mut self, data: &[u8], pos: usize, len: usize, max_insert_len: u16) {
        if len == 1 || len <= max_insert_len as usize {
            for i in 0..len {
                self.insert(data, pos + i);
            }
        } else {
            self.insert(data, pos);
        }
    }

    fn search_chain(
        &self,
        data: &[u8],
        pos: usize,
        p: PredParams,
        max_steps: usize,
        target_dist: Option<u16>,
    ) -> (Option<(u16, u16)>, Option<(u8, u16)>) {
        if pos + 2 >= data.len() {
            return (None, None);
        }
        let max_len = (data.len() - pos).min(258);
        if p.strategy == ZlibStrategy::Rle {
            if pos > 0
                && data[pos - 1] == data[pos]
                && data[pos] == data[pos + 1]
                && data[pos] == data[pos + 2]
            {
                let l = pf_match_len_swar(data, pos - 1, pos, max_len) as u16;
                let hit = if target_dist == Some(1) { Some((0u8, l)) } else { None };
                return (Some((l, 1)), hit);
            }
            return (None, None);
        }
        let min_len = if p.strategy == ZlibStrategy::Filtered { 6 } else { 3 };
        let h = Self::hash3(data, pos);
        let mut cur = self.head[h];
        let mut best_len = min_len - 1;
        let mut best_dist = 0u16;
        let mut target_hit: Option<(u8, u16)> = None;

        for rank in 0..max_steps {
            if cur == 0 {
                break;
            }
            let cand = (cur - 1) as usize;
            let dist = pos - cand;
            if dist == 0 || dist > PF_WIN_SIZE {
                break;
            }
            let is_target = target_dist == Some(dist as u16);
            if (is_target || (best_len < max_len && data[cand + best_len] == data[pos + best_len]))
                && data[cand] == data[pos]
                && data[cand + 1] == data[pos + 1]
                && data[cand + 2] == data[pos + 2]
            {
                let l = pf_match_len_swar(data, cand, pos, max_len);
                if is_target && target_hit.is_none() {
                    target_hit = Some((rank as u8, l as u16));
                }
                if l > best_len {
                    best_len = l;
                    best_dist = dist as u16;
                    if best_len >= p.nice_len as usize || best_len == max_len {
                        if target_dist.is_none() || target_hit.is_some() {
                            break;
                        }
                    }
                }
            }
            cur = self.prev[cand & PF_WIN_MASK];
        }
        let best = if best_len >= min_len {
            Some((best_len as u16, best_dist))
        } else {
            None
        };
        (best, target_hit)
    }

    fn dist_and_maxlen_at_rank(&self, data: &[u8], pos: usize, rank: u8, p: PredParams) -> Result<(u16, u16), String> {
        let max_len = (data.len() - pos).min(258);
        if p.strategy == ZlibStrategy::Rle {
            if rank == 0 && pos > 0 && pos + 2 < data.len() {
                let l = pf_match_len_swar(data, pos - 1, pos, max_len) as u16;
                return Ok((1, l));
            }
            return Err("RLE rank out of bounds".to_string());
        }
        if pos + 2 >= data.len() {
            return Err("rank at EOF".to_string());
        }
        let mut cur = self.head[Self::hash3(data, pos)];
        for _ in 0..rank {
            if cur == 0 {
                return Err("chain rank out of bounds".to_string());
            }
            cur = self.prev[((cur - 1) as usize) & PF_WIN_MASK];
        }
        if cur == 0 {
            return Err("chain rank empty".to_string());
        }
        let cand = (cur - 1) as usize;
        let dist = pos - cand;
        if dist == 0 || dist > PF_WIN_SIZE {
            return Err("invalid chain distance".to_string());
        }
        let l = pf_match_len_swar(data, cand, pos, max_len) as u16;
        Ok((dist as u16, l))
    }

    fn predict_token(&self, data: &[u8], pos: usize, p: PredParams) -> DeflateToken {
        if !p.enabled || pos + 2 >= data.len() {
            return DeflateToken::Lit(data[pos]);
        }
        let (best, _) = self.search_chain(data, pos, p, PF_CHAIN_DEPTH, None);
        let Some((len, dist)) = best else {
            return DeflateToken::Lit(data[pos]);
        };
        if p.lazy_match && len < p.max_lazy && p.strategy != ZlibStrategy::Rle && pos + 3 < data.len() {
            let mut next_len = 0u16;
            if data[pos] == data[pos + 1] && data[pos + 1] == data[pos + 2] && data[pos + 2] == data[pos + 3] {
                next_len = pf_match_len_swar(data, pos, pos + 1, (data.len() - (pos + 1)).min(258)) as u16;
            }
            if next_len <= len {
                let (nb, _) = self.search_chain(data, pos + 1, p, PF_CHAIN_DEPTH / 4, None);
                if let Some((nl, _)) = nb {
                    next_len = next_len.max(nl);
                }
            }
            if next_len > len {
                return DeflateToken::Lit(data[pos]);
            }
        }
        DeflateToken::Match { len, dist, len258_alt: false }
    }
}

#[derive(Clone, Copy, Debug)]
enum CorrOp {
    PredExact,
    ForceLiteral,
    MatchLenDelta { delta: i16, actual_len: u16, len258_alt: bool },
    MatchChainRank { rank: u8, len_delta: i16, actual_len: u16, len258_alt: bool },
    RawMatch { len: u16, dist: u16, len258_alt: bool },
}

struct CorrModels {
    pred_ok: [BinModel; 16],
    op_match: [BinModel; 3],
    op_lit: BinModel,
    delta_zero: BinModel,
    delta_sign: BinModel,
    delta_unary: [BinModel; 4],
    delta_bits: [BinModel; 8],
    rank_tree: [BinModel; 32],
    raw_len: [BinModel; 8],
    raw_dist_hi: [BinModel; 32],
    raw_dist_lo: [BinModel; 10],
    len258_alt: BinModel,
}

impl CorrModels {
    fn new() -> Self {
        Self {
            pred_ok: [BinModel::new(); 16],
            op_match: [BinModel::new(); 3],
            op_lit: BinModel::new(),
            delta_zero: BinModel::new(),
            delta_sign: BinModel::new(),
            delta_unary: [BinModel::new(); 4],
            delta_bits: [BinModel::new(); 8],
            rank_tree: [BinModel::new(); 32],
            raw_len: [BinModel::new(); 8],
            raw_dist_hi: [BinModel::new(); 32],
            raw_dist_lo: [BinModel::new(); 10],
            len258_alt: BinModel::new(),
        }
    }

    #[inline]
    fn pred_ctx(prev_exact: bool, pred: DeflateToken) -> usize {
        let (is_m, bucket) = match pred {
            DeflateToken::Lit(_) => (0, 0),
            DeflateToken::Match { len, .. } if len <= 5 => (1, 1),
            DeflateToken::Match { len, .. } if len <= 15 => (1, 2),
            DeflateToken::Match { .. } => (1, 3),
        };
        (prev_exact as usize) | (is_m << 1) | (bucket << 2)
    }

    fn encode_tree(enc: &mut RangeEncoder, tree: &mut [BinModel; 32], val: u8, bits: u8) {
        let mut node = 1usize;
        for sh in (0..bits).rev() {
            let b = (val >> sh) & 1;
            enc.encode_model(b, &mut tree[node]);
            node = (node << 1) | (b as usize);
        }
    }

    fn decode_tree(dec: &mut RangeDecoder, tree: &mut [BinModel; 32], bits: u8) -> u8 {
        let mut node = 1usize;
        for _ in 0..bits {
            let b = dec.decode_model(&mut tree[node]);
            node = (node << 1) | (b as usize);
        }
        (node - (1usize << bits)) as u8
    }

    fn encode_len_delta(&mut self, enc: &mut RangeEncoder, delta: i16) {
        if delta == 0 {
            enc.encode_model(1, &mut self.delta_zero);
            return;
        }
        enc.encode_model(0, &mut self.delta_zero);
        enc.encode_model(u8::from(delta < 0), &mut self.delta_sign);
        let mag = (delta.unsigned_abs() - 1).min(255) as u8;
        if mag < 4 {
            for i in 0..mag as usize {
                enc.encode_model(1, &mut self.delta_unary[i]);
            }
            enc.encode_model(0, &mut self.delta_unary[mag as usize]);
        } else {
            for i in 0..4 {
                enc.encode_model(1, &mut self.delta_unary[i]);
            }
            for b in 0..8 {
                enc.encode_model((mag >> b) & 1, &mut self.delta_bits[b]);
            }
        }
    }

    fn decode_len_delta(&mut self, dec: &mut RangeDecoder) -> i16 {
        if dec.decode_model(&mut self.delta_zero) == 1 {
            return 0;
        }
        let neg = dec.decode_model(&mut self.delta_sign) == 1;
        let mut mag = 0u8;
        let mut full = true;
        for i in 0..4 {
            if dec.decode_model(&mut self.delta_unary[i]) == 0 {
                mag = i as u8;
                full = false;
                break;
            }
        }
        if full {
            mag = 0;
            for b in 0..8 {
                mag |= dec.decode_model(&mut self.delta_bits[b]) << b;
            }
        }
        let v = (mag as i16) + 1;
        if neg { -v } else { v }
    }

    fn encode_op(&mut self, enc: &mut RangeEncoder, prev_exact: &mut bool, pred: DeflateToken, op: CorrOp) {
        let ctx = Self::pred_ctx(*prev_exact, pred);
        let is_exact = matches!(op, CorrOp::PredExact);
        enc.encode_model(u8::from(is_exact), &mut self.pred_ok[ctx]);
        *prev_exact = is_exact;
        if is_exact {
            return;
        }
        let pred_is_match = matches!(pred, DeflateToken::Match { .. });
        match op {
            CorrOp::ForceLiteral => {
                enc.encode_model(1, &mut self.op_match[0]);
            }
            CorrOp::MatchLenDelta { delta, actual_len, len258_alt } => {
                enc.encode_model(0, &mut self.op_match[0]);
                enc.encode_model(1, &mut self.op_match[1]);
                self.encode_len_delta(enc, delta);
                if actual_len == 258 {
                    enc.encode_model(u8::from(len258_alt), &mut self.len258_alt);
                }
            }
            CorrOp::MatchChainRank { rank, len_delta, actual_len, len258_alt } => {
                if pred_is_match {
                    enc.encode_model(0, &mut self.op_match[0]);
                    enc.encode_model(0, &mut self.op_match[1]);
                    enc.encode_model(1, &mut self.op_match[2]);
                } else {
                    enc.encode_model(1, &mut self.op_lit);
                }
                Self::encode_tree(enc, &mut self.rank_tree, rank, 5);
                self.encode_len_delta(enc, len_delta);
                if actual_len == 258 {
                    enc.encode_model(u8::from(len258_alt), &mut self.len258_alt);
                }
            }
            CorrOp::RawMatch { len, dist, len258_alt } => {
                if pred_is_match {
                    enc.encode_model(0, &mut self.op_match[0]);
                    enc.encode_model(0, &mut self.op_match[1]);
                    enc.encode_model(0, &mut self.op_match[2]);
                } else {
                    enc.encode_model(0, &mut self.op_lit);
                }
                let l = (len - 3) as u8;
                for b in 0..8 {
                    enc.encode_model((l >> b) & 1, &mut self.raw_len[b]);
                }
                let d = dist - 1;
                Self::encode_tree(enc, &mut self.raw_dist_hi, (d >> 10) as u8, 5);
                for b in 0..10 {
                    enc.encode_model(((d >> b) & 1) as u8, &mut self.raw_dist_lo[b]);
                }
                if len == 258 {
                    enc.encode_model(u8::from(len258_alt), &mut self.len258_alt);
                }
            }
            CorrOp::PredExact => unreachable!(),
        }
    }

    fn decode_token(
        &mut self,
        dec: &mut RangeDecoder,
        prev_exact: &mut bool,
        hc: &LiteHashChain,
        plain: &[u8],
        pos: usize,
        p: PredParams,
    ) -> Result<DeflateToken, String> {
        let pred = hc.predict_token(plain, pos, p);
        let ctx = Self::pred_ctx(*prev_exact, pred);
        let is_exact = dec.decode_model(&mut self.pred_ok[ctx]) == 1;
        *prev_exact = is_exact;
        if is_exact {
            return Ok(pred);
        }
        match pred {
            DeflateToken::Match { len: plen, dist: pdist, .. } => {
                if dec.decode_model(&mut self.op_match[0]) == 1 {
                    return Ok(DeflateToken::Lit(plain[pos]));
                }
                if dec.decode_model(&mut self.op_match[1]) == 1 {
                    let delta = self.decode_len_delta(dec);
                    let len = (plen as i16 + delta) as u16;
                    let len258_alt = if len == 258 {
                        dec.decode_model(&mut self.len258_alt) == 1
                    } else {
                        false
                    };
                    return Ok(DeflateToken::Match { len, dist: pdist, len258_alt });
                }
                if dec.decode_model(&mut self.op_match[2]) == 1 {
                    let rank = Self::decode_tree(dec, &mut self.rank_tree, 5);
                    let (dist, cand_max) = hc.dist_and_maxlen_at_rank(plain, pos, rank, p)?;
                    let delta = self.decode_len_delta(dec);
                    let len = (cand_max as i16 + delta) as u16;
                    let len258_alt = if len == 258 {
                        dec.decode_model(&mut self.len258_alt) == 1
                    } else {
                        false
                    };
                    return Ok(DeflateToken::Match { len, dist, len258_alt });
                }
            }
            DeflateToken::Lit(_) => {
                if dec.decode_model(&mut self.op_lit) == 1 {
                    let rank = Self::decode_tree(dec, &mut self.rank_tree, 5);
                    let (dist, cand_max) = hc.dist_and_maxlen_at_rank(plain, pos, rank, p)?;
                    let delta = self.decode_len_delta(dec);
                    let len = (cand_max as i16 + delta) as u16;
                    let len258_alt = if len == 258 {
                        dec.decode_model(&mut self.len258_alt) == 1
                    } else {
                        false
                    };
                    return Ok(DeflateToken::Match { len, dist, len258_alt });
                }
            }
        }
        // RawMatch
        let mut l = 0u8;
        for b in 0..8 {
            l |= dec.decode_model(&mut self.raw_len[b]) << b;
        }
        let len = (l as u16) + 3;
        let d_hi = Self::decode_tree(dec, &mut self.raw_dist_hi, 5) as u16;
        let mut d_lo = 0u16;
        for b in 0..10 {
            d_lo |= (dec.decode_model(&mut self.raw_dist_lo[b]) as u16) << b;
        }
        let dist = ((d_hi << 10) | d_lo) + 1;
        let len258_alt = if len == 258 {
            dec.decode_model(&mut self.len258_alt) == 1
        } else {
            false
        };
        Ok(DeflateToken::Match { len, dist, len258_alt })
    }
}

fn diff_token(hc: &LiteHashChain, plain: &[u8], pos: usize, p: PredParams, actual: DeflateToken) -> (DeflateToken, CorrOp) {
    let pred = hc.predict_token(plain, pos, p);
    if actual == pred {
        return (pred, CorrOp::PredExact);
    }
    let op = match (pred, actual) {
        (DeflateToken::Match { .. }, DeflateToken::Lit(_)) => CorrOp::ForceLiteral,
        (
            DeflateToken::Match { len: plen, dist: pdist, .. },
            DeflateToken::Match { len: alen, dist: adist, len258_alt },
        ) if pdist == adist => CorrOp::MatchLenDelta {
            delta: (alen as i16) - (plen as i16),
            actual_len: alen,
            len258_alt,
        },
        (_, DeflateToken::Match { len, dist, len258_alt }) => {
            if p.enabled {
                let (_, hit) = hc.search_chain(plain, pos, p, PF_CHAIN_DEPTH, Some(dist));
                if let Some((rank, cand_max)) = hit {
                    return (
                        pred,
                        CorrOp::MatchChainRank {
                            rank,
                            len_delta: (len as i16) - (cand_max as i16),
                            actual_len: len,
                            len258_alt,
                        },
                    );
                }
            }
            CorrOp::RawMatch { len, dist, len258_alt }
        }
        (DeflateToken::Lit(_), DeflateToken::Lit(_)) => unreachable!(),
    };
    (pred, op)
}

fn probe_best_params(plain: &[u8], blocks: &[(u8, usize, Vec<DeflateToken>)]) -> PredParams {
    // Collect first <= 1536 tokens from first non-stored block for fast strategy/preset probe
    let mut sample_toks = Vec::new();
    let mut sample_pos0 = 0usize;
    let mut found = false;
    let mut cur_p = 0usize;
    for &(btype, slen, ref toks) in blocks {
        if btype == 0 {
            cur_p += slen;
        } else {
            if !found {
                sample_pos0 = cur_p;
                found = true;
            }
            for &t in toks {
                sample_toks.push(t);
                if sample_toks.len() >= 1536 {
                    break;
                }
            }
            if sample_toks.len() >= 1536 {
                break;
            }
        }
    }
    if sample_toks.len() < 16 {
        return PredParams { enabled: false, ..PF_PRESETS[0] };
    }
    let (mut matches, mut dist1, mut short_m) = (0usize, 0usize, 0usize);
    for &t in &sample_toks {
        if let DeflateToken::Match { len, dist, .. } = t {
            matches += 1;
            if dist == 1 { dist1 += 1; }
            if len <= 5 { short_m += 1; }
        }
    }
    if matches < 8 {
        return PredParams { enabled: false, ..PF_PRESETS[0] };
    }
    if dist1 * 10 >= matches * 9 {
        return PredParams { strategy: ZlibStrategy::Rle, lazy_match: false, ..PF_PRESETS[0] };
    }
    let strat = if short_m * 20 < matches { ZlibStrategy::Filtered } else { ZlibStrategy::Default };

    let mut best_p = PredParams { enabled: false, ..PF_PRESETS[0] };
    let mut best_cost = (sample_toks.len() as u32) * 14;
    for &base_p in &PF_PRESETS {
        let p = PredParams { strategy: strat, ..base_p };
        let mut hc = LiteHashChain::new();
        for pos in 0..sample_pos0 {
            hc.insert(plain, pos);
        }
        let mut pos = sample_pos0;
        let mut cost = 0u32;
        let mut exact = 0usize;
        for &tok in &sample_toks {
            let (_, op) = diff_token(&hc, plain, pos, p, tok);
            match op {
                CorrOp::PredExact => { exact += 1; }
                CorrOp::ForceLiteral => { cost += 3; }
                CorrOp::MatchLenDelta { .. } => { cost += 6; }
                CorrOp::MatchChainRank { .. } => { cost += 10; }
                CorrOp::RawMatch { .. } => { cost += 22; }
            }
            let adv = match tok {
                DeflateToken::Lit(_) => 1,
                DeflateToken::Match { len, .. } => len as usize,
            };
            hc.advance(plain, pos, adv, p.max_insert_len);
            pos += adv;
        }
        if exact * 100 >= sample_toks.len() * 94 {
            return p;
        }
        if cost < best_cost {
            best_cost = cost;
            best_p = p;
        }
    }
    best_p
}

#[inline]
fn encode_len_to_sym(len: u16, len258_alt: bool) -> (usize, u32, u32) {
    if len == 258 {
        return if len258_alt { (27, 31, 5) } else { (28, 0, 0) };
    }
    for i in (0..28).rev() {
        if len >= LEN_BASE[i] {
            return (i, (len - LEN_BASE[i]) as u32, LEN_EXTRA[i] as u32);
        }
    }
    (0, 0, 0)
}

#[inline]
fn encode_dist_to_sym(dist: u16) -> (usize, u32, u32) {
    for i in (0..30).rev() {
        if dist >= DIST_BASE[i] {
            return (i, (dist - DIST_BASE[i]) as u32, DIST_EXTRA[i] as u32);
        }
    }
    (0, 0, 0)
}

/// Splits a raw RFC 1951 DEFLATE stream into `(plain_bytes, recon_bytes, consumed_input_bytes)`.
/// Uses Lite-Preflate Hash-Chain Prediction + 5-Opcode Context-Adaptive Range Coding (<1% fiber overhead).
pub fn deflate_split(deflate_data: &[u8]) -> Option<(Vec<u8>, Vec<u8>, usize)> {
    let mut br = BitReader::new(deflate_data);
    let mut plain = Vec::with_capacity(deflate_data.len() * 2);
    let mut block_hdrs = Vec::new();
    let mut blocks: Vec<(u8, usize, Vec<DeflateToken>)> = Vec::new();

    let fixed_ll = build_huff_dec(&fixed_litlen_lengths())?;
    let fixed_d = build_huff_dec(&fixed_dist_lengths())?;

    let mut n_blocks = 0u32;
    loop {
        let bfinal = br.read_bits(1)? as u8;
        let btype = br.read_bits(2)? as u8;
        if btype == 3 {
            return None;
        }
        n_blocks += 1;
        block_hdrs.push((bfinal << 2) | btype);

        if btype == 0 {
            let (pad_n, pad_v) = br.align_byte_record();
            let len = br.read_aligned_u16()?;
            let nlen = br.read_aligned_u16()?;
            if len != !nlen {
                return None;
            }
            block_hdrs.push(pad_n);
            block_hdrs.push(pad_v);
            block_hdrs.extend_from_slice(&len.to_le_bytes());
            let raw = br.read_aligned_bytes(len as usize)?;
            plain.extend_from_slice(&raw);
            blocks.push((0, len as usize, Vec::new()));
        } else {
            let (ll_dec, d_dec) = if btype == 1 {
                (fixed_ll.clone(), fixed_d.clone())
            } else {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                if hlit > 286 || hdist > 30 {
                    return None;
                }
                block_hdrs.push((hlit - 257) as u8);
                block_hdrs.push((hdist - 1) as u8);
                block_hdrs.push((hclen - 4) as u8);

                let mut cl_lens = [0u8; 19];
                for i in 0..hclen {
                    let v = br.read_bits(3)? as u8;
                    cl_lens[CL_ORDER[i]] = v;
                    block_hdrs.push(v);
                }
                let cl_dec = build_huff_dec(&cl_lens)?;
                let total_codes = hlit + hdist;
                let mut code_lens = Vec::with_capacity(total_codes);
                let rle_start = block_hdrs.len();
                block_hdrs.extend_from_slice(&0u32.to_le_bytes());
                let mut rle_ops = 0u32;

                while code_lens.len() < total_codes {
                    let sym = cl_dec.decode(&mut br)? as u8;
                    block_hdrs.push(sym);
                    rle_ops += 1;
                    if sym < 16 {
                        code_lens.push(sym);
                    } else if sym == 16 {
                        if code_lens.is_empty() { return None; }
                        let extra = br.read_bits(2)? as u8;
                        block_hdrs.push(extra);
                        let rep = extra as usize + 3;
                        let prev = *code_lens.last().unwrap();
                        if code_lens.len() + rep > total_codes { return None; }
                        for _ in 0..rep { code_lens.push(prev); }
                    } else if sym == 17 {
                        let extra = br.read_bits(3)? as u8;
                        block_hdrs.push(extra);
                        let rep = extra as usize + 3;
                        if code_lens.len() + rep > total_codes { return None; }
                        for _ in 0..rep { code_lens.push(0); }
                    } else if sym == 18 {
                        let extra = br.read_bits(7)? as u8;
                        block_hdrs.push(extra);
                        let rep = extra as usize + 11;
                        if code_lens.len() + rep > total_codes { return None; }
                        for _ in 0..rep { code_lens.push(0); }
                    } else {
                        return None;
                    }
                }
                block_hdrs[rle_start..rle_start + 4].copy_from_slice(&rle_ops.to_le_bytes());
                let ll = build_huff_dec(&code_lens[..hlit])?;
                let d = build_huff_dec(&code_lens[hlit..])?;
                (ll, d)
            };

            let mut toks = Vec::new();
            loop {
                let sym = ll_dec.decode(&mut br)?;
                if sym < 256 {
                    plain.push(sym as u8);
                    toks.push(DeflateToken::Lit(sym as u8));
                } else if sym == 256 {
                    break;
                } else if sym <= 285 {
                    let lidx = (sym - 257) as usize;
                    let lextra_bits = LEN_EXTRA[lidx] as u32;
                    let lextra = br.read_bits(lextra_bits)?;
                    let length = (LEN_BASE[lidx] as usize + lextra as usize) as u16;
                    let len258_alt = length == 258 && sym == 284;

                    let dsym = d_dec.decode(&mut br)? as usize;
                    if dsym >= 30 { return None; }
                    let dextra_bits = DIST_EXTRA[dsym] as u32;
                    let dextra = br.read_bits(dextra_bits)?;
                    let dist = (DIST_BASE[dsym] as usize + dextra as usize) as u16;
                    if dist == 0 || (dist as usize) > plain.len() { return None; }
                    let start = plain.len() - (dist as usize);
                    for k in 0..(length as usize) {
                        let b = plain[start + k];
                        plain.push(b);
                    }
                    toks.push(DeflateToken::Match { len: length, dist, len258_alt });
                } else {
                    return None;
                }
            }
            block_hdrs.extend_from_slice(&(toks.len() as u32).to_le_bytes());
            blocks.push((btype, 0, toks));
        }

        if bfinal != 0 {
            break;
        }
    }

    let (end_pad_n, end_pad_v) = br.align_byte_record();
    let consumed = br.total_bytes_consumed();

    // Lite-Preflate Hash-Chain Prediction + 5-Opcode Range Coding
    let pred_params = probe_best_params(&plain, &blocks);
    let mut hc = LiteHashChain::new();
    let mut enc = RangeEncoder::new(deflate_data.len() / 8 + 64);
    let mut models = CorrModels::new();
    let mut prev_exact = true;
    let mut pos = 0usize;

    for (btype, slen, toks) in &blocks {
        if *btype == 0 {
            for i in 0..*slen {
                hc.insert(&plain, pos + i);
            }
            pos += *slen;
        } else {
            for &tok in toks {
                let (pred, op) = diff_token(&hc, &plain, pos, pred_params, tok);
                models.encode_op(&mut enc, &mut prev_exact, pred, op);
                let adv = match tok {
                    DeflateToken::Lit(_) => 1,
                    DeflateToken::Match { len, .. } => len as usize,
                };
                hc.advance(&plain, pos, adv, pred_params.max_insert_len);
                pos += adv;
            }
        }
    }
    let corr_bytes = enc.finish();

    // Compress block_hdrs if beneficial
    let bh_comp = if block_hdrs.len() >= 64 {
        let c = crate::bwt::bwt_cm_compress(&block_hdrs);
        if c.len() < block_hdrs.len() { (1u8, c) } else { (0u8, block_hdrs) }
    } else {
        (0u8, block_hdrs)
    };

    // Format PFL2: [magic "PFL2"][n_blocks: u32][end_pad_n: u8][end_pad_v: u8][pred_params: u8][bh_comp_flag: u8][bh_len: u32][bh_bytes][corr_bytes]
    let mut recon = Vec::with_capacity(16 + bh_comp.1.len() + corr_bytes.len());
    recon.extend_from_slice(b"PFL2");
    recon.extend_from_slice(&n_blocks.to_le_bytes());
    recon.push(end_pad_n);
    recon.push(end_pad_v);
    recon.push(pred_params.pack_u8());
    recon.push(bh_comp.0);
    recon.extend_from_slice(&(bh_comp.1.len() as u32).to_le_bytes());
    recon.extend_from_slice(&bh_comp.1);
    recon.extend_from_slice(&corr_bytes);

    Some((plain, recon, consumed))
}

/// Bit-exact reconstruction of the original RFC 1951 DEFLATE stream from `(plain, recon)`.
pub fn deflate_join(plain: &[u8], recon: &[u8]) -> Result<Vec<u8>, String> {
    if recon.len() < 16 || &recon[0..4] != b"PFL2" {
        return Err("Preflate recon missing PFL2 header".to_string());
    }
    let n_blocks = u32::from_le_bytes(recon[4..8].try_into().unwrap());
    let end_pad_n = recon[8];
    let end_pad_v = recon[9];
    let pred_params = PredParams::unpack_u8(recon[10]);
    let bh_comp_flag = recon[11];
    let bh_len = u32::from_le_bytes(recon[12..16].try_into().unwrap()) as usize;
    if 16 + bh_len > recon.len() {
        return Err("Preflate block_hdrs out of bounds".to_string());
    }
    let block_hdrs_owned;
    let block_hdrs: &[u8] = if bh_comp_flag == 1 {
        block_hdrs_owned = crate::bwt::bwt_cm_decompress(&recon[16..16 + bh_len])?;
        &block_hdrs_owned
    } else {
        &recon[16..16 + bh_len]
    };
    let corr_bytes = &recon[16 + bh_len..];

    let fixed_ll = build_huff_enc(&fixed_litlen_lengths()).ok_or("fixed ll enc")?;
    let fixed_d = build_huff_enc(&fixed_dist_lengths()).ok_or("fixed d enc")?;

    let mut bw = BitWriter::new(plain.len() / 2 + 64);
    let mut hc = LiteHashChain::new();
    let mut dec = RangeDecoder::new(corr_bytes);
    let mut models = CorrModels::new();
    let mut prev_exact = true;
    let mut bh_pos = 0usize;
    let mut p_pos = 0usize;

    for _ in 0..n_blocks {
        if bh_pos >= block_hdrs.len() {
            return Err("Preflate block_hdrs truncated".to_string());
        }
        let bflags = block_hdrs[bh_pos];
        bh_pos += 1;
        let bfinal = (bflags >> 2) & 1;
        let btype = bflags & 3;
        bw.write_bits(bfinal as u32, 1);
        bw.write_bits(btype as u32, 2);

        if btype == 0 {
            if bh_pos + 4 > block_hdrs.len() {
                return Err("Preflate stored block header truncated".to_string());
            }
            let pad_n = block_hdrs[bh_pos];
            let pad_v = block_hdrs[bh_pos + 1];
            let len = u16::from_le_bytes([block_hdrs[bh_pos + 2], block_hdrs[bh_pos + 3]]);
            bh_pos += 4;
            bw.write_bits(pad_v as u32, pad_n as u32);
            bw.write_bits(len as u32, 16);
            bw.write_bits((!len) as u32, 16);
            if p_pos + (len as usize) > plain.len() {
                return Err("Preflate stored block plain out of bounds".to_string());
            }
            for i in 0..(len as usize) {
                bw.write_bits(plain[p_pos + i] as u32, 8);
                hc.insert(plain, p_pos + i);
            }
            p_pos += len as usize;
        } else {
            let (ll_enc, d_enc) = if btype == 1 {
                (fixed_ll.clone(), fixed_d.clone())
            } else {
                if bh_pos + 3 > block_hdrs.len() {
                    return Err("Preflate dynamic header truncated".to_string());
                }
                let hlit_m = block_hdrs[bh_pos] as usize;
                let hdist_m = block_hdrs[bh_pos + 1] as usize;
                let hclen_m = block_hdrs[bh_pos + 2] as usize;
                bh_pos += 3;
                let hlit = hlit_m + 257;
                let hdist = hdist_m + 1;
                let hclen = hclen_m + 4;
                bw.write_bits(hlit_m as u32, 5);
                bw.write_bits(hdist_m as u32, 5);
                bw.write_bits(hclen_m as u32, 4);

                let mut cl_lens = [0u8; 19];
                for i in 0..hclen {
                    let v = block_hdrs[bh_pos];
                    bh_pos += 1;
                    cl_lens[CL_ORDER[i]] = v;
                    bw.write_bits(v as u32, 3);
                }
                let cl_enc = build_huff_enc(&cl_lens).ok_or("cl enc")?;
                let rle_ops = u32::from_le_bytes(block_hdrs[bh_pos..bh_pos + 4].try_into().unwrap());
                bh_pos += 4;
                let mut code_lens = Vec::with_capacity(hlit + hdist);
                for _ in 0..rle_ops {
                    let sym = block_hdrs[bh_pos] as usize;
                    bh_pos += 1;
                    bw.write_bits(cl_enc.codes[sym] as u32, cl_enc.lens[sym] as u32);
                    if sym < 16 {
                        code_lens.push(sym as u8);
                    } else if sym == 16 {
                        let extra = block_hdrs[bh_pos];
                        bh_pos += 1;
                        bw.write_bits(extra as u32, 2);
                        let prev = *code_lens.last().ok_or("cl16 empty")?;
                        for _ in 0..(extra as usize + 3) { code_lens.push(prev); }
                    } else if sym == 17 {
                        let extra = block_hdrs[bh_pos];
                        bh_pos += 1;
                        bw.write_bits(extra as u32, 3);
                        for _ in 0..(extra as usize + 3) { code_lens.push(0); }
                    } else if sym == 18 {
                        let extra = block_hdrs[bh_pos];
                        bh_pos += 1;
                        bw.write_bits(extra as u32, 7);
                        for _ in 0..(extra as usize + 11) { code_lens.push(0); }
                    }
                }
                let ll = build_huff_enc(&code_lens[..hlit]).ok_or("ll enc")?;
                let d = build_huff_enc(&code_lens[hlit..]).ok_or("d enc")?;
                (ll, d)
            };

            if bh_pos + 4 > block_hdrs.len() {
                return Err("Preflate tok_count truncated".to_string());
            }
            let tok_count = u32::from_le_bytes(block_hdrs[bh_pos..bh_pos + 4].try_into().unwrap());
            bh_pos += 4;

            for _ in 0..tok_count {
                let tok = models.decode_token(&mut dec, &mut prev_exact, &hc, plain, p_pos, pred_params)?;
                match tok {
                    DeflateToken::Lit(b) => {
                        let s = b as usize;
                        bw.write_bits(ll_enc.codes[s] as u32, ll_enc.lens[s] as u32);
                        hc.advance(plain, p_pos, 1, pred_params.max_insert_len);
                        p_pos += 1;
                    }
                    DeflateToken::Match { len, dist, len258_alt } => {
                        let (lidx, lextra, lextra_bits) = encode_len_to_sym(len, len258_alt);
                        let lsym = 257 + lidx;
                        bw.write_bits(ll_enc.codes[lsym] as u32, ll_enc.lens[lsym] as u32);
                        if lextra_bits > 0 {
                            bw.write_bits(lextra, lextra_bits);
                        }
                        let (dsym, dextra, dextra_bits) = encode_dist_to_sym(dist);
                        bw.write_bits(d_enc.codes[dsym] as u32, d_enc.lens[dsym] as u32);
                        if dextra_bits > 0 {
                            bw.write_bits(dextra, dextra_bits);
                        }
                        hc.advance(plain, p_pos, len as usize, pred_params.max_insert_len);
                        p_pos += len as usize;
                    }
                }
            }
            bw.write_bits(ll_enc.codes[256] as u32, ll_enc.lens[256] as u32);
        }
    }

    Ok(bw.finish_with_pad(end_pad_n, end_pad_v))
}

/// Splits a zlib-wrapped stream (2-byte header + optional FDIST + DEFLATE + 4-byte Adler32).
/// Returns `(zlib_wrapper_bytes, plain, recon, total_consumed)`.
pub fn zlib_split(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>, Vec<u8>, usize)> {
    if data.len() < 6 {
        return None;
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 || (((cmf as u16) * 256 + (flg as u16)) % 31) != 0 {
        return None;
    }
    let hdr_len = if (flg & 0x20) != 0 { 6 } else { 2 };
    if data.len() < hdr_len + 4 {
        return None;
    }
    let (plain, recon, def_consumed) = deflate_split(&data[hdr_len..])?;
    let total = hdr_len + def_consumed + 4;
    if total > data.len() {
        return None;
    }
    let mut wrap = Vec::with_capacity(hdr_len + 4);
    wrap.extend_from_slice(&data[..hdr_len]);
    wrap.extend_from_slice(&data[hdr_len + def_consumed..total]);
    Some((wrap, plain, recon, total))
}

pub fn zlib_join(wrap: &[u8], plain: &[u8], recon: &[u8]) -> Result<Vec<u8>, String> {
    if wrap.len() < 6 {
        return Err("zlib wrapper too short".to_string());
    }
    let hdr_len = wrap.len() - 4;
    let def = deflate_join(plain, recon)?;
    let mut out = Vec::with_capacity(wrap.len() + def.len());
    out.extend_from_slice(&wrap[..hdr_len]);
    out.extend_from_slice(&def);
    out.extend_from_slice(&wrap[hdr_len..]);
    Ok(out)
}

/// Bit-exact GZIP (.gz) exact forward transform:
/// Parses GZIP header + DEFLATE body + 8-byte trailer, splits DEFLATE via `deflate_split`,
/// and compresses `plain` (with recursive domain transform if CSV/JSONL/Log!) + `recon`.
pub fn gzip_exact_forward(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    if data.len() < 18 || data[0] != 0x1F || data[1] != 0x8B || data[2] != 8 {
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
    let (plain, recon, consumed) = deflate_split(&data[pos..])?;
    let end_pos = pos + consumed + 8;
    if end_pos != data.len() {
        return None; // multi-member gzip: skip for now or handle cleanly
    }

    // Apply inner domain transform to plain if applicable
    let kind = crate::detect::detect_file_kind(&plain, None);
    let (inner_tid, t_plain) = match kind {
        crate::detect::FileKind::JsonlStructured => crate::structured::jsonl_v4_forward(&plain)
            .map(|(m, t)| (26u8, {
                let mut v = Vec::with_capacity(4 + m.len() + t.len());
                v.extend_from_slice(&(m.len() as u32).to_le_bytes());
                v.extend_from_slice(&m);
                v.extend_from_slice(&t);
                v
            }))
            .unwrap_or((0, plain.clone())),
        crate::detect::FileKind::CsvTabular => crate::structured::csv_exact_forward(&plain)
            .map(|(_, t)| (6u8, t))
            .unwrap_or((0, plain.clone())),
        crate::detect::FileKind::LogText => crate::textlog::log_exact_forward(&plain)
            .map(|(_, t)| (5u8, t))
            .unwrap_or((0, plain.clone())),
        _ => (0u8, plain.clone()),
    };

    let comp_plain = crate::bwt::bwt_cm_compress(&t_plain);
    // `recon` is already range-coded by Lite-Preflate CorrModels; only BWT-CM if strictly smaller
    let (recon_bwt_flag, comp_recon) = if recon.len() >= 128 {
        let c = crate::bwt::bwt_cm_compress(&recon);
        if c.len() < recon.len() { (1u8, c) } else { (0u8, recon) }
    } else {
        (0u8, recon)
    };

    let mut meta = Vec::with_capacity(17 + pos + 8);
    meta.push(inner_tid);
    meta.push(recon_bwt_flag);
    meta.extend_from_slice(&(pos as u32).to_le_bytes());
    meta.extend_from_slice(&data[..pos]);
    meta.extend_from_slice(&data[pos + consumed..end_pos]);

    let mut payload = Vec::with_capacity(8 + comp_plain.len() + comp_recon.len());
    payload.extend_from_slice(&(comp_plain.len() as u32).to_le_bytes());
    payload.extend_from_slice(&(comp_recon.len() as u32).to_le_bytes());
    payload.extend_from_slice(&comp_plain);
    payload.extend_from_slice(&comp_recon);

    Some((meta, payload))
}

pub fn gzip_exact_inverse(meta: &[u8], payload: &[u8]) -> Result<Vec<u8>, String> {
    if meta.len() < 14 || payload.len() < 8 {
        return Err("GZIP meta/payload too short".to_string());
    }
    let inner_tid = meta[0];
    let recon_bwt_flag = meta[1];
    let hdr_len = u32::from_le_bytes(meta[2..6].try_into().unwrap()) as usize;
    if 6 + hdr_len + 8 > meta.len() {
        return Err("GZIP meta truncated".to_string());
    }
    let hdr = &meta[6..6 + hdr_len];
    let trailer = &meta[6 + hdr_len..6 + hdr_len + 8];

    let cp_len = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
    let cr_len = u32::from_le_bytes(payload[4..8].try_into().unwrap()) as usize;
    if 8 + cp_len + cr_len > payload.len() {
        return Err("GZIP payload truncated".to_string());
    }
    let t_plain = crate::bwt::bwt_cm_decompress(&payload[8..8 + cp_len])?;
    let recon_owned;
    let recon: &[u8] = if recon_bwt_flag == 1 {
        recon_owned = crate::bwt::bwt_cm_decompress(&payload[8 + cp_len..8 + cp_len + cr_len])?;
        &recon_owned
    } else {
        &payload[8 + cp_len..8 + cp_len + cr_len]
    };

    let plain = match inner_tid {
        0 => t_plain,
        5 => crate::textlog::log_exact_inverse(&[], &t_plain)?,
        6 => crate::structured::csv_exact_inverse(&[], &t_plain)?,
        26 => {
            if t_plain.len() < 4 {
                return Err("GZIP inner jsonl_v4 truncated".to_string());
            }
            let ml = u32::from_le_bytes(t_plain[0..4].try_into().unwrap()) as usize;
            crate::structured::jsonl_v4_inverse(&t_plain[4..4 + ml], &t_plain[4 + ml..])?
        }
        other => return Err(format!("Unknown GZIP inner_tid {}", other)),
    };

    let def = deflate_join(&plain, &recon)?;
    let mut out = Vec::with_capacity(hdr.len() + def.len() + 8);
    out.extend_from_slice(hdr);
    out.extend_from_slice(&def);
    out.extend_from_slice(trailer);
    Ok(out)
}
