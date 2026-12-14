//! Multi-backend entropy coding engine:
//! - Native FFI: Zstd (level 19), Brotli (quality 11), LZMA2/XZ (preset 6)
//! - Pure Rust: 32-bit Order-0 rANS (Range Asymmetric Numeral Systems, Duda 2014)
//! - Zero-expansion Raw pass-through

#[cfg(target_os = "linux")]
use std::ffi::c_void;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BackendId {
    Raw = 0,
    Zstd = 1,
    Brotli = 2,
    Lzma = 3,
    Rans0 = 4,
    BwtCm = 5,
}

impl BackendId {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Raw),
            1 => Some(Self::Zstd),
            2 => Some(Self::Brotli),
            3 => Some(Self::Lzma),
            4 => Some(Self::Rans0),
            5 => Some(Self::BwtCm),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Zstd => "zstd-19",
            Self::Brotli => "brotli-11",
            Self::Lzma => "lzma-6",
            Self::Rans0 => "rans-o0",
            Self::BwtCm => "bwt-sais-cm",
        }
    }
}

#[cfg(target_os = "linux")]
mod native_ffi {
    use super::c_void;
unsafe extern "C" {
    fn ZSTD_compress(
        dst: *mut c_void,
        dst_capacity: usize,
        src: *const c_void,
        src_size: usize,
        compression_level: i32,
    ) -> usize;
    fn ZSTD_decompress(
        dst: *mut c_void,
        dst_capacity: usize,
        src: *const c_void,
        compressed_size: usize,
    ) -> usize;
    fn ZSTD_compressBound(src_size: usize) -> usize;
    fn ZSTD_isError(code: usize) -> u32;

    fn BrotliEncoderMaxCompressedSize(input_size: usize) -> usize;
    fn BrotliEncoderCompress(
        quality: i32,
        lgwin: i32,
        mode: i32,
        input_size: usize,
        input_buffer: *const u8,
        encoded_size: *mut usize,
        encoded_buffer: *mut u8,
    ) -> i32;
    fn BrotliDecoderDecompress(
        encoded_size: usize,
        encoded_buffer: *const u8,
        decoded_size: *mut usize,
        decoded_buffer: *mut u8,
    ) -> i32;

    fn lzma_easy_buffer_encode(
        preset: u32,
        check: u32,
        allocator: *const c_void,
        in_buf: *const u8,
        in_size: usize,
        out_buf: *mut u8,
        out_pos: *mut usize,
        out_size: usize,
    ) -> u32;
    fn lzma_stream_buffer_decode(
        memlimit: *mut u64,
        flags: u32,
        allocator: *const c_void,
        in_buf: *const u8,
        in_pos: *mut usize,
        in_size: usize,
        out_buf: *mut u8,
        out_pos: *mut usize,
        out_size: usize,
    ) -> u32;
}

pub fn zstd_compress(data: &[u8], level: i32) -> Result<Vec<u8>, String> {
    let bound = unsafe { ZSTD_compressBound(data.len()) };
    let mut out = vec![0u8; bound];
    let rc = unsafe {
        ZSTD_compress(
            out.as_mut_ptr() as *mut c_void,
            out.len(),
            data.as_ptr() as *const c_void,
            data.len(),
            level,
        )
    };
    if unsafe { ZSTD_isError(rc) } != 0 {
        return Err(format!("ZSTD_compress failed (code {})", rc));
    }
    out.truncate(rc);
    Ok(out)
}

pub fn zstd_decompress(data: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; expected_len];
    let rc = unsafe {
        ZSTD_decompress(
            out.as_mut_ptr() as *mut c_void,
            out.len(),
            data.as_ptr() as *const c_void,
            data.len(),
        )
    };
    if unsafe { ZSTD_isError(rc) } != 0 {
        return Err(format!("ZSTD_decompress failed (code {})", rc));
    }
    out.truncate(rc);
    Ok(out)
}

pub fn brotli_compress(data: &[u8], quality: i32, text_mode: bool) -> Result<Vec<u8>, String> {
    let mut max_size = unsafe { BrotliEncoderMaxCompressedSize(data.len()) };
    if max_size == 0 {
        max_size = data.len() + (data.len() >> 2) + 1024;
    }
    let mut out = vec![0u8; max_size];
    let mut out_len = max_size;
    let mode = if text_mode { 1 } else { 0 }; // BROTLI_MODE_TEXT=1, GENERIC=0
    let ok = unsafe {
        BrotliEncoderCompress(
            quality,
            22,
            mode,
            data.len(),
            data.as_ptr(),
            &mut out_len,
            out.as_mut_ptr(),
        )
    };
    if ok == 0 {
        return Err("BrotliEncoderCompress failed".to_string());
    }
    out.truncate(out_len);
    Ok(out)
}

pub fn brotli_decompress(data: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; expected_len];
    let mut out_len = expected_len;
    let rc = unsafe {
        BrotliDecoderDecompress(data.len(), data.as_ptr(), &mut out_len, out.as_mut_ptr())
    };
    // BROTLI_DECODER_RESULT_SUCCESS == 1
    if rc != 1 {
        return Err(format!("BrotliDecoderDecompress failed (rc={})", rc));
    }
    out.truncate(out_len);
    Ok(out)
}

pub fn lzma_compress(data: &[u8], preset: u32) -> Result<Vec<u8>, String> {
    let cap = data.len() + (data.len() / 16) + 1024;
    let mut out = vec![0u8; cap];
    let mut out_pos = 0usize;
    // LZMA_CHECK_NONE = 0 (we already have SHA-256 in .sbn2 header)
    let rc = unsafe {
        lzma_easy_buffer_encode(
            preset,
            0,
            std::ptr::null(),
            data.as_ptr(),
            data.len(),
            out.as_mut_ptr(),
            &mut out_pos,
            cap,
        )
    };
    if rc != 0 {
        return Err(format!("lzma_easy_buffer_encode failed (rc={})", rc));
    }
    out.truncate(out_pos);
    Ok(out)
}

pub fn lzma_decompress(data: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; expected_len];
    let mut memlimit: u64 = u64::MAX;
    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    let rc = unsafe {
        lzma_stream_buffer_decode(
            &mut memlimit,
            0,
            std::ptr::null(),
            data.as_ptr(),
            &mut in_pos,
            data.len(),
            out.as_mut_ptr(),
            &mut out_pos,
            expected_len,
        )
    };
    if rc != 0 {
        return Err(format!("lzma_stream_buffer_decode failed (rc={})", rc));
    }
    out.truncate(out_pos);
    Ok(out)
}


}

#[cfg(target_os = "linux")]
pub use native_ffi::{zstd_compress, zstd_decompress, brotli_compress, brotli_decompress, lzma_compress, lzma_decompress};

#[cfg(not(target_os = "linux"))]
pub fn zstd_compress(_data: &[u8], _level: i32) -> Result<Vec<u8>, String> {
    Err("zstd FFI unavailable on this OS".to_string())
}
#[cfg(not(target_os = "linux"))]
pub fn zstd_decompress(_data: &[u8], _expected_len: usize) -> Result<Vec<u8>, String> {
    Err("zstd FFI unavailable on this OS".to_string())
}
#[cfg(not(target_os = "linux"))]
pub fn brotli_compress(_data: &[u8], _quality: i32, _text_mode: bool) -> Result<Vec<u8>, String> {
    Err("brotli FFI unavailable on this OS".to_string())
}
#[cfg(not(target_os = "linux"))]
pub fn brotli_decompress(_data: &[u8], _expected_len: usize) -> Result<Vec<u8>, String> {
    Err("brotli FFI unavailable on this OS".to_string())
}
#[cfg(not(target_os = "linux"))]
pub fn lzma_compress(_data: &[u8], _preset: u32) -> Result<Vec<u8>, String> {
    Err("lzma FFI unavailable on this OS".to_string())
}
#[cfg(not(target_os = "linux"))]
pub fn lzma_decompress(_data: &[u8], _expected_len: usize) -> Result<Vec<u8>, String> {
    Err("lzma FFI unavailable on this OS".to_string())
}

// ============================================================================
// Pure-Rust 32-bit Order-0 rANS (Range Asymmetric Numeral Systems, M = 4096)
// ============================================================================
const RANS_L: u32 = 1 << 23;
const RANS_SCALE_BITS: u32 = 12;
const RANS_M: u32 = 1 << RANS_SCALE_BITS;

fn normalize_freqs(counts: &[u64; 256], total: u64) -> [u16; 256] {
    let mut freqs = [0u16; 256];
    if total == 0 {
        return freqs;
    }
    let mut sum = 0u32;
    let mut max_idx = 0usize;
    let mut max_cnt = 0u64;
    for i in 0..256 {
        if counts[i] > 0 {
            if counts[i] > max_cnt {
                max_cnt = counts[i];
                max_idx = i;
            }
            let f = ((counts[i] as u128 * RANS_M as u128) / (total as u128)) as u32;
            let f = f.max(1);
            freqs[i] = f as u16;
            sum += f;
        }
    }
    while sum > RANS_M {
        // Reduce largest frequencies > 1
        let mut best = None;
        let mut best_f = 1u16;
        for i in 0..256 {
            if freqs[i] > best_f {
                best_f = freqs[i];
                best = Some(i);
            }
        }
        if let Some(idx) = best {
            freqs[idx] -= 1;
            sum -= 1;
        } else {
            break;
        }
    }
    if sum < RANS_M {
        freqs[max_idx] = (freqs[max_idx] as u32 + (RANS_M - sum)) as u16;
    }
    freqs
}

pub fn rans0_compress(data: &[u8]) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let freqs = normalize_freqs(&counts, data.len() as u64);
    let mut cum = [0u16; 256];
    let mut acc = 0u16;
    for i in 0..256 {
        cum[i] = acc;
        acc = acc.wrapping_add(freqs[i]);
    }

    // Encode in reverse so decoder reads forward
    let mut x: u32 = RANS_L;
    let mut stream = Vec::with_capacity(data.len() / 2 + 16);
    for &s in data.iter().rev() {
        let f = freqs[s as usize] as u32;
        let c = cum[s as usize] as u32;
        let x_max = ((RANS_L >> RANS_SCALE_BITS) << 8) * f;
        while x >= x_max {
            stream.push((x & 0xFF) as u8);
            x >>= 8;
        }
        x = ((x / f) << RANS_SCALE_BITS) + (x % f) + c;
    }

    // Serialize: compact frequency table (count of non-zero symbols + (sym, u16 freq)) + final x (u32) + reversed bytes
    let mut out = Vec::with_capacity(stream.len() + 256);
    let mut nz = Vec::new();
    for i in 0..256 {
        if freqs[i] > 0 {
            nz.push((i as u8, freqs[i]));
        }
    }
    out.push((nz.len() - 1) as u8); // 0 => 1 symbol, 255 => 256 symbols
    for (sym, f) in nz {
        out.push(sym);
        out.extend_from_slice(&f.to_le_bytes());
    }
    out.extend_from_slice(&x.to_le_bytes());
    for &b in stream.iter().rev() {
        out.push(b);
    }
    out
}

pub fn rans0_decompress(encoded: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if expected_len == 0 {
        return Ok(Vec::new());
    }
    if encoded.is_empty() {
        return Err("rANS truncated header".to_string());
    }
    let n_syms = encoded[0] as usize + 1;
    let mut pos = 1usize;
    if encoded.len() < pos + n_syms * 3 + 4 {
        return Err("rANS truncated frequency table".to_string());
    }
    let mut freqs = [0u16; 256];
    for _ in 0..n_syms {
        let sym = encoded[pos] as usize;
        let f = u16::from_le_bytes([encoded[pos + 1], encoded[pos + 2]]);
        freqs[sym] = f;
        pos += 3;
    }
    let mut cum = [0u16; 256];
    let mut slot_to_sym = [0u8; RANS_M as usize];
    let mut acc = 0usize;
    for i in 0..256 {
        cum[i] = acc as u16;
        let f = freqs[i] as usize;
        if acc + f > RANS_M as usize {
            return Err("rANS invalid frequency sum".to_string());
        }
        for s in acc..acc + f {
            slot_to_sym[s] = i as u8;
        }
        acc += f;
    }
    if acc != RANS_M as usize {
        return Err(format!("rANS frequency sum {} != {}", acc, RANS_M));
    }

    let mut x = u32::from_le_bytes([
        encoded[pos],
        encoded[pos + 1],
        encoded[pos + 2],
        encoded[pos + 3],
    ]);
    pos += 4;

    let mut out = Vec::with_capacity(expected_len);
    for _ in 0..expected_len {
        let slot = (x & (RANS_M - 1)) as usize;
        let sym = slot_to_sym[slot];
        out.push(sym);
        let f = freqs[sym as usize] as u32;
        let c = cum[sym as usize] as u32;
        x = f * (x >> RANS_SCALE_BITS) + (slot as u32) - c;
        while x < RANS_L && pos < encoded.len() {
            x = (x << 8) | (encoded[pos] as u32);
            pos += 1;
        }
    }
    Ok(out)
}

/// Adaptive multi-backend competition: evaluates applicable backends and returns the smallest.
/// Guarantees zero expansion (falls back to Raw if nothing beats data.len()).
pub fn compress_best(data: &[u8], text_hint: bool, fast_high_entropy_bypass: bool) -> (BackendId, Vec<u8>) {
    if data.is_empty() {
        return (BackendId::Raw, Vec::new());
    }

    // Fast high-entropy bypass: probe 8 KB first if entropy > 7.95
    if fast_high_entropy_bypass && data.len() >= 16384 {
        let h = crate::detect::sample_entropy(data);
        if h > 7.95 {
            if let Ok(probe) = zstd_compress(&data[..8192], 3) {
                if probe.len() >= 8160 {
                    return (BackendId::Raw, data.to_vec());
                }
            }
        }
    }

    let mut best_id = BackendId::Raw;
    let mut best_buf = data.to_vec();

    // 1. Zstd-19 (strong general-purpose baseline)
    if let Ok(z) = zstd_compress(data, 19) {
        if z.len() < best_buf.len() {
            best_id = BackendId::Zstd;
            best_buf = z;
        }
    }

    // 2. Brotli-11 (excels on text, code, logs, JSON, structured)
    if data.len() <= 16 * 1024 * 1024 {
        let q = if data.len() <= 2 * 1024 * 1024 { 11 } else { 9 };
        if let Ok(b) = brotli_compress(data, q, text_hint) {
            if b.len() < best_buf.len() {
                best_id = BackendId::Brotli;
                best_buf = b;
            }
        }
    }

    // 3. LZMA-6 (excels on binaries, long-range matches, preprocessed residuals)
    if data.len() <= 8 * 1024 * 1024 {
        if let Ok(l) = lzma_compress(data, 6) {
            if l.len() < best_buf.len() {
                best_id = BackendId::Lzma;
                best_buf = l;
            }
        }
    }

    // 4. Pure-Rust rANS-O0 (excels on small/decorrelated Laplace-distributed residual blocks)
    if data.len() <= 2 * 1024 * 1024 {
        let r = rans0_compress(data);
        if r.len() < best_buf.len() {
            best_id = BackendId::Rans0;
            best_buf = r;
        }
    }

    // 5. Pure-Rust Chunked Parallel SA-IS BWT + MTF + Context-Adaptive Range Coder
    // No 8 MB cap! Works on Windows & Linux for files of arbitrary size.
    if text_hint || cfg!(not(target_os = "linux")) || data.len() <= 32 * 1024 * 1024 {
        let bwt = crate::bwt::bwt_cm_compress(data);
        if bwt.len() < best_buf.len() {
            best_id = BackendId::BwtCm;
            best_buf = bwt;
        }
    }

    (best_id, best_buf)
}

pub fn decompress_backend(id: BackendId, data: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    match id {
        BackendId::Raw => Ok(data.to_vec()),
        BackendId::Zstd => zstd_decompress(data, expected_len),
        BackendId::Brotli => brotli_decompress(data, expected_len),
        BackendId::Lzma => lzma_decompress(data, expected_len),
        BackendId::Rans0 => rans0_decompress(data, expected_len),
        BackendId::BwtCm => crate::bwt::bwt_cm_decompress(data),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rans0_roundtrip() {
        let msg = b"subshannon rans0 roundtrip test: aaaaaabbbbbcccccddddd1234567890!";
        let enc = rans0_compress(msg);
        let dec = rans0_decompress(&enc, msg.len()).unwrap();
        assert_eq!(dec, msg);
    }

    #[test]
    fn all_backends_roundtrip() {
        let mut msg = Vec::new();
        for i in 0..5000 {
            msg.extend_from_slice(format!("line {:04}: SubShannon v2 entropy test\n", i).as_bytes());
        }
        #[cfg(target_os = "linux")]
        let backends = [BackendId::Zstd, BackendId::Brotli, BackendId::Lzma, BackendId::Rans0, BackendId::BwtCm];
        #[cfg(not(target_os = "linux"))]
        let backends = [BackendId::Rans0, BackendId::BwtCm];
        for id in backends {
            let enc = match id {
                BackendId::Zstd => zstd_compress(&msg, 19).unwrap(),
                BackendId::Brotli => brotli_compress(&msg, 11, true).unwrap(),
                BackendId::Lzma => lzma_compress(&msg, 6).unwrap(),
                BackendId::Rans0 => rans0_compress(&msg),
                BackendId::BwtCm => crate::bwt::bwt_cm_compress(&msg),
                BackendId::Raw => msg.clone(),
            };
            let dec = decompress_backend(id, &enc, msg.len()).unwrap();
            assert_eq!(dec, msg, "failed roundtrip for {:?}", id);
        }
    }
}
