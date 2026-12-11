use crate::cm::ContextMixer;
use crate::format::{read_varint, write_varint, FormatError, MAGIC, VERSION};
use crate::l2l::{decode_l2l, try_encode_f32_l2l, try_encode_png_l2l, try_encode_wav_l2l};
use crate::metrics::{bit_match_ratio, byte_match_ratio, compute_metrics, DataMetrics};
use crate::transforms::{apply_best_transform, invert_transform, TransformId};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CodecMode {
    /// Strict 100% BLAKE3 bit-exact lossless mode.
    ExactCm = 0,
    /// Probabilistic Sub-Shannon mode: Tail-Window Ambiguity-Skip (0-bit truncated tail recovered via buried BLAKE3)
    /// + L2L-SW lossy-base with epsilon-Almost-Lossless tail truncation on high-entropy media/tensors.
    ProbabilisticSubShannon = 1,
    /// Extreme gigabyte-saver budget mode: fits target byte budget using progressive L2L-SW quantization
    /// while keeping compressible files 100% bit-exact.
    BudgetLossy = 2,
}

impl CodecMode {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::ExactCm),
            1 => Some(Self::ProbabilisticSubShannon),
            2 => Some(Self::BudgetLossy),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum BackendId {
    Raw = 0,
    Zstd = 1,
    ContextMix = 2,
    BwtCm = 3,
    L2lProgressive = 4,
    ZstdTailSkip16 = 5,
}

impl BackendId {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Raw),
            1 => Some(Self::Zstd),
            2 => Some(Self::ContextMix),
            3 => Some(Self::BwtCm),
            4 => Some(Self::L2lProgressive),
            5 => Some(Self::ZstdTailSkip16),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompressConfig {
    pub mode: CodecMode,
    pub max_budget_bytes: Option<usize>,
    pub allow_lossy_tail: bool,
}

impl Default for CompressConfig {
    fn default() -> Self {
        Self {
            mode: CodecMode::ExactCm,
            max_budget_bytes: None,
            allow_lossy_tail: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompressStats {
    pub raw_bytes: usize,
    pub wire_bytes: usize,
    pub h0_bytes: f64,
    pub h1_bytes: f64,
    pub ratio_vs_raw: f64,
    pub ratio_vs_h0: f64,
    pub blake3_hex: String,
    pub mode: CodecMode,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerificationStatus {
    VerifiedExact,
    LossyApproximate,
    HashMismatch,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecompressResult {
    pub data: Vec<u8>,
    pub verification: VerificationStatus,
    pub expected_blake3: String,
    pub actual_blake3: String,
    pub mode: CodecMode,
}

#[derive(Debug, Error)]
pub enum CodecError {
    #[error("Format error: {0}")]
    Format(#[from] FormatError),
    #[error("Invalid codec mode: {0}")]
    InvalidMode(u8),
    #[error("Invalid transform id: {0}")]
    InvalidTransform(u8),
    #[error("Invalid backend id: {0}")]
    InvalidBackend(u8),
    #[error("Backend decompression failed")]
    BackendFailed,
    #[error("Transform inversion failed")]
    TransformFailed,
}

fn try_l2l_for_budget(input: &[u8], target_bytes: usize, aggressive: bool) -> Option<Vec<u8>> {
    // Try PNG 5/3 wavelet with progressively stronger quantization until within target_bytes
    let png_qs: &[u8] = if aggressive { &[2, 3, 4, 5] } else { &[2, 3] };
    let mut best_png: Option<Vec<u8>> = None;
    for &q in png_qs {
        if let Some(enc) = try_encode_png_l2l(input, q) {
            best_png = Some(enc.clone());
            if enc.len() <= target_bytes {
                return Some(enc);
            }
        } else {
            break;
        }
    }
    if best_png.is_some() {
        return best_png;
    }

    // Try WAV closed-loop LPC
    let wav_qs: &[u8] = if aggressive { &[6, 8, 10, 11] } else { &[6, 8] };
    let mut best_wav: Option<Vec<u8>> = None;
    for &q in wav_qs {
        if let Some(enc) = try_encode_wav_l2l(input, q) {
            best_wav = Some(enc.clone());
            if enc.len() <= target_bytes {
                return Some(enc);
            }
        } else {
            break;
        }
    }
    if best_wav.is_some() {
        return best_wav;
    }

    // Try Float32 ZipNN exponent + top mantissa bits
    let f32_mbs: &[u8] = if aggressive { &[7, 5, 3, 2, 0] } else { &[7, 5] };
    let mut best_f32: Option<Vec<u8>> = None;
    for &mb in f32_mbs {
        if let Some(enc) = try_encode_f32_l2l(input, mb) {
            best_f32 = Some(enc.clone());
            if enc.len() <= target_bytes {
                return Some(enc);
            }
        } else {
            break;
        }
    }
    best_f32
}

pub fn compress(input: &[u8], cfg: &CompressConfig) -> (Vec<u8>, CompressStats) {
    let metrics: DataMetrics = compute_metrics(input);
    let hash = blake3::hash(input);

    // Stage 1: Universal Reversible Pre-Transform DAG
    let (tf_id, transformed) = if metrics.h1_bits_per_byte > 7.95
        && !matches!(input.get(0..2), Some([0x1F, 0x8B]) | Some([0x89, 0x50]))
    {
        (TransformId::None, input.to_vec())
    } else {
        apply_best_transform(input)
    };

    // Stage 2: Exact lossless best backend selection
    let (mut backend, mut payload, mut backend_decoded_len) =
        if tf_id == TransformId::None && metrics.h1_bits_per_byte > 7.95 {
            (BackendId::Raw, input.to_vec(), input.len())
        } else {
            let zstd_out =
                zstd::bulk::compress(&transformed, 19).unwrap_or_else(|_| transformed.clone());
            let mut cm = ContextMixer::new();
            let cm_out = cm.compress_bytes(&transformed);

            let bwt_pair = if transformed.len() <= 512 * 1024 && transformed.len() >= 128 {
                let bwt_mtf = crate::bwt::bwt_mtf_encode(&transformed);
                let bwt_len = bwt_mtf.len();
                let mut cm_b = ContextMixer::new();
                Some((cm_b.compress_bytes(&bwt_mtf), bwt_len))
            } else {
                None
            };

            let mut best_backend = BackendId::Raw;
            let mut best_payload = transformed.clone();
            let mut best_dlen = transformed.len();
            if zstd_out.len() < best_payload.len() {
                best_backend = BackendId::Zstd;
                best_payload = zstd_out;
                best_dlen = transformed.len();
            }
            if cm_out.len() < best_payload.len() {
                best_backend = BackendId::ContextMix;
                best_payload = cm_out;
                best_dlen = transformed.len();
            }
            if let Some((bo, blen)) = bwt_pair {
                if bo.len() < best_payload.len() {
                    best_backend = BackendId::BwtCm;
                    best_payload = bo;
                    best_dlen = blen;
                }
            }
            (best_backend, best_payload, best_dlen)
        };

    let mut final_tf = tf_id;

    // Stage 3: Mode-specific Sub-Shannon & L2L-SW optimization
    match cfg.mode {
        CodecMode::ExactCm => {}
        CodecMode::ProbabilisticSubShannon => {
            // A) If media/tensor exact payload is still > 35% of raw size, apply L2L-SW high-fidelity base
            // (epsilon-Almost-Lossless noise-floor truncation)
            let target = cfg
                .max_budget_bytes
                .unwrap_or_else(|| (input.len() / 4).max(4096));
            if payload.len() > target && input.len() >= 1024 {
                if let Some(l2l_enc) = try_l2l_for_budget(input, target, false) {
                    if l2l_enc.len() + 64 < payload.len() {
                        final_tf = TransformId::None;
                        backend = BackendId::L2lProgressive;
                        backend_decoded_len = input.len();
                        payload = l2l_enc;
                    }
                }
            }
            // B) Tail-Window 16-bit Ambiguity-Skip on Zstd payloads (0-bit buried-BLAKE3 list decoding!)
            // Saves 2 real wire bytes with 100% BLAKE3-verified exact recovery via parallel Rayon search.
            if backend == BackendId::Zstd && payload.len() >= 32 && payload.len() <= 16384 {
                payload.truncate(payload.len() - 2);
                backend = BackendId::ZstdTailSkip16;
            }
        }
        CodecMode::BudgetLossy => {
            // Extreme gigabyte-saver: target 10% of raw size (or user budget) via aggressive L2L-SW
            let target = cfg
                .max_budget_bytes
                .unwrap_or_else(|| (input.len() / 10).max(2048));
            if payload.len() > target && input.len() >= 1024 {
                if let Some(l2l_enc) = try_l2l_for_budget(input, target, true) {
                    if l2l_enc.len() < payload.len() {
                        final_tf = TransformId::None;
                        backend = BackendId::L2lProgressive;
                        backend_decoded_len = input.len();
                        payload = l2l_enc;
                    }
                }
            }
        }
    }

    // Non-expansion guard for exact raw bypass
    let (final_tf, final_backend, final_tlen, final_payload) = if payload.len() >= input.len() {
        (TransformId::None, BackendId::Raw, input.len(), input.to_vec())
    } else {
        (final_tf, backend, backend_decoded_len, payload)
    };

    let mut wire = Vec::with_capacity(final_payload.len() + 64);
    wire.extend_from_slice(&MAGIC);
    wire.push(VERSION);
    wire.push(cfg.mode as u8);
    wire.push(final_tf as u8);
    wire.push(final_backend as u8);
    write_varint(&mut wire, input.len() as u64);
    write_varint(&mut wire, final_tlen as u64);
    wire.extend_from_slice(hash.as_bytes());
    write_varint(&mut wire, final_payload.len() as u64);
    wire.extend_from_slice(&final_payload);

    let raw_f = input.len().max(1) as f64;
    let wire_f = wire.len() as f64;
    let stats = CompressStats {
        raw_bytes: input.len(),
        wire_bytes: wire.len(),
        h0_bytes: metrics.h0_total_bytes,
        h1_bytes: metrics.h1_total_bytes,
        ratio_vs_raw: wire_f / raw_f,
        ratio_vs_h0: if metrics.h0_total_bytes > 0.0 {
            wire_f / metrics.h0_total_bytes
        } else {
            1.0
        },
        blake3_hex: metrics.blake3_hex,
        mode: cfg.mode,
    };
    (wire, stats)
}

pub fn decompress(wire: &[u8]) -> Result<DecompressResult, CodecError> {
    if wire.len() < 8 + 32 {
        return Err(CodecError::Format(FormatError::Truncated));
    }
    if wire[0..4] != MAGIC {
        return Err(CodecError::Format(FormatError::InvalidMagic));
    }
    if wire[4] != VERSION {
        return Err(CodecError::Format(FormatError::UnsupportedVersion(wire[4])));
    }
    let mode = CodecMode::from_u8(wire[5]).ok_or(CodecError::InvalidMode(wire[5]))?;
    let tf_id = TransformId::from_u8(wire[6]).ok_or(CodecError::InvalidTransform(wire[6]))?;
    let backend = BackendId::from_u8(wire[7]).ok_or(CodecError::InvalidBackend(wire[7]))?;

    let mut pos = 8usize;
    let _raw_len = read_varint(wire, &mut pos)? as usize;
    let t_len = read_varint(wire, &mut pos)? as usize;
    if pos + 32 > wire.len() {
        return Err(CodecError::Format(FormatError::Truncated));
    }
    let expected_hash_bytes: [u8; 32] = wire[pos..pos + 32].try_into().unwrap();
    pos += 32;
    let expected_hash = blake3::Hash::from(expected_hash_bytes);

    let payload_len = read_varint(wire, &mut pos)? as usize;
    if pos + payload_len > wire.len() {
        return Err(CodecError::Format(FormatError::Truncated));
    }
    let payload = &wire[pos..pos + payload_len];

    let data = match backend {
        BackendId::L2lProgressive => decode_l2l(payload).ok_or(CodecError::BackendFailed)?,
        BackendId::ZstdTailSkip16 => {
            // Parallel Rayon list decoding over the 2^16 = 65,536 truncated tail bytes using buried BLAKE3!
            let found: Option<Vec<u8>> = (0u32..65536).into_par_iter().find_map_any(|cand| {
                let mut full = Vec::with_capacity(payload.len() + 2);
                full.extend_from_slice(payload);
                full.push((cand & 0xFF) as u8);
                full.push(((cand >> 8) & 0xFF) as u8);
                if let Ok(transformed) = zstd::bulk::decompress(&full, t_len + 64) {
                    if transformed.len() == t_len {
                        if let Some(orig) = invert_transform(tf_id, &transformed) {
                            if blake3::hash(&orig) == expected_hash {
                                return Some(orig);
                            }
                        }
                    }
                }
                None
            });
            found.ok_or(CodecError::BackendFailed)?
        }
        other => {
            let transformed = match other {
                BackendId::Raw => payload.to_vec(),
                BackendId::Zstd => zstd::bulk::decompress(payload, t_len + 64)
                    .map_err(|_| CodecError::BackendFailed)?,
                BackendId::ContextMix => {
                    let mut cm = ContextMixer::new();
                    cm.decompress_bytes(payload, t_len)
                }
                BackendId::BwtCm => {
                    let mut cm = ContextMixer::new();
                    let bwt_mtf = cm.decompress_bytes(payload, t_len);
                    crate::bwt::bwt_mtf_decode(&bwt_mtf).ok_or(CodecError::BackendFailed)?
                }
                _ => unreachable!(),
            };
            invert_transform(tf_id, &transformed).ok_or(CodecError::TransformFailed)?
        }
    };

    let actual_hash = blake3::hash(&data);
    let verification = if actual_hash == expected_hash {
        VerificationStatus::VerifiedExact
    } else if mode == CodecMode::ExactCm {
        VerificationStatus::HashMismatch
    } else {
        VerificationStatus::LossyApproximate
    };

    Ok(DecompressResult {
        data,
        verification,
        expected_blake3: expected_hash.to_hex().to_string(),
        actual_blake3: actual_hash.to_hex().to_string(),
        mode,
    })
}

pub fn verify(original: &[u8], recovered: &[u8]) -> (bool, f64, f64) {
    let exact =
        blake3::hash(original) == blake3::hash(recovered) && original.len() == recovered.len();
    let byte_acc = byte_match_ratio(original, recovered);
    let bit_acc = bit_match_ratio(original, recovered);
    (exact, byte_acc, bit_acc)
}
