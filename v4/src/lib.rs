//! SubShannon v3.1 Core Library:
//! - Automatic file-type & entropy router
//! - Exact mode (100% SHA-256 bit-exact, Zero-Bloat Guarantee) across 15+ formats,
//!   including Hybrid Opus 128k + v3 Exact Residual audio compression
//! - NearLossless mode (Closed-Loop tau error-bounded image & audio codecs)
//! - Budget mode (ultra-low-bandwidth Opus / WebP / HEVC+Opus / SZ3 Error-Bounded)
//! - Progressive Layered mode (instant playable/viewable Base + 100% SHA-256 Exact Residual)

pub mod archive;
pub mod audio;
pub mod bwt;
pub mod container;
pub mod detect;
pub mod entropy;
pub mod executable;
pub mod hash;
pub mod rangecoder;
pub mod image;
pub mod scientific;
pub mod structured;
pub mod textlog;
pub mod video;

use container::{Mode, Sbn2Packet, TransformId};
use detect::{FileKind, detect_file_kind};
use entropy::{BackendId, compress_best, decompress_backend};

#[derive(Debug, Clone)]
pub struct PackOptions {
    pub mode: Mode,
    pub budget_bps: u32,
    pub image_quality: f32,
    pub float_abs_err: f64,
    pub near_lossless_tau: u16,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            mode: Mode::Exact,
            budget_bps: 32_000,
            image_quality: 35.0,
            float_abs_err: 1e-3,
            near_lossless_tau: 1,
        }
    }
}

/// Evaluates a candidate exact transform against raw identity and picks the strictly smaller packet (Zero-Bloat Guarantee).
fn pick_best_exact(
    data: &[u8],
    kind: FileKind,
    digest: [u8; 32],
    text_hint: bool,
    candidate: Option<(TransformId, Vec<u8>, Vec<u8>)>,
) -> Sbn2Packet {
    // Only use fast high-entropy bypass when kind is HighEntropy (avoid skipping MP4 moov at EOF!)
    let skip_raw_comp = if let Some((tid, ref m, ref t)) = candidate {
        matches!(tid, TransformId::WavExactV3 | TransformId::WavHybridOpusExactV3 | TransformId::WavExactV4 | TransformId::WavHybridOpusExactV4 | TransformId::ImageExactV4 | TransformId::VideoY4mExactV4)
            && (m.len() + t.len()) * 10 < data.len() * 9
    } else {
        false
    };
    let (id_backend, id_payload) = if kind == FileKind::HighEntropy || skip_raw_comp {
        (BackendId::Raw, data.to_vec())
    } else {
        compress_best(data, text_hint, false)
    };
    let mut best = Sbn2Packet {
        mode: Mode::Exact,
        kind,
        transform: TransformId::Identity,
        backend: id_backend,
        orig_len: data.len() as u64,
        transformed_len: data.len() as u64,
        sha256: digest,
        meta: Vec::new(),
        payload: id_payload,
    };

    if let Some((tid, meta, transformed)) = candidate {
        let (b_id, payload) = if matches!(
            tid,
            TransformId::WavExactV3
                | TransformId::WavHybridOpusExactV3
                | TransformId::ImageExactV3
                | TransformId::VideoY4mExactV3
                | TransformId::WavExactV4
                | TransformId::WavHybridOpusExactV4
                | TransformId::ImageExactV4
                | TransformId::VideoY4mExactV4
        ) {
            (BackendId::Raw, transformed.clone())
        } else {
            let cand_text_hint = matches!(tid, TransformId::ZipSolidRepack);
            compress_best(&transformed, cand_text_hint, false)
        };
        let cand_total = meta.len() + payload.len();
        let best_total = best.meta.len() + best.payload.len();
        if cand_total < best_total {
            best = Sbn2Packet {
                mode: Mode::Exact,
                kind,
                transform: tid,
                backend: b_id,
                orig_len: data.len() as u64,
                transformed_len: transformed.len() as u64,
                sha256: digest,
                meta,
                payload,
            };
        }
    }
    best
}

/// Progressive Layered Encoder: packs Base layer (instant preview/playback) + Exact Residual (100% SHA-256 bit-exact).
fn pack_progressive(data: &[u8], kind: FileKind, digest: [u8; 32], opts: &PackOptions) -> Result<Vec<u8>, String> {
    // WAV Audio: Opus 128k Full-Band CELT Base + SubShannon v3 Exact Residual (100% SHA-256 bit-exact)
    if kind == FileKind::WavAudio {
        if let Some((meta, payload)) = audio::wav_hybrid_opus_exact_v3_forward(data) {
            let pkt = Sbn2Packet {
                mode: Mode::Progressive,
                kind,
                transform: TransformId::WavHybridOpusExactV3,
                backend: BackendId::Raw,
                orig_len: data.len() as u64,
                transformed_len: payload.len() as u64,
                sha256: digest,
                meta,
                payload,
            };
            return Ok(pkt.serialize());
        }
    }
    // PPM Images: WebP base + exact pixel residual
    if kind == FileKind::PpmImage {
        let (_meta_b, webp_base) = image::image_webp_budget_encode(data, "ppm", opts.image_quality)?;
        let base_ppm = image::image_webp_budget_decode(b"ppm", &webp_base)?;
        if base_ppm.len() == data.len() {
            let mut residual = Vec::with_capacity(data.len());
            for i in 0..data.len() {
                residual.push(data[i].wrapping_sub(base_ppm[i]));
            }
            let (res_backend, res_comp) = compress_best(&residual, false, false);
            let mut meta = Vec::with_capacity(8 + webp_base.len());
            meta.push(res_backend as u8);
            meta.extend_from_slice(&(webp_base.len() as u32).to_le_bytes());
            meta.extend_from_slice(&webp_base);
            let pkt = Sbn2Packet {
                mode: Mode::Progressive,
                kind,
                transform: TransformId::ProgressiveLayered,
                backend: res_backend,
                orig_len: data.len() as u64,
                transformed_len: residual.len() as u64,
                sha256: digest,
                meta,
                payload: res_comp,
            };
            return Ok(pkt.serialize());
        }
    }
    // Fallback for other formats: exact packet
    let mut exact_opts = opts.clone();
    exact_opts.mode = Mode::Exact;
    pack(data, None, &exact_opts)
}

pub fn pack(data: &[u8], filename: Option<&str>, opts: &PackOptions) -> Result<Vec<u8>, String> {
    let kind = detect_file_kind(data, filename);
    let digest = hash::sha256(data);

    if opts.mode == Mode::Progressive {
        return pack_progressive(data, kind, digest, opts);
    }

    // Near-Lossless mode (Closed-Loop tau error-bounded codecs for Images and Audio)
    if opts.mode == Mode::NearLossless {
        match kind {
            FileKind::PpmImage | FileKind::BmpImage => {
                if let Some((meta, payload)) = image::image_near_lossless_v3_forward(data, opts.near_lossless_tau) {
                    let pkt = Sbn2Packet {
                        mode: Mode::NearLossless,
                        kind,
                        transform: TransformId::ImageNearLosslessV3,
                        backend: BackendId::Raw,
                        orig_len: data.len() as u64,
                        transformed_len: payload.len() as u64,
                        sha256: digest,
                        meta,
                        payload,
                    };
                    return Ok(pkt.serialize());
                }
            }
            FileKind::WavAudio => {
                if let Some((meta, payload)) = audio::wav_near_lossless_v3_forward(data, opts.near_lossless_tau) {
                    let pkt = Sbn2Packet {
                        mode: Mode::NearLossless,
                        kind,
                        transform: TransformId::AudioNearLosslessV3,
                        backend: BackendId::Raw,
                        orig_len: data.len() as u64,
                        transformed_len: payload.len() as u64,
                        sha256: digest,
                        meta,
                        payload,
                    };
                    return Ok(pkt.serialize());
                }
            }
            FileKind::Y4mVideo => {
                if let Some((meta, payload)) = video::video_y4m_near_lossless_v4_forward(data, opts.near_lossless_tau) {
                    let pkt = Sbn2Packet {
                        mode: Mode::NearLossless,
                        kind,
                        transform: TransformId::VideoNearLosslessV4,
                        backend: BackendId::Raw,
                        orig_len: data.len() as u64,
                        transformed_len: payload.len() as u64,
                        sha256: digest,
                        meta,
                        payload,
                    };
                    return Ok(pkt.serialize());
                }
            }
            _ => {}
        }
    }

    // Budget mode routing for media & scientific tensors
    if opts.mode == Mode::Budget {
        match kind {
            FileKind::WavAudio | FileKind::Mp3Audio => {
                let ext = if kind == FileKind::WavAudio { "wav" } else { "mp3" };
                let (meta, opus) = audio::audio_opus_budget_encode(data, ext, opts.budget_bps)?;
                let pkt = Sbn2Packet {
                    mode: Mode::Budget,
                    kind,
                    transform: TransformId::AudioOpusBudget,
                    backend: BackendId::Raw,
                    orig_len: data.len() as u64,
                    transformed_len: opus.len() as u64,
                    sha256: digest,
                    meta,
                    payload: opus,
                };
                return Ok(pkt.serialize());
            }
            FileKind::PpmImage | FileKind::PngImage | FileKind::JpegImage => {
                let ext = match kind {
                    FileKind::PpmImage => "ppm",
                    FileKind::PngImage => "png",
                    _ => "jpg",
                };
                let (meta, webp) = image::image_webp_budget_encode(data, ext, opts.image_quality)?;
                let pkt = Sbn2Packet {
                    mode: Mode::Budget,
                    kind,
                    transform: TransformId::ImageWebpBudget,
                    backend: BackendId::Raw,
                    orig_len: data.len() as u64,
                    transformed_len: webp.len() as u64,
                    sha256: digest,
                    meta,
                    payload: webp,
                };
                return Ok(pkt.serialize());
            }
            FileKind::Mp4Video => {
                let (meta, mkv) = video::video_budget_encode(data, opts.budget_bps.max(96_000))?;
                let pkt = Sbn2Packet {
                    mode: Mode::Budget,
                    kind,
                    transform: TransformId::VideoAv1OpusBudget,
                    backend: BackendId::Raw,
                    orig_len: data.len() as u64,
                    transformed_len: mkv.len() as u64,
                    sha256: digest,
                    meta,
                    payload: mkv,
                };
                return Ok(pkt.serialize());
            }
            FileKind::FloatTensor => {
                if let Some((meta, eb_stream)) = scientific::float32_eb_budget_forward(data, opts.float_abs_err) {
                    let (b_id, payload) = compress_best(&eb_stream, false, false);
                    let pkt = Sbn2Packet {
                        mode: Mode::Budget,
                        kind,
                        transform: TransformId::FloatErrorBounded,
                        backend: b_id,
                        orig_len: data.len() as u64,
                        transformed_len: eb_stream.len() as u64,
                        sha256: digest,
                        meta,
                        payload,
                    };
                    return Ok(pkt.serialize());
                }
            }
            _ => {}
        }
    }

    // Exact mode routing across all file types
    let text_hint = matches!(
        kind,
        FileKind::CsvTabular | FileKind::JsonlStructured | FileKind::LogText | FileKind::SourceCode | FileKind::ObjMesh
    );

    let candidate = match kind {
        FileKind::WavAudio => {
            let pure = audio::wav_exact_v4_forward(data)
                .map(|(m, t)| (TransformId::WavExactV4, m, t))
                .or_else(|| audio::wav_exact_v3_forward(data).map(|(m, t)| (TransformId::WavExactV3, m, t)));
            let hybrid = audio::wav_hybrid_opus_exact_v4_forward(data)
                .map(|(m, t)| (TransformId::WavHybridOpusExactV4, m, t));
            match (pure, hybrid) {
                (Some(p), Some(h)) => {
                    if h.1.len() + h.2.len() < p.1.len() + p.2.len() {
                        Some(h)
                    } else {
                        Some(p)
                    }
                }
                (Some(p), None) => Some(p),
                (None, Some(h)) => Some(h),
                (None, None) => None,
            }
        }
        FileKind::PpmImage | FileKind::BmpImage => image::image_exact_v4_forward(data)
            .map(|(m, t)| (TransformId::ImageExactV4, m, t))
            .or_else(|| image::image_exact_v3_forward(data).map(|(m, t)| (TransformId::ImageExactV3, m, t))),
        FileKind::Y4mVideo => video::video_y4m_exact_v4_forward(data).map(|(m, t)| (TransformId::VideoY4mExactV4, m, t)),
        FileKind::LogText => textlog::log_exact_forward(data).map(|(m, t)| (TransformId::LogTemplateSplit, m, t)),
        FileKind::CsvTabular => structured::csv_exact_forward(data).map(|(m, t)| (TransformId::CsvColumnarAlp, m, t)),
        FileKind::JsonlStructured => structured::jsonl_v4_forward(data)
            .map(|(m, t)| (TransformId::JsonlTemplateV4, m, t))
            .or_else(|| structured::jsonl_exact_forward(data).map(|(m, t)| (TransformId::JsonlColumnar, m, t))),
        FileKind::ElfBinary => executable::exe_exact_forward(data).map(|(m, t)| (TransformId::ExeBcjX86Arm, m, t)),
        FileKind::FloatTensor => scientific::float32_exact_forward(data).map(|(m, t)| (TransformId::FloatBytePlane, m, t)),
        FileKind::ObjMesh => scientific::obj_exact_forward(data).map(|(m, t)| (TransformId::ObjVertexDelta, m, t)),
        FileKind::ZipContainer => archive::zip_exact_forward(data).map(|(m, t)| (TransformId::ZipSolidRepack, m, t)),
        _ => None,
    };

    let pkt = pick_best_exact(data, kind, digest, text_hint, candidate);
    Ok(pkt.serialize())
}

pub fn unpack(encoded: &[u8]) -> Result<(Vec<u8>, Sbn2Packet), String> {
    let pkt = Sbn2Packet::deserialize(encoded)?;
    let transformed = decompress_backend(pkt.backend, &pkt.payload, pkt.transformed_len as usize)?;

    let raw = match pkt.transform {
        TransformId::Identity => transformed,
        TransformId::WavPcmLpc => return Err("Legacy WavPcmLpc removed in v3".to_string()),
        TransformId::WavExactV3 => audio::wav_exact_v3_inverse(&pkt.meta, &transformed)?,
        TransformId::WavHybridOpusExactV3 => audio::wav_hybrid_opus_exact_v3_inverse(&pkt.meta, &transformed)?,
        TransformId::ImageExactV3 => image::image_exact_v3_inverse(&pkt.meta, &transformed)?,
        TransformId::ImageNearLosslessV3 => image::image_near_lossless_v3_inverse(&pkt.meta, &transformed)?,
        TransformId::AudioNearLosslessV3 => audio::wav_near_lossless_v3_inverse(&pkt.meta, &transformed)?,
        TransformId::VideoY4mExactV3 => video::video_y4m_exact_v3_inverse(&pkt.meta, &transformed)?,
        TransformId::WavExactV4 => audio::wav_exact_v4_inverse(&pkt.meta, &transformed)?,
        TransformId::WavHybridOpusExactV4 => audio::wav_hybrid_opus_exact_v4_inverse(&pkt.meta, &transformed)?,
        TransformId::ImageExactV4 => image::image_exact_v4_inverse(&pkt.meta, &transformed)?,
        TransformId::VideoY4mExactV4 => video::video_y4m_exact_v4_inverse(&pkt.meta, &transformed)?,
        TransformId::VideoNearLosslessV4 => video::video_y4m_near_lossless_v4_inverse(&pkt.meta, &transformed)?,
        TransformId::JsonlTemplateV4 => structured::jsonl_v4_inverse(&pkt.meta, &transformed)?,
        TransformId::AudioOpusBudget => audio::audio_opus_budget_decode(&pkt.meta, &transformed)?,
        TransformId::ImageYcocgMed => image::ppm_exact_inverse(&pkt.meta, &transformed)?,
        TransformId::ImageWebpBudget => image::image_webp_budget_decode(&pkt.meta, &transformed)?,
        TransformId::LogTemplateSplit => textlog::log_exact_inverse(&pkt.meta, &transformed)?,
        TransformId::CsvColumnarAlp => structured::csv_exact_inverse(&pkt.meta, &transformed)?,
        TransformId::JsonlColumnar => structured::jsonl_exact_inverse(&pkt.meta, &transformed)?,
        TransformId::ExeBcjX86Arm => executable::exe_exact_inverse(&pkt.meta, &transformed)?,
        TransformId::FloatBytePlane => scientific::float32_exact_inverse(&pkt.meta, &transformed)?,
        TransformId::FloatErrorBounded => scientific::float32_eb_budget_inverse(&pkt.meta, &transformed)?,
        TransformId::ObjVertexDelta => scientific::obj_exact_inverse(&pkt.meta, &transformed)?,
        TransformId::ZipSolidRepack => archive::zip_exact_inverse(&pkt.meta, &transformed)?,
        TransformId::VideoAv1OpusBudget => video::video_budget_decode(&pkt.meta, &transformed)?,
        TransformId::ProgressiveLayered => {
            if pkt.meta.len() < 5 {
                return Err("Progressive meta too short".to_string());
            }
            let base_len = u32::from_le_bytes(pkt.meta[1..5].try_into().unwrap()) as usize;
            let webp_base = &pkt.meta[5..5 + base_len];
            let base_ppm = image::image_webp_budget_decode(b"ppm", webp_base)?;
            if base_ppm.len() != transformed.len() {
                return Err("Progressive residual length mismatch".to_string());
            }
            let mut out = Vec::with_capacity(base_ppm.len());
            for i in 0..base_ppm.len() {
                out.push(base_ppm[i].wrapping_add(transformed[i]));
            }
            out
        }
    };

    if pkt.mode == Mode::Exact || pkt.mode == Mode::Progressive {
        let got = hash::sha256(&raw);
        if got != pkt.sha256 {
            return Err(format!(
                "SHA-256 verification failed in {:?} mode for transform {:?}!",
                pkt.mode, pkt.transform
            ));
        }
    }
    Ok((raw, pkt))
}
