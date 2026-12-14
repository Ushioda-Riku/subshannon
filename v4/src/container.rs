//! SubShannon v3 (.sbn2) binary container format.
//! Supports Exact, Budget, Progressive (Base + Exact Residual), and NearLossless (Closed-Loop tau) modes.

use crate::detect::FileKind;
use crate::entropy::BackendId;

pub const MAGIC: &[u8; 4] = b"SBN2";
pub const VERSION: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    Exact = 0,
    Budget = 1,
    Progressive = 2,
    NearLossless = 3,
}

impl Mode {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Exact),
            1 => Some(Self::Budget),
            2 => Some(Self::Progressive),
            3 => Some(Self::NearLossless),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TransformId {
    Identity = 0,
    WavPcmLpc = 1,
    AudioOpusBudget = 2,
    ImageYcocgMed = 3,
    ImageWebpBudget = 4,
    LogTemplateSplit = 5,
    CsvColumnarAlp = 6,
    JsonlColumnar = 7,
    ExeBcjX86Arm = 8,
    FloatBytePlane = 9,
    FloatErrorBounded = 10,
    ObjVertexDelta = 11,
    ZipSolidRepack = 12,
    VideoAv1OpusBudget = 13,
    ProgressiveLayered = 14,
    WavExactV3 = 15,
    ImageExactV3 = 16,
    VideoY4mExactV3 = 17,
    WavHybridOpusExactV3 = 18,
    ImageNearLosslessV3 = 19,
    AudioNearLosslessV3 = 20,
    WavExactV4 = 21,
    WavHybridOpusExactV4 = 22,
    ImageExactV4 = 23,
    VideoY4mExactV4 = 24,
    VideoNearLosslessV4 = 25,
    JsonlTemplateV4 = 26,
    GzipPreflate = 27,
    PdfExact = 28,
    PngExact = 29,
    ImageWaveletProg = 30,
    Mp4Exact = 31,
    BinaryStride = 32,
    FloatProgressive = 33,
}

impl TransformId {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Identity),
            1 => Some(Self::WavPcmLpc),
            2 => Some(Self::AudioOpusBudget),
            3 => Some(Self::ImageYcocgMed),
            4 => Some(Self::ImageWebpBudget),
            5 => Some(Self::LogTemplateSplit),
            6 => Some(Self::CsvColumnarAlp),
            7 => Some(Self::JsonlColumnar),
            8 => Some(Self::ExeBcjX86Arm),
            9 => Some(Self::FloatBytePlane),
            10 => Some(Self::FloatErrorBounded),
            11 => Some(Self::ObjVertexDelta),
            12 => Some(Self::ZipSolidRepack),
            13 => Some(Self::VideoAv1OpusBudget),
            14 => Some(Self::ProgressiveLayered),
            15 => Some(Self::WavExactV3),
            16 => Some(Self::ImageExactV3),
            17 => Some(Self::VideoY4mExactV3),
            18 => Some(Self::WavHybridOpusExactV3),
            19 => Some(Self::ImageNearLosslessV3),
            20 => Some(Self::AudioNearLosslessV3),
            21 => Some(Self::WavExactV4),
            22 => Some(Self::WavHybridOpusExactV4),
            23 => Some(Self::ImageExactV4),
            24 => Some(Self::VideoY4mExactV4),
            25 => Some(Self::VideoNearLosslessV4),
            26 => Some(Self::JsonlTemplateV4),
            27 => Some(Self::GzipPreflate),
            28 => Some(Self::PdfExact),
            29 => Some(Self::PngExact),
            30 => Some(Self::ImageWaveletProg),
            31 => Some(Self::Mp4Exact),
            32 => Some(Self::BinaryStride),
            33 => Some(Self::FloatProgressive),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::WavPcmLpc => "wav-ms-lpc",
            Self::AudioOpusBudget => "audio-opus-budget",
            Self::ImageYcocgMed => "img-ycocg-med",
            Self::ImageWebpBudget => "img-webp-budget",
            Self::LogTemplateSplit => "log-template-split",
            Self::CsvColumnarAlp => "csv-col-alp",
            Self::JsonlColumnar => "jsonl-columnar",
            Self::ExeBcjX86Arm => "exe-bcj-x86-arm",
            Self::FloatBytePlane => "float-byteplane",
            Self::FloatErrorBounded => "float-sz-eb",
            Self::ObjVertexDelta => "obj-vertex-delta",
            Self::ZipSolidRepack => "zip-solid-repack",
            Self::VideoAv1OpusBudget => "video-av1-budget",
            Self::ProgressiveLayered => "progressive-layered",
            Self::WavExactV3 => "wav-v3-ldlt-rc",
            Self::ImageExactV3 => "img-v3-wp-rc",
            Self::VideoY4mExactV3 => "vid-v3-y4m-mc",
            Self::WavHybridOpusExactV3 => "wav-v3-opus128-hybrid",
            Self::ImageNearLosslessV3 => "img-v3-nearlossless",
            Self::AudioNearLosslessV3 => "wav-v3-nearlossless",
            Self::WavExactV4 => "wav-v4-q24-sac",
            Self::WavHybridOpusExactV4 => "wav-v4-opus128-q24",
            Self::ImageExactV4 => "img-v4-subgreen-2drc",
            Self::VideoY4mExactV4 => "vid-v4-y4m-2drc",
            Self::VideoNearLosslessV4 => "vid-v4-nearlossless",
            Self::JsonlTemplateV4 => "jsonl-v4-col-utfalias",
            Self::GzipPreflate => "gzip-preflate-exact",
            Self::PdfExact => "pdf-preflate-solid",
            Self::PngExact => "png-preflate-exact",
            Self::ImageWaveletProg => "img-wavelet-prog",
            Self::Mp4Exact => "mp4-isobmff-exact",
            Self::BinaryStride => "bin-stride-plane",
            Self::FloatProgressive => "float-bf16-prog",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Sbn2Packet {
    pub mode: Mode,
    pub kind: FileKind,
    pub transform: TransformId,
    pub backend: BackendId,
    pub orig_len: u64,
    pub transformed_len: u64,
    pub sha256: [u8; 32],
    pub meta: Vec<u8>,
    pub payload: Vec<u8>,
}

impl Sbn2Packet {
    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.meta.len() + self.payload.len());
        out.extend_from_slice(MAGIC);
        out.push(VERSION);
        out.push(self.mode as u8);
        out.push(self.kind as u8);
        out.push(self.transform as u8);
        out.push(self.backend as u8);
        out.extend_from_slice(&self.orig_len.to_le_bytes());
        out.extend_from_slice(&self.transformed_len.to_le_bytes());
        out.extend_from_slice(&self.sha256);
        out.extend_from_slice(&(self.meta.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.meta);
        out.extend_from_slice(&(self.payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.payload);
        out
    }

    pub fn deserialize(data: &[u8]) -> Result<Self, String> {
        if data.len() < 4 + 5 + 8 + 8 + 32 + 4 + 8 {
            return Err("SBN2 file too short".to_string());
        }
        if &data[0..4] != MAGIC {
            return Err("Invalid SBN2 magic bytes".to_string());
        }
        if data[4] != VERSION {
            return Err(format!("Unsupported SBN2 version {}", data[4]));
        }
        let mode = Mode::from_u8(data[5]).ok_or("Invalid mode")?;
        let kind = FileKind::from_u8(data[6]).ok_or("Invalid file kind")?;
        let transform = TransformId::from_u8(data[7]).ok_or("Invalid transform id")?;
        let backend = BackendId::from_u8(data[8]).ok_or("Invalid backend id")?;
        let orig_len = u64::from_le_bytes(data[9..17].try_into().unwrap());
        let transformed_len = u64::from_le_bytes(data[17..25].try_into().unwrap());
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&data[25..57]);
        let meta_len = u32::from_le_bytes(data[57..61].try_into().unwrap()) as usize;
        let mut pos = 61usize;
        if data.len() < pos + meta_len + 8 {
            return Err("SBN2 truncated metadata".to_string());
        }
        let meta = data[pos..pos + meta_len].to_vec();
        pos += meta_len;
        let payload_len = u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if data.len() < pos + payload_len {
            return Err("SBN2 truncated payload".to_string());
        }
        let payload = data[pos..pos + payload_len].to_vec();
        Ok(Self {
            mode,
            kind,
            transform,
            backend,
            orig_len,
            transformed_len,
            sha256,
            meta,
            payload,
        })
    }
}
