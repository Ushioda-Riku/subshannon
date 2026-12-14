//! Automatic file-type & entropy router for SubShannon v2.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FileKind {
    GenericBinary = 0,
    WavAudio = 1,
    Mp3Audio = 2,
    PpmImage = 3,
    PngImage = 4,
    JpegImage = 5,
    Mp4Video = 6,
    ElfBinary = 7,
    PeBinary = 8,
    CsvTabular = 9,
    JsonlStructured = 10,
    LogText = 11,
    SourceCode = 12,
    FloatTensor = 13,
    ObjMesh = 14,
    ZipContainer = 15,
    PdfDocument = 16,
    HighEntropy = 17,
    BmpImage = 18,
    Y4mVideo = 19,
    GzipStream = 20,
}

impl FileKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::GenericBinary),
            1 => Some(Self::WavAudio),
            2 => Some(Self::Mp3Audio),
            3 => Some(Self::PpmImage),
            4 => Some(Self::PngImage),
            5 => Some(Self::JpegImage),
            6 => Some(Self::Mp4Video),
            7 => Some(Self::ElfBinary),
            8 => Some(Self::PeBinary),
            9 => Some(Self::CsvTabular),
            10 => Some(Self::JsonlStructured),
            11 => Some(Self::LogText),
            12 => Some(Self::SourceCode),
            13 => Some(Self::FloatTensor),
            14 => Some(Self::ObjMesh),
            15 => Some(Self::ZipContainer),
            16 => Some(Self::PdfDocument),
            17 => Some(Self::HighEntropy),
            18 => Some(Self::BmpImage),
            19 => Some(Self::Y4mVideo),
            20 => Some(Self::GzipStream),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::GenericBinary => "generic-bin",
            Self::WavAudio => "wav-audio",
            Self::Mp3Audio => "mp3-audio",
            Self::PpmImage => "ppm-image",
            Self::PngImage => "png-image",
            Self::JpegImage => "jpeg-image",
            Self::Mp4Video => "mp4-video",
            Self::ElfBinary => "elf-binary",
            Self::PeBinary => "pe-binary",
            Self::CsvTabular => "csv-tabular",
            Self::JsonlStructured => "jsonl-struct",
            Self::LogText => "log-text",
            Self::SourceCode => "source-code",
            Self::FloatTensor => "float-tensor",
            Self::ObjMesh => "obj-mesh",
            Self::ZipContainer => "zip-container",
            Self::PdfDocument => "pdf-document",
            Self::HighEntropy => "high-entropy",
            Self::BmpImage => "bmp-image",
            Self::Y4mVideo => "y4m-video",
            Self::GzipStream => "gzip-stream",
        }
    }
}

/// Computes order-0 Shannon entropy (bits/byte) over up to 64 KB sampled across the file.
pub fn sample_entropy(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut counts = [0u64; 256];
    let total: u64;
    if data.len() <= 65536 {
        for &b in data {
            counts[b as usize] += 1;
        }
        total = data.len() as u64;
    } else {
        let step = data.len() / 65536;
        let mut n = 0u64;
        let mut idx = 0usize;
        while idx < data.len() && n < 65536 {
            counts[data[idx] as usize] += 1;
            idx += step.max(1);
            n += 1;
        }
        total = n;
    }
    let inv = 1.0 / (total as f64);
    let mut h = 0.0;
    for &c in &counts {
        if c > 0 {
            let p = (c as f64) * inv;
            h -= p * p.log2();
        }
    }
    h
}

pub fn detect_file_kind(data: &[u8], filename: Option<&str>) -> FileKind {
    if data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"WAVE" {
        return FileKind::WavAudio;
    }
    if data.len() >= 8 && &data[0..8] == b"\x89PNG\r\n\x1a\n" {
        return FileKind::PngImage;
    }
    if data.len() >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF {
        return FileKind::JpegImage;
    }
    if data.len() >= 3 && &data[0..2] == b"P6" && data[2].is_ascii_whitespace() {
        return FileKind::PpmImage;
    }
    if data.len() >= 54 && &data[0..2] == b"BM" {
        return FileKind::BmpImage;
    }
    if data.len() >= 10 && &data[0..10] == b"YUV4MPEG2 " {
        return FileKind::Y4mVideo;
    }
    if data.len() >= 12 && &data[4..8] == b"ftyp" {
        return FileKind::Mp4Video;
    }
    if data.len() >= 4 && &data[0..4] == b"\x7fELF" {
        return FileKind::ElfBinary;
    }
    if data.len() >= 64 && &data[0..2] == b"MZ" {
        return FileKind::PeBinary;
    }
    if data.len() >= 4 && &data[0..4] == b"PK\x03\x04" {
        return FileKind::ZipContainer;
    }
    if data.len() >= 10 && data[0] == 0x1F && data[1] == 0x8B && data[2] == 0x08 {
        return FileKind::GzipStream;
    }
    if data.len() >= 5 && &data[0..5] == b"%PDF-" {
        return FileKind::PdfDocument;
    }
    if data.len() >= 6 && &data[0..6] == b"\x93NUMPY" {
        return FileKind::FloatTensor;
    }
    // MP3: ID3 tag or MPEG sync frame
    if (data.len() >= 3 && &data[0..3] == b"ID3")
        || (data.len() >= 2 && data[0] == 0xFF && (data[1] & 0xE0) == 0xE0)
    {
        if filename.map(|f| f.to_ascii_lowercase().ends_with(".mp3")).unwrap_or(true) {
            return FileKind::Mp3Audio;
        }
    }

    if let Some(name) = filename {
        let low = name.to_ascii_lowercase();
        if low.ends_with(".f32") || low.ends_with(".f64") || low.ends_with(".npy") {
            return FileKind::FloatTensor;
        }
        if low.ends_with(".obj") {
            return FileKind::ObjMesh;
        }
        if low.ends_with(".csv") {
            return FileKind::CsvTabular;
        }
        if low.ends_with(".jsonl") || low.ends_with(".ndjson") {
            return FileKind::JsonlStructured;
        }
        if low.ends_with(".log") {
            return FileKind::LogText;
        }
        if low.ends_with(".rs") || low.ends_with(".c") || low.ends_with(".cpp") || low.ends_with(".h")
            || low.ends_with(".py") || low.ends_with(".js") || low.ends_with(".ts") || low.ends_with(".go")
        {
            return FileKind::SourceCode;
        }
    }

    // Check if UTF-8 text
    let check_len = data.len().min(4096);
    if std::str::from_utf8(&data[..check_len]).is_ok() {
        let head = std::str::from_utf8(&data[..check_len]).unwrap_or("");
        let lines: Vec<&str> = head.lines().take(8).collect();
        if lines.len() >= 2 && lines.iter().all(|l| l.trim_start().starts_with('{')) {
            return FileKind::JsonlStructured;
        }
        if lines.len() >= 2 {
            let c0 = lines[0].matches(',').count();
            if c0 >= 2 && lines.iter().skip(1).take(4).all(|l| l.matches(',').count() == c0) {
                return FileKind::CsvTabular;
            }
        }
        if lines.iter().filter(|l| l.starts_with("v ") || l.starts_with("f ")).count() >= 3 {
            return FileKind::ObjMesh;
        }
        if lines.iter().filter(|l| l.contains("INFO") || l.contains("ERROR") || l.contains("WARN") || l.starts_with("202")).count() >= 2 {
            return FileKind::LogText;
        }
        return FileKind::SourceCode;
    }

    // High-entropy detector (random / encrypted)
    let h = sample_entropy(data);
    if h > 7.95 && data.len() >= 4096 {
        return FileKind::HighEntropy;
    }

    FileKind::GenericBinary
}
