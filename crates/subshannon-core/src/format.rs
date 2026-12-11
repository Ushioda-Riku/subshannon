use thiserror::Error;

pub const MAGIC: [u8; 4] = *b"SBSH";
pub const VERSION: u8 = 1;

#[derive(Debug, Error)]
pub enum FormatError {
    #[error("Invalid magic header")]
    InvalidMagic,
    #[error("Unsupported format version: {0}")]
    UnsupportedVersion(u8),
    #[error("Truncated stream")]
    Truncated,
    #[error("Corrupt varint")]
    CorruptVarint,
}

pub fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

pub fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, FormatError> {
    let mut res = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= data.len() {
            return Err(FormatError::Truncated);
        }
        let b = data[*pos];
        *pos += 1;
        res |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(res);
        }
        shift += 7;
        if shift > 63 {
            return Err(FormatError::CorruptVarint);
        }
    }
}
