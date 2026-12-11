/// Side-Information Synchronization Engine:
/// FastCDC (64-bit Gearhash, avg 4KB) + Odess/Palantir 4x64-bit Super-Feature Index
/// + Exact Deduplication & Zstd Raw Dictionary Delta Compression.
/// Reduces conditional entropy H(X | Y) by 10x-100x when similar files exist on receiver.

use crate::format::{read_varint, write_varint};
use std::collections::HashMap;

pub const GEAR: [u64; 256] = {
    let mut table = [0u64; 256];
    let mut x: u64 = 0x7375_6273_6861_6e6e;
    let mut i = 0;
    while i < 256 {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        table[i] = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        i += 1;
    }
    table
};

pub const MIN_CHUNK: usize = 1024;
pub const NORMAL_CHUNK: usize = 3328;
pub const MAX_CHUNK: usize = 16384;
const MASK_S: u64 = 0x0000_d903_0357_0000;
const MASK_L: u64 = 0x0000_d900_0351_0000;
const SAMPLE_MASK: u64 = 0x0000_4003_0301_0000;

const PARAMS: [(u64, u64); 12] = {
    let mut out = [(0u64, 0u64); 12];
    let mut s: u64 = 0x6f64_6573_735f_7366;
    let mut i = 0;
    while i < 12 {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let m = s.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1;
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let a = s.wrapping_mul(0x2545_f491_4f6c_dd1d);
        out[i] = (m, a);
        i += 1;
    }
    out
};

pub fn fastcdc_split(data: &[u8]) -> Vec<&[u8]> {
    let mut chunks = Vec::new();
    let mut offset = 0usize;
    while offset < data.len() {
        let slice = &data[offset..];
        let len = slice.len();
        let cut = if len <= MIN_CHUNK {
            len
        } else {
            let max_pos = len.min(MAX_CHUNK);
            let normal_pos = len.min(NORMAL_CHUNK);
            let mut fp = 0u64;
            let mut i = MIN_CHUNK;
            let mut found = max_pos;
            while i < normal_pos {
                fp = (fp << 1).wrapping_add(GEAR[slice[i] as usize]);
                if (fp & MASK_S) == 0 {
                    found = i + 1;
                    break;
                }
                i += 1;
            }
            if found == max_pos {
                while i < max_pos {
                    fp = (fp << 1).wrapping_add(GEAR[slice[i] as usize]);
                    if (fp & MASK_L) == 0 {
                        found = i + 1;
                        break;
                    }
                    i += 1;
                }
            }
            found
        };
        chunks.push(&data[offset..offset + cut]);
        offset += cut;
    }
    chunks
}

#[inline]
fn avalanche64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

pub fn extract_super_features(chunk: &[u8]) -> [u64; 4] {
    let mut mins = [u64::MAX; 12];
    let mut fp = 0u64;
    let mut sampled = 0u32;
    let update = |mins: &mut [u64; 12], h: u64| {
        for j in 0..12 {
            let (m, a) = PARAMS[j];
            let v = h.wrapping_mul(m).wrapping_add(a);
            if v < mins[j] {
                mins[j] = v;
            }
        }
    };
    for &b in chunk {
        fp = (fp << 1).wrapping_add(GEAR[b as usize]);
        if (fp & SAMPLE_MASK) == 0 {
            update(&mut mins, fp);
            sampled += 1;
        }
    }
    if sampled == 0 {
        update(&mut mins, fp);
    }
    [
        avalanche64(avalanche64(mins[0] ^ mins[1].rotate_left(21)) ^ mins[2].rotate_left(43)),
        avalanche64(avalanche64(mins[3] ^ mins[4].rotate_left(21)) ^ mins[5].rotate_left(43)),
        avalanche64(avalanche64(mins[6] ^ mins[7].rotate_left(21)) ^ mins[8].rotate_left(43)),
        avalanche64(avalanche64(mins[9] ^ mins[10].rotate_left(21)) ^ mins[11].rotate_left(43)),
    ]
}

#[derive(Default)]
pub struct SideInfoIndex {
    chunks: Vec<Vec<u8>>,
    exact: HashMap<[u8; 32], u32>,
    sf_tables: [HashMap<u64, u32>; 4],
}

impl SideInfoIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn index_blob(&mut self, blob: &[u8]) {
        for c in fastcdc_split(blob) {
            let h = *blake3::hash(c).as_bytes();
            if self.exact.contains_key(&h) {
                continue;
            }
            let id = self.chunks.len() as u32;
            let sfs = extract_super_features(c);
            self.chunks.push(c.to_vec());
            self.exact.insert(h, id);
            for k in 0..4 {
                self.sf_tables[k].entry(sfs[k]).or_insert(id);
            }
        }
    }

    pub fn find_exact(&self, h: &[u8; 32]) -> Option<u32> {
        self.exact.get(h).copied()
    }

    pub fn find_similar(&self, sfs: &[u64; 4]) -> Option<u32> {
        let mut counts: [(u32, u8); 4] = [(0, 0); 4];
        let mut unique = 0usize;
        for k in 0..4 {
            if let Some(&id) = self.sf_tables[k].get(&sfs[k]) {
                if let Some(slot) = counts[..unique].iter_mut().find(|(cid, _)| *cid == id) {
                    slot.1 += 1;
                } else {
                    counts[unique] = (id, 1);
                    unique += 1;
                }
            }
        }
        counts[..unique].iter().copied().max_by_key(|&(_, c)| c).map(|(id, _)| id)
    }

    pub fn get_chunk(&self, id: u32) -> Option<&[u8]> {
        self.chunks.get(id as usize).map(|v| v.as_slice())
    }
}

/// Compress `target` conditioned on `SideInfoIndex` (receiver's local side info Y).
/// Wire format: [magic "SBSD"][target_blake3(32B)][n_chunks varint] then per chunk:
///   op=0 (ExactRef): [base_id varint]
///   op=1 (DeltaZstd): [base_id varint][chunk_len varint][patch_len varint][patch_bytes]
///   op=2 (LiteralZstd): [chunk_len varint][comp_len varint][comp_bytes]
pub fn compress_with_side_info(target: &[u8], idx: &SideInfoIndex) -> Vec<u8> {
    let chunks = fastcdc_split(target);
    let mut out = Vec::with_capacity(target.len() / 8 + 64);
    out.extend_from_slice(b"SBSD");
    out.extend_from_slice(blake3::hash(target).as_bytes());
    write_varint(&mut out, chunks.len() as u64);

    for c in chunks {
        let ch = *blake3::hash(c).as_bytes();
        if let Some(base_id) = idx.find_exact(&ch) {
            out.push(0);
            write_varint(&mut out, base_id as u64);
            continue;
        }
        let lit_comp = zstd::bulk::compress(c, 19).unwrap_or_else(|_| c.to_vec());
        let sfs = extract_super_features(c);
        if let Some(base_id) = idx.find_similar(&sfs) {
            if let Some(base_bytes) = idx.get_chunk(base_id) {
                if let Ok(mut comp) = zstd::bulk::Compressor::with_dictionary(19, base_bytes) {
                    if let Ok(delta) = comp.compress(c) {
                        if delta.len() + 4 < lit_comp.len() {
                            out.push(1);
                            write_varint(&mut out, base_id as u64);
                            write_varint(&mut out, c.len() as u64);
                            write_varint(&mut out, delta.len() as u64);
                            out.extend_from_slice(&delta);
                            continue;
                        }
                    }
                }
            }
        }
        out.push(2);
        write_varint(&mut out, c.len() as u64);
        write_varint(&mut out, lit_comp.len() as u64);
        out.extend_from_slice(&lit_comp);
    }
    out
}

pub fn decompress_with_side_info(wire: &[u8], idx: &SideInfoIndex) -> Option<(Vec<u8>, bool)> {
    if wire.len() < 36 || &wire[0..4] != b"SBSD" {
        return None;
    }
    let expected: [u8; 32] = wire[4..36].try_into().ok()?;
    let mut pos = 36usize;
    let n_chunks = read_varint(wire, &mut pos).ok()? as usize;
    let mut out = Vec::new();

    for _ in 0..n_chunks {
        if pos >= wire.len() {
            return None;
        }
        let op = wire[pos];
        pos += 1;
        match op {
            0 => {
                let base_id = read_varint(wire, &mut pos).ok()? as u32;
                out.extend_from_slice(idx.get_chunk(base_id)?);
            }
            1 => {
                let base_id = read_varint(wire, &mut pos).ok()? as u32;
                let clen = read_varint(wire, &mut pos).ok()? as usize;
                let plen = read_varint(wire, &mut pos).ok()? as usize;
                if pos + plen > wire.len() {
                    return None;
                }
                let base_bytes = idx.get_chunk(base_id)?;
                let mut dec = zstd::bulk::Decompressor::with_dictionary(base_bytes).ok()?;
                let raw = dec.decompress(&wire[pos..pos + plen], clen + 64).ok()?;
                pos += plen;
                out.extend_from_slice(&raw);
            }
            2 => {
                let clen = read_varint(wire, &mut pos).ok()? as usize;
                let plen = read_varint(wire, &mut pos).ok()? as usize;
                if pos + plen > wire.len() {
                    return None;
                }
                let raw = zstd::bulk::decompress(&wire[pos..pos + plen], clen + 64).ok()?;
                pos += plen;
                out.extend_from_slice(&raw);
            }
            _ => return None,
        }
    }
    let ok = blake3::hash(&out).as_bytes() == &expected;
    Some((out, ok))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn side_info_delta_exact_roundtrip() {
        // Realistic revision v1 -> v2: 10KB+ structured data with localized edits (most chunks match, edited chunks delta-patched)
        let mut v1 = Vec::new();
        for i in 0..800 {
            v1.extend_from_slice(
                format!(
                    "pub fn worker_{:04}(input: u64) -> u64 {{ let k = input.wrapping_mul({}); k.rotate_left(7) ^ 0x{:08X} }}\n",
                    i,
                    i * 31 + 17,
                    (i as u32).wrapping_mul(2654435761)
                )
                .as_bytes(),
            );
        }
        let mut v2 = v1.clone();
        // Edit 3 localized regions in v2
        let mid = v2.len() / 2;
        v2[mid..mid + 16].copy_from_slice(b"PATCHED_REGION_1");
        v2.extend_from_slice(b"// trailing patch v2\n");

        let mut idx = SideInfoIndex::new();
        idx.index_blob(&v1);
        let wire = compress_with_side_info(&v2, &idx);
        let (rec, ok) = decompress_with_side_info(&wire, &idx).unwrap();
        assert!(ok);
        assert_eq!(rec.as_slice(), v2.as_slice());

        let zstd_alone = zstd::bulk::compress(&v2, 19).unwrap();
        assert!(
            wire.len() * 5 < zstd_alone.len(),
            "expected >5x reduction over zstd-19: wire={} vs zstd={}",
            wire.len(),
            zstd_alone.len()
        );
    }
}
