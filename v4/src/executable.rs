//! Loop 7 & Loop 11: Executable Binary Exact Transform (ELF64 / PE32+ x86_64 & ARM64)
//!
//! Loop 11 Upgrade:
//! - Adds strictly bijective x86_64 `RIP-relative` (`[rip + disp32]`) data/GOT/string reference
//!   conversion (`REX.W 0x48/0x4C` + `0x8B/0x8D/0x89/0x3B` + `ModR/M` with `mod=00, rm=5`)!
//! - Together with `E8` (CALL), `E9` (JMP), `0F 80..=8F` (Jcc), concentrates BOTH function calls
//!   and `.rodata`/GOT references onto identical absolute addresses!

fn parse_elf64_exec_sections(data: &[u8]) -> Option<(u16, Vec<(usize, usize, u64)>)> {
    if data.len() < 64 || &data[0..4] != b"\x7fELF" || data[4] != 2 || data[5] != 1 {
        return None;
    }
    let e_machine = u16::from_le_bytes([data[18], data[19]]);
    let e_shoff = u64::from_le_bytes(data[40..48].try_into().ok()?) as usize;
    let e_shentsize = u16::from_le_bytes([data[58], data[59]]) as usize;
    let e_shnum = u16::from_le_bytes([data[60], data[61]]) as usize;
    if e_shoff == 0 || e_shentsize < 64 || e_shoff + e_shentsize * e_shnum > data.len() {
        return None;
    }
    let mut exec_secs = Vec::new();
    for i in 0..e_shnum {
        let off = e_shoff + i * e_shentsize;
        let sh_type = u32::from_le_bytes(data[off + 4..off + 8].try_into().ok()?);
        let sh_flags = u64::from_le_bytes(data[off + 8..off + 16].try_into().ok()?);
        let sh_addr = u64::from_le_bytes(data[off + 16..off + 24].try_into().ok()?);
        let sh_offset = u64::from_le_bytes(data[off + 24..off + 32].try_into().ok()?) as usize;
        let sh_size = u64::from_le_bytes(data[off + 32..off + 40].try_into().ok()?) as usize;
        if sh_type == 1 && (sh_flags & 4) != 0 && sh_size >= 64 && sh_offset + sh_size <= data.len() {
            exec_secs.push((sh_offset, sh_size, sh_addr));
        }
    }
    if exec_secs.is_empty() {
        None
    } else {
        Some((e_machine, exec_secs))
    }
}

fn parse_pe_exec_sections(data: &[u8]) -> Option<(u16, Vec<(usize, usize, u64)>)> {
    if data.len() < 0x40 || &data[0..2] != b"MZ" {
        return None;
    }
    let pe = u32::from_le_bytes(data[0x3C..0x40].try_into().ok()?) as usize;
    if pe.checked_add(24)? > data.len() || &data[pe..pe + 4] != b"PE\0\0" {
        return None;
    }
    let machine = u16::from_le_bytes([data[pe + 4], data[pe + 5]]);
    if machine != 0x014C && machine != 0x8664 {
        return None;
    }
    let nsec = u16::from_le_bytes([data[pe + 6], data[pe + 7]]) as usize;
    let opt_sz = u16::from_le_bytes([data[pe + 20], data[pe + 21]]) as usize;
    let tbl = pe.checked_add(24)?.checked_add(opt_sz)?;
    if tbl.checked_add(nsec.checked_mul(40)?)? > data.len() {
        return None;
    }
    let mut exec_secs = Vec::new();
    for i in 0..nsec {
        let sh = tbl + i * 40;
        let vaddr = u32::from_le_bytes(data[sh + 12..sh + 16].try_into().ok()?) as u64;
        let raw_sz = u32::from_le_bytes(data[sh + 16..sh + 20].try_into().ok()?) as usize;
        let raw_ptr = u32::from_le_bytes(data[sh + 20..sh + 24].try_into().ok()?) as usize;
        let chars = u32::from_le_bytes(data[sh + 36..sh + 40].try_into().ok()?);
        if (chars & 0x2000_0020) != 0 && raw_sz >= 64 && raw_ptr.checked_add(raw_sz)? <= data.len() {
            exec_secs.push((raw_ptr, raw_sz, vaddr));
        }
    }
    exec_secs.sort_by_key(|&(off, _, _)| off);
    // Reject overlapping sections to guarantee 100% bijective inverse
    let mut clean: Vec<(usize, usize, u64)> = Vec::new();
    let mut prev_end = 0usize;
    for sec in exec_secs {
        if sec.0 >= prev_end {
            prev_end = sec.0 + sec.1;
            clean.push(sec);
        }
    }
    if clean.is_empty() {
        None
    } else {
        Some((62u16, clean)) // Map x86/x86_64 PE to x86 BCJ+RIP+IAT filter
    }
}

/// Strictly bijective x86_64 BCJ + RIP-relative + `FF 15` IAT indirect call transform.
/// Prefix/Opcode/ModR/M bytes are NEVER modified, so forward & inverse visit the exact same offsets!
fn x86_bcj_apply(buf: &mut [u8], base_va: u64, forward: bool) {
    let n = buf.len();
    let mut i = 0usize;
    while i + 5 <= n {
        let b = buf[i];
        if b == 0xE8 || b == 0xE9 {
            let rel = u32::from_le_bytes([buf[i + 1], buf[i + 2], buf[i + 3], buf[i + 4]]);
            let pc = base_va.wrapping_add((i + 5) as u64) as u32;
            let new_val = if forward { rel.wrapping_add(pc) } else { rel.wrapping_sub(pc) };
            buf[i + 1..i + 5].copy_from_slice(&new_val.to_le_bytes());
            i += 5;
        } else if b == 0x0F && i + 6 <= n && (buf[i + 1] & 0xF0) == 0x80 {
            let rel = u32::from_le_bytes([buf[i + 2], buf[i + 3], buf[i + 4], buf[i + 5]]);
            let pc = base_va.wrapping_add((i + 6) as u64) as u32;
            let new_val = if forward { rel.wrapping_add(pc) } else { rel.wrapping_sub(pc) };
            buf[i + 2..i + 6].copy_from_slice(&new_val.to_le_bytes());
            i += 6;
        } else if b == 0xFF && i + 6 <= n && (buf[i + 1] == 0x15 || buf[i + 1] == 0x25) {
            // x86_64 CALL/JMP [rip + disp32] (Windows IAT import thunks!)
            let rel = u32::from_le_bytes([buf[i + 2], buf[i + 3], buf[i + 4], buf[i + 5]]);
            let pc = base_va.wrapping_add((i + 6) as u64) as u32;
            let new_val = if forward { rel.wrapping_add(pc) } else { rel.wrapping_sub(pc) };
            buf[i + 2..i + 6].copy_from_slice(&new_val.to_le_bytes());
            i += 6;
        } else if (b == 0x48 || b == 0x4C)
            && i + 7 <= n
            && matches!(buf[i + 1], 0x8B | 0x8D | 0x89 | 0x3B | 0x39)
            && (buf[i + 2] & 0xC7) == 0x05
        {
            // REX.W + MOV/LEA/CMP + ModR/M(mod=00, rm=5) => [rip + disp32]
            let rel = u32::from_le_bytes([buf[i + 3], buf[i + 4], buf[i + 5], buf[i + 6]]);
            let pc = base_va.wrapping_add((i + 7) as u64) as u32;
            let new_val = if forward { rel.wrapping_add(pc) } else { rel.wrapping_sub(pc) };
            buf[i + 3..i + 7].copy_from_slice(&new_val.to_le_bytes());
            i += 7;
        } else {
            i += 1;
        }
    }
}

fn arm64_bcj_apply(buf: &mut [u8], base_va: u64, forward: bool) {
    let n_inst = buf.len() / 4;
    for idx in 0..n_inst {
        let off = idx * 4;
        let mut inst = u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
        let pc = base_va.wrapping_add((idx as u64) * 4);
        if (inst & 0x7C00_0000) == 0x1400_0000 {
            let imm26 = inst & 0x03FF_FFFF;
            let pc_words = (pc >> 2) as u32;
            let new26 = if forward {
                imm26.wrapping_add(pc_words)
            } else {
                imm26.wrapping_sub(pc_words)
            } & 0x03FF_FFFF;
            inst = (inst & 0xFC00_0000) | new26;
        } else if (inst & 0x9F00_0000) == 0x9000_0000 {
            let immlo = (inst >> 29) & 0x3;
            let immhi = (inst >> 5) & 0x7_FFFF;
            let imm21 = (immhi << 2) | immlo;
            let pc_page = (pc >> 12) as u32;
            let new21 = if forward {
                imm21.wrapping_add(pc_page)
            } else {
                imm21.wrapping_sub(pc_page)
            } & 0x1F_FFFF;
            inst = (inst & 0x9F00_001F) | ((new21 & 0x3) << 29) | (((new21 >> 2) & 0x7_FFFF) << 5);
        }
        buf[off..off + 4].copy_from_slice(&inst.to_le_bytes());
    }
}

pub fn exe_exact_forward(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let (machine, sections) = parse_elf64_exec_sections(data).or_else(|| parse_pe_exec_sections(data))?;
    if machine != 62 && machine != 183 {
        return None;
    }
    let mut out = data.to_vec();
    let mut meta = Vec::with_capacity(4 + sections.len() * 24);
    meta.extend_from_slice(&machine.to_le_bytes());
    meta.extend_from_slice(&(sections.len() as u16).to_le_bytes());
    for &(off, len, vaddr) in &sections {
        if machine == 62 {
            x86_bcj_apply(&mut out[off..off + len], vaddr, true);
        } else {
            arm64_bcj_apply(&mut out[off..off + len], vaddr, true);
        }
        meta.extend_from_slice(&(off as u64).to_le_bytes());
        meta.extend_from_slice(&(len as u64).to_le_bytes());
        meta.extend_from_slice(&vaddr.to_le_bytes());
    }
    Some((meta, out))
}

pub fn exe_exact_inverse(meta: &[u8], transformed: &[u8]) -> Result<Vec<u8>, String> {
    if meta.len() < 4 {
        return Err("EXE meta too short".to_string());
    }
    let machine = u16::from_le_bytes([meta[0], meta[1]]);
    let n_sec = u16::from_le_bytes([meta[2], meta[3]]) as usize;
    if meta.len() < 4 + n_sec * 24 {
        return Err("EXE meta truncated".to_string());
    }
    let mut out = transformed.to_vec();
    let mut pos = 4usize;
    for _ in 0..n_sec {
        let off = u64::from_le_bytes(meta[pos..pos + 8].try_into().unwrap()) as usize;
        let len = u64::from_le_bytes(meta[pos + 8..pos + 16].try_into().unwrap()) as usize;
        let vaddr = u64::from_le_bytes(meta[pos + 16..pos + 24].try_into().unwrap());
        pos += 24;
        if off + len > out.len() {
            return Err("EXE section out of bounds".to_string());
        }
        if machine == 62 {
            x86_bcj_apply(&mut out[off..off + len], vaddr, false);
        } else if machine == 183 {
            arm64_bcj_apply(&mut out[off..off + len], vaddr, false);
        } else {
            return Err("Unknown EXE machine".to_string());
        }
    }
    Ok(out)
}
