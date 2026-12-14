use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;
use subshannon::container::{Mode, Sbn2Packet};
use subshannon::{PackOptions, hash, pack, unpack, unpack_base_only};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: subshannon <pack|unpack|verify|info> <input> [output] [--mode exact|budget|progressive|near-lossless] [--bps 32000] [--tau 1]");
        std::process::exit(1);
    }
    let cmd = args[1].as_str();
    match cmd {
        "pack" => {
            if args.len() < 4 {
                eprintln!("Usage: subshannon pack <input> <output> [--mode exact|budget|progressive|near-lossless] [--bps 32000] [--tau 1]");
                std::process::exit(1);
            }
            let input = &args[2];
            let output = &args[3];
            let mut opts = PackOptions::default();
            let mut split_bytes: usize = 0;
            let mut i = 4;
            while i < args.len() {
                match args[i].as_str() {
                    "--mode" if i + 1 < args.len() => {
                        opts.mode = match args[i + 1].as_str() {
                            "exact" => Mode::Exact,
                            "budget" => Mode::Budget,
                            "progressive" => Mode::Progressive,
                            "near-lossless" | "nl" => Mode::NearLossless,
                            other => {
                                eprintln!("Unknown mode: {}", other);
                                std::process::exit(1);
                            }
                        };
                        i += 2;
                    }
                    "--bps" if i + 1 < args.len() => {
                        opts.budget_bps = args[i + 1].parse().unwrap_or(32_000);
                        i += 2;
                    }
                    "--tau" if i + 1 < args.len() => {
                        opts.near_lossless_tau = args[i + 1].parse().unwrap_or(1).clamp(1, 64);
                        i += 2;
                    }
                    "--split-mb" if i + 1 < args.len() => {
                        let mb: usize = args[i + 1].parse().unwrap_or(0);
                        split_bytes = mb.saturating_mul(1_000_000);
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            let data = fs::read(input).expect("read input");
            let t0 = Instant::now();
            let packed = pack(&data, Some(input), &opts).expect("pack failed");
            let dt = t0.elapsed();
            if split_bytes > 0 && packed.len() > split_bytes {
                let mut part_idx = 1usize;
                for chunk in packed.chunks(split_bytes) {
                    let part_path = format!("{}.part{:03}", output, part_idx);
                    fs::write(&part_path, chunk).expect("write split part");
                    part_idx += 1;
                }
            } else {
                fs::write(output, &packed).expect("write output");
            }
            let pkt = Sbn2Packet::deserialize(&packed).unwrap();
            let ratio = if data.is_empty() { 100.0 } else { (packed.len() as f64 / data.len() as f64) * 100.0 };
            println!(
                "PACK ok | mode={:?} kind={} transform={} backend={} | {} -> {} B ({:.2}%) | {:.1} ms",
                pkt.mode,
                pkt.kind.name(),
                pkt.transform.name(),
                pkt.backend.name(),
                data.len(),
                packed.len(),
                ratio,
                dt.as_secs_f64() * 1000.0
            );
        }
        "unpack" => {
            if args.len() < 4 {
                eprintln!("Usage: subshannon unpack <input.sbn2> <output> [--extract-base]");
                std::process::exit(1);
            }
            let base_only = args.iter().skip(4).any(|a| a == "--extract-base");
            let in_path = &args[2];
            let encoded = if let Some(idx) = in_path.rfind(".part") {
                let base_prefix = &in_path[..idx];
                let mut joined = Vec::new();
                let mut p = 1usize;
                loop {
                    let cand = format!("{}.part{:03}", base_prefix, p);
                    if Path::new(&cand).exists() {
                        joined.extend_from_slice(&fs::read(&cand).expect("read split part"));
                        p += 1;
                    } else {
                        break;
                    }
                }
                if joined.is_empty() {
                    fs::read(in_path).expect("read encoded")
                } else {
                    joined
                }
            } else {
                fs::read(in_path).expect("read encoded")
            };
            let t0 = Instant::now();
            let (raw, pkt) = if base_only {
                unpack_base_only(&encoded).expect("unpack base failed")
            } else {
                unpack(&encoded).expect("unpack failed")
            };
            let dt = t0.elapsed();
            fs::write(&args[3], &raw).expect("write decoded");
            println!(
                "UNPACK ok | mode={:?} base_only={} kind={} transform={} backend={} | {} -> {} B | {:.1} ms",
                pkt.mode,
                base_only,
                pkt.kind.name(),
                pkt.transform.name(),
                pkt.backend.name(),
                encoded.len(),
                raw.len(),
                dt.as_secs_f64() * 1000.0
            );
        }
        "verify" => {
            if args.len() < 4 {
                eprintln!("Usage: subshannon verify <original> <packed.sbn2>");
                std::process::exit(1);
            }
            let orig = fs::read(&args[2]).expect("read orig");
            let enc = fs::read(&args[3]).expect("read enc");
            let (dec, pkt) = unpack(&enc).expect("unpack failed");
            if orig == dec && hash::sha256(&orig) == pkt.sha256 {
                println!("VERIFY EXACT PASS ({} B, sha256={})", orig.len(), hash::hex_digest(&pkt.sha256));
            } else {
                eprintln!("VERIFY MISMATCH (orig={} B, dec={} B)", orig.len(), dec.len());
                std::process::exit(2);
            }
        }
        "info" => {
            let enc = fs::read(&args[2]).expect("read enc");
            let pkt = Sbn2Packet::deserialize(&enc).expect("deserialize");
            let path = Path::new(&args[2]).file_name().unwrap().to_string_lossy();
            println!(
                "{}: mode={:?} kind={} transform={} backend={} orig={} B packed={} B sha256={}",
                path,
                pkt.mode,
                pkt.kind.name(),
                pkt.transform.name(),
                pkt.backend.name(),
                pkt.orig_len,
                enc.len(),
                hash::hex_digest(&pkt.sha256)
            );
        }
        _ => {
            eprintln!("Unknown command: {}", cmd);
            std::process::exit(1);
        }
    }
}
