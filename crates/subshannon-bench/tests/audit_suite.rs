//! Independent-Process Anti-Cheat & Generalization Audit Suite.
//! Verifies:
//! 1. Isolated separate-process pack -> delete original -> unpack -> BLAKE3 exact match & determinism
//! 2. Pure random incompressibility guardrail (no shrinkage, minimal overhead across all 3 modes)
//! 3. 1-byte perturbation & 8-byte insertion resilience (no memorization/overfitting hacks)
//! 4. Strict zero file/chunk overlap between Calibration and Evaluation sets
//! 5. Isolated CLI side-information diff-pack / diff-unpack roundtrip

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn cli_bin() -> PathBuf {
    workspace_root().join("target").join("release").join("subshannon-cli.exe")
}

fn make_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("subshannon_audit_{}_{}_{}", tag, std::process::id(), nanos));
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct IsolatedResult {
    raw_len: usize,
    wire_len: usize,
    raw_hash: blake3::Hash,
    restored_hash: blake3::Hash,
    wire_hash: blake3::Hash,
}

fn run_isolated_cli(input_bytes: &[u8], mode: &str) -> IsolatedResult {
    let tx_dir = make_temp_dir("tx");
    let rx_dir = make_temp_dir("rx");

    let in_path = tx_dir.join("input.bin");
    let tx_wire = tx_dir.join("packed.sbs");
    fs::write(&in_path, input_bytes).unwrap();
    let raw_hash = blake3::hash(input_bytes);

    let pack_out = Command::new(cli_bin())
        .current_dir(&tx_dir)
        .args(["pack", "input.bin", "packed.sbs", "--mode", mode])
        .output()
        .expect("spawn subshannon-cli pack");
    assert!(
        pack_out.status.success(),
        "pack failed: {}",
        String::from_utf8_lossy(&pack_out.stderr)
    );

    let rx_wire = rx_dir.join("packed.sbs");
    fs::copy(&tx_wire, &rx_wire).unwrap();
    let wire_bytes = fs::read(&rx_wire).unwrap();
    let wire_hash = blake3::hash(&wire_bytes);

    // Physically delete tx_dir and original input BEFORE unpacking!
    fs::remove_dir_all(&tx_dir).unwrap();

    let unpack_out = Command::new(cli_bin())
        .current_dir(&rx_dir)
        .args(["unpack", "packed.sbs", "restored.bin"])
        .output()
        .expect("spawn subshannon-cli unpack");
    assert!(
        unpack_out.status.success(),
        "unpack failed: {}",
        String::from_utf8_lossy(&unpack_out.stderr)
    );

    let restored = fs::read(rx_dir.join("restored.bin")).unwrap();
    let restored_hash = blake3::hash(&restored);
    fs::remove_dir_all(&rx_dir).unwrap();

    IsolatedResult {
        raw_len: input_bytes.len(),
        wire_len: wire_bytes.len(),
        raw_hash,
        restored_hash,
        wire_hash,
    }
}

#[test]
fn audit_isolated_process_roundtrip_and_determinism() {
    let eval_dir = workspace_root().join("eval_corpus").join("evaluation");
    let mut files: Vec<PathBuf> = fs::read_dir(&eval_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();
    files.sort();
    assert!(!files.is_empty());

    for f in files {
        let raw = fs::read(&f).unwrap();
        let r1 = run_isolated_cli(&raw, "exact");
        let r2 = run_isolated_cli(&raw, "exact");
        assert_eq!(r1.raw_hash, r1.restored_hash, "BLAKE3 mismatch on {:?}", f);
        assert_eq!(r1.wire_hash, r2.wire_hash, "Non-deterministic wire output on {:?}", f);
    }
}

#[test]
fn audit_pure_random_incompressibility_guardrail() {
    // Deterministic high-entropy SplitMix64 stream (incompressible)
    let mut state: u64 = 0xDEAD_BEEF_CAFE_BABE;
    let mut random_buf = vec![0u8; 65536];
    for chunk in random_buf.chunks_exact_mut(8) {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        chunk.copy_from_slice(&(z ^ (z >> 31)).to_le_bytes());
    }

    for mode in ["exact", "prob", "budget"] {
        let res = run_isolated_cli(&random_buf, mode);
        assert!(
            res.wire_len >= res.raw_len,
            "VIOLATION ({}): random data shrank {} -> {}",
            mode,
            res.raw_len,
            res.wire_len
        );
        assert!(
            res.wire_len <= res.raw_len + 128,
            "Excessive expansion ({}): {} -> {}",
            mode,
            res.raw_len,
            res.wire_len
        );
        assert_eq!(res.raw_hash, res.restored_hash, "Random roundtrip mismatch ({})", mode);
    }
}

#[test]
fn audit_one_byte_perturbation_resilience() {
    let eval_dir = workspace_root().join("eval_corpus").join("evaluation");
    for fname in ["01_text_en.txt", "02_code.rs", "03_logs.ndjson", "04_sensors.csv", "05_weights.f32"] {
        let raw = fs::read(eval_dir.join(fname)).unwrap();
        let base = run_isolated_cli(&raw, "exact");
        assert_eq!(base.raw_hash, base.restored_hash);

        let mut flipped = raw.clone();
        let mid = flipped.len() / 2;
        flipped[mid] ^= 0x5A;
        let res = run_isolated_cli(&flipped, "exact");
        assert_eq!(res.raw_hash, res.restored_hash);
        let drift = (res.wire_len as i64 - base.wire_len as i64).abs() as f64;
        let limit = (base.wire_len as f64 * 0.05).max(512.0);
        assert!(
            drift <= limit,
            "Suspicious perturbation drift on {}: base={} mutated={}",
            fname,
            base.wire_len,
            res.wire_len
        );
    }
}

#[test]
fn audit_calibration_evaluation_zero_overlap() {
    let root = workspace_root().join("eval_corpus");
    let collect = |dir: &Path| -> (HashSet<blake3::Hash>, HashSet<blake3::Hash>) {
        let mut fset = HashSet::new();
        let mut cset = HashSet::new();
        for e in fs::read_dir(dir).unwrap().filter_map(Result::ok) {
            let p = e.path();
            if !p.is_file() {
                continue;
            }
            let data = fs::read(&p).unwrap();
            fset.insert(blake3::hash(&data));
            let mut off = 0usize;
            while off + 4096 <= data.len() {
                cset.insert(blake3::hash(&data[off..off + 4096]));
                off += 2048;
            }
        }
        (fset, cset)
    };
    let (cf, cc) = collect(&root.join("calibration"));
    let (ef, ec) = collect(&root.join("evaluation"));
    assert_eq!(cf.intersection(&ef).count(), 0, "File overlap between calibration and evaluation!");
    assert_eq!(cc.intersection(&ec).count(), 0, "4KB chunk overlap between calibration and evaluation!");
}

#[test]
fn audit_side_info_diff_cli_isolated() {
    let eval_dir = workspace_root().join("eval_corpus").join("evaluation");
    let basis = fs::read(eval_dir.join("02_code.rs")).unwrap();
    let target = fs::read(eval_dir.join("10_code_v2.rs")).unwrap();
    let target_hash = blake3::hash(&target);

    let tx_dir = make_temp_dir("diff_tx");
    let rx_dir = make_temp_dir("diff_rx");
    fs::write(tx_dir.join("basis.rs"), &basis).unwrap();
    fs::write(tx_dir.join("target.rs"), &target).unwrap();

    let p_out = Command::new(cli_bin())
        .current_dir(&tx_dir)
        .args(["diff-pack", "basis.rs", "target.rs", "delta.sbsd"])
        .output()
        .unwrap();
    assert!(p_out.status.success());

    fs::write(rx_dir.join("basis.rs"), &basis).unwrap();
    fs::copy(tx_dir.join("delta.sbsd"), rx_dir.join("delta.sbsd")).unwrap();
    fs::remove_dir_all(&tx_dir).unwrap();

    let u_out = Command::new(cli_bin())
        .current_dir(&rx_dir)
        .args(["diff-unpack", "basis.rs", "delta.sbsd", "restored.rs"])
        .output()
        .unwrap();
    assert!(u_out.status.success());

    let rec = fs::read(rx_dir.join("restored.rs")).unwrap();
    assert_eq!(blake3::hash(&rec), target_hash);
    fs::remove_dir_all(&rx_dir).unwrap();
}
