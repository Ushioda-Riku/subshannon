use anyhow::Result;
use clap::Parser;
use flate2::{write::GzEncoder, Compression};
use serde::Serialize;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;
use subshannon_core::{
    compress, compute_metrics, compute_quality_db, decompress, verify, CodecMode, CompressConfig,
};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    corpus_dir: PathBuf,
    #[arg(long, default_value = "exact")]
    mode: String,
    #[arg(long)]
    json_out: Option<PathBuf>,
}

#[derive(Serialize)]
struct FileBench {
    file: String,
    raw_bytes: usize,
    h0_bytes: f64,
    h1_bytes: f64,
    gzip_bytes: usize,
    zstd19_bytes: usize,
    brotli11_bytes: usize,
    subshannon_bytes: usize,
    ratio_vs_raw: f64,
    ratio_vs_h0: f64,
    ratio_vs_zstd19: f64,
    exact_match: bool,
    bit_match: f64,
    quality_db: Option<f64>,
    enc_ms: f64,
    dec_ms: f64,
    t_total_128kbps_s: f64,
    zstd_128kbps_s: f64,
}

fn bench_gzip(data: &[u8]) -> usize {
    let mut enc = GzEncoder::new(Vec::new(), Compression::best());
    enc.write_all(data).unwrap();
    enc.finish().unwrap().len()
}

fn bench_zstd19(data: &[u8]) -> usize {
    zstd::bulk::compress(data, 19).unwrap().len()
}

fn bench_brotli11(data: &[u8]) -> usize {
    let mut out = Vec::new();
    let mut params = brotli::enc::BrotliEncoderParams::default();
    params.quality = 11;
    brotli::BrotliCompress(&mut std::io::Cursor::new(data), &mut out, &params).unwrap();
    out.len()
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mode = match args.mode.as_str() {
        "prob" => CodecMode::ProbabilisticSubShannon,
        "budget" => CodecMode::BudgetLossy,
        _ => CodecMode::ExactCm,
    };

    let mut entries: Vec<PathBuf> = fs::read_dir(&args.corpus_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();
    entries.sort();

    let mut results = Vec::new();
    let mut tot_raw = 0usize;
    let mut tot_h0 = 0.0f64;
    let mut tot_zstd = 0usize;
    let mut tot_br11 = 0usize;
    let mut tot_sbs = 0usize;
    let mut tot_sbs_128k = 0.0f64;
    let mut tot_zstd_128k = 0.0f64;

    for path in entries {
        let data = fs::read(&path)?;
        if data.is_empty() {
            continue;
        }
        let fname = path.file_name().unwrap().to_string_lossy().to_string();
        let m = compute_metrics(&data);
        let gz = bench_gzip(&data);
        let zs = bench_zstd19(&data);
        let br = bench_brotli11(&data);

        let cfg = CompressConfig {
            mode,
            max_budget_bytes: None,
            allow_lossy_tail: mode == CodecMode::BudgetLossy,
        };
        let t0 = Instant::now();
        let (wire, _stats) = compress(&data, &cfg);
        let enc_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let dec = decompress(&wire)?;
        let dec_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let (exact, _byte_acc, bit_acc) = verify(&data, &dec.data);
        let qdb = compute_quality_db(&data, &dec.data);

        // 128 kbps = 16,000 B/s total completion time (enc + wire_tx + dec)
        let t_sbs_128k = (enc_ms + dec_ms) / 1000.0 + (wire.len() as f64) / 16_000.0;
        let t_zstd_128k = (zs as f64) / 16_000.0;

        tot_raw += data.len();
        tot_h0 += m.h0_total_bytes;
        tot_zstd += zs;
        tot_br11 += br;
        tot_sbs += wire.len();
        tot_sbs_128k += t_sbs_128k;
        tot_zstd_128k += t_zstd_128k;

        let q_str = match qdb {
            Some(v) if v.is_infinite() => "EXACT".to_string(),
            Some(v) => format!("{:.1}dB", v),
            None => "-".to_string(),
        };

        println!(
            "{:<20} raw={:>7} H0={:>7.0} zs19={:>7} br11={:>7} sbs={:>7} vsH0={:>5.1}% vsZs={:>5.1}% q={:<7} t128k={:>5.2}s",
            fname,
            data.len(),
            m.h0_total_bytes,
            zs,
            br,
            wire.len(),
            (wire.len() as f64 / m.h0_total_bytes.max(1.0)) * 100.0,
            (wire.len() as f64 / zs.max(1) as f64) * 100.0,
            q_str,
            t_sbs_128k
        );

        results.push(FileBench {
            file: fname,
            raw_bytes: data.len(),
            h0_bytes: m.h0_total_bytes,
            h1_bytes: m.h1_total_bytes,
            gzip_bytes: gz,
            zstd19_bytes: zs,
            brotli11_bytes: br,
            subshannon_bytes: wire.len(),
            ratio_vs_raw: wire.len() as f64 / data.len() as f64,
            ratio_vs_h0: wire.len() as f64 / m.h0_total_bytes.max(1.0),
            ratio_vs_zstd19: wire.len() as f64 / zs.max(1) as f64,
            exact_match: exact,
            bit_match: bit_acc,
            quality_db: qdb.filter(|v| v.is_finite()),
            enc_ms,
            dec_ms,
            t_total_128kbps_s: t_sbs_128k,
            zstd_128kbps_s: t_zstd_128k,
        });
    }

    println!(
        "TOTAL raw={} H0={:.0} zs19={} br11={} sbs={} vsH0={:.2}% vsZs={:.2}% t128k={:.2}s (zs19={:.2}s)",
        tot_raw,
        tot_h0,
        tot_zstd,
        tot_br11,
        tot_sbs,
        (tot_sbs as f64 / tot_h0.max(1.0)) * 100.0,
        (tot_sbs as f64 / tot_zstd.max(1) as f64) * 100.0,
        tot_sbs_128k,
        tot_zstd_128k
    );

    if let Some(out) = args.json_out {
        fs::write(out, serde_json::to_string_pretty(&results)?)?;
    }
    Ok(())
}
