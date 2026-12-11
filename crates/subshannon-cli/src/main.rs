use anyhow::Result;
use clap::{Parser, Subcommand};
use std::fs;
use std::path::PathBuf;
use subshannon_core::sideinfo::{compress_with_side_info, decompress_with_side_info, SideInfoIndex};
use subshannon_core::{compress, compute_quality_db, decompress, verify, CodecMode, CompressConfig};
use subshannon_net::{
    fetch_from_proxy, handle_proxy_stream, recv_file_tcp, send_file_tcp, ChunkResumeBuffer,
};
use tokio::net::TcpListener;

#[derive(Parser)]
#[command(
    name = "subshannon",
    about = "Ultra-low-bandwidth probabilistic file transfer and compression"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Pack {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, default_value = "prob")]
        mode: String,
        #[arg(long)]
        budget: Option<usize>,
    },
    Unpack {
        input: PathBuf,
        output: PathBuf,
    },
    Verify {
        original: PathBuf,
        recovered: PathBuf,
    },
    DiffPack {
        basis: PathBuf,
        target: PathBuf,
        output: PathBuf,
    },
    DiffUnpack {
        basis: PathBuf,
        input: PathBuf,
        output: PathBuf,
    },
    Send {
        addr: String,
        input: PathBuf,
        #[arg(long, default_value = "prob")]
        mode: String,
    },
    Recv {
        bind: String,
        output_dir: PathBuf,
    },
    Proxy {
        #[arg(long, default_value = "127.0.0.1:9090")]
        bind: String,
    },
    Fetch {
        #[arg(long)]
        proxy: String,
        #[arg(long)]
        url: String,
        #[arg(long, default_value = "prob")]
        mode: String,
        #[arg(long, default_value_t = 0)]
        budget: usize,
        #[arg(long)]
        output: PathBuf,
    },
}

fn parse_mode(s: &str) -> CodecMode {
    match s {
        "exact" => CodecMode::ExactCm,
        "budget" => CodecMode::BudgetLossy,
        _ => CodecMode::ProbabilisticSubShannon,
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Commands::Pack {
            input,
            output,
            mode,
            budget,
        } => {
            let raw = fs::read(&input)?;
            let cfg = CompressConfig {
                mode: parse_mode(&mode),
                max_budget_bytes: budget,
                allow_lossy_tail: mode == "budget",
            };
            let (wire, stats) = compress(&raw, &cfg);
            fs::write(&output, &wire)?;
            println!("{}", serde_json::to_string_pretty(&stats)?);
        }
        Commands::Unpack { input, output } => {
            let wire = fs::read(&input)?;
            let res = decompress(&wire)?;
            fs::write(&output, &res.data)?;
            println!(
                "status={:?} expected={} actual={} bytes={}",
                res.verification,
                res.expected_blake3,
                res.actual_blake3,
                res.data.len()
            );
        }
        Commands::Verify {
            original,
            recovered,
        } => {
            let a = fs::read(&original)?;
            let b = fs::read(&recovered)?;
            let (exact, byte_acc, bit_acc) = verify(&a, &b);
            let qdb = compute_quality_db(&a, &b);
            println!(
                "exact={} byte_match={:.6} bit_match={:.6} quality_db={:?}",
                exact, byte_acc, bit_acc, qdb
            );
        }
        Commands::DiffPack {
            basis,
            target,
            output,
        } => {
            let b_raw = fs::read(&basis)?;
            let t_raw = fs::read(&target)?;
            let mut idx = SideInfoIndex::new();
            idx.index_blob(&b_raw);
            let wire = compress_with_side_info(&t_raw, &idx);
            fs::write(&output, &wire)?;
            println!(
                "target={} wire={} ratio={:.4}",
                t_raw.len(),
                wire.len(),
                wire.len() as f64 / t_raw.len().max(1) as f64
            );
        }
        Commands::DiffUnpack {
            basis,
            input,
            output,
        } => {
            let b_raw = fs::read(&basis)?;
            let wire = fs::read(&input)?;
            let mut idx = SideInfoIndex::new();
            idx.index_blob(&b_raw);
            let (rec, ok) = decompress_with_side_info(&wire, &idx)
                .ok_or_else(|| anyhow::anyhow!("side-info decode failed"))?;
            fs::write(&output, &rec)?;
            println!("verified_exact={} bytes={}", ok, rec.len());
        }
        Commands::Send { addr, input, mode } => {
            let raw = fs::read(&input)?;
            let fname = input
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "file.bin".to_string());
            let cfg = CompressConfig {
                mode: parse_mode(&mode),
                max_budget_bytes: None,
                allow_lossy_tail: false,
            };
            let (stats, sent) = send_file_tcp(&addr, &fname, &raw, &cfg).await?;
            println!(
                "sent={} raw={} ratio={:.4}",
                sent, stats.raw_bytes, stats.ratio_vs_raw
            );
        }
        Commands::Recv { bind, output_dir } => {
            let (fname, _wire, res) = recv_file_tcp(&bind, None).await?;
            fs::create_dir_all(&output_dir)?;
            let out_path = output_dir.join(fname);
            fs::write(&out_path, &res.data)?;
            println!(
                "saved={} status={:?} bytes={}",
                out_path.display(),
                res.verification,
                res.data.len()
            );
        }
        Commands::Proxy { bind } => {
            let listener = TcpListener::bind(&bind).await?;
            println!("proxy listening on {}", bind);
            loop {
                let (mut stream, peer) = listener.accept().await?;
                tokio::spawn(async move {
                    match handle_proxy_stream(&mut stream).await {
                        Ok(sent) => println!("peer={} sent={} bytes", peer, sent),
                        Err(e) => eprintln!("peer={} error={}", peer, e),
                    }
                });
            }
        }
        Commands::Fetch {
            proxy,
            url,
            mode,
            budget,
            output,
        } => {
            let mut resume_buf: Option<ChunkResumeBuffer> = None;
            let (est, res_opt, rx_bytes) =
                fetch_from_proxy(&proxy, &url, parse_mode(&mode), budget, &mut resume_buf, None)
                    .await?;
            if let Some(res) = res_opt {
                fs::write(&output, &res.data)?;
                println!(
                    "saved={} raw={} wire={} rx={} status={:?}",
                    output.display(),
                    est.raw_bytes,
                    est.wire_bytes,
                    rx_bytes,
                    res.verification
                );
            } else {
                println!("incomplete transfer: rx={} / {}", rx_bytes, est.wire_bytes);
            }
        }
    }
    Ok(())
}
