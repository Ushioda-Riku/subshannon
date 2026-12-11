import os, math, json, gzip, struct, random, zlib

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval_corpus")
CAL = os.path.join(BASE, "calibration")
EVAL = os.path.join(BASE, "evaluation")
os.makedirs(CAL, exist_ok=True)
os.makedirs(EVAL, exist_ok=True)

def make_png(path, w, h, seed, style="photo"):
    rng = random.Random(seed)
    raw = bytearray()
    # Deterministic smooth + textured RGB image (realistic spatial correlation + fine grain)
    cx1, cy1 = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
    cx2, cy2 = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
    for y in range(h):
        raw.append(0)  # filter type 0
        for x in range(w):
            d1 = math.hypot(x - cx1, y - cy1)
            d2 = math.hypot(x - cx2, y - cy2)
            if style == "photo":
                r = int(128 + 70 * math.sin(d1 * 0.045) + 35 * math.cos(x * 0.03) + rng.randint(-6, 6))
                g = int(120 + 65 * math.cos(d2 * 0.04) + 30 * math.sin(y * 0.035) + rng.randint(-6, 6))
                b = int(135 + 60 * math.sin((x + y) * 0.025) + rng.randint(-6, 6))
            else:
                # UI / diagram-like sharp edges + flat fills (seed-dependent distinct layout & palette)
                tile = 24 + (seed % 5) * 6
                r = (25 + (seed * 17) % 40) if ((x // tile + y // tile) % 2 == 0) else (200 + (seed * 7) % 45)
                g = (35 + (seed * 11) % 30) + (y * 165) // h
                b = (65 + (seed * 13) % 40) + (x * 135) // w
            raw.extend((max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))))
    def chunk(ctype, data):
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xffffffff)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)

def make_wav(path, n_samples, seed):
    rng = random.Random(seed)
    pcm = bytearray()
    f1, f2, f3 = rng.uniform(220, 440), rng.uniform(440, 880), rng.uniform(880, 1760)
    for i in range(n_samples):
        t = i / 16000.0
        env = 0.5 + 0.5 * math.sin(2 * math.pi * 2.5 * t)
        val = env * (0.55 * math.sin(2 * math.pi * f1 * t)
                     + 0.25 * math.sin(2 * math.pi * f2 * t)
                     + 0.12 * math.sin(2 * math.pi * f3 * t))
        sample = int(max(-32767, min(32767, val * 28000 + rng.randint(-80, 80))))
        pcm.extend(struct.pack("<h", sample))
    hdr = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(pcm), b"WAVE", b"fmt ", 16, 1, 1, 16000, 32000, 2, 16, b"data", len(pcm))
    with open(path, "wb") as f:
        f.write(hdr + pcm)

def make_json_logs(path, n_rows, seed):
    rng = random.Random(seed)
    services = ["auth-api", "billing-worker", "cdn-edge", "db-proxy", "search-idx", "media-ingest"]
    levels = ["INFO", "INFO", "INFO", "WARN", "ERROR", "DEBUG"]
    regions = ["ap-northeast-1", "us-west-2", "eu-central-1"]
    ts = 1765200000 + seed * 10000
    lines = []
    for i in range(n_rows):
        ts += rng.randint(1, 15)
        rec = {
            "ts": ts,
            "req_id": f"req_{seed}_{i:06d}",
            "service": rng.choice(services),
            "level": rng.choice(levels),
            "region": rng.choice(regions),
            "latency_ms": round(rng.uniform(2.0, 240.0), 2),
            "status": rng.choice([200, 200, 200, 200, 201, 204, 400, 404, 500]),
            "bytes": rng.randint(128, 65536),
            "msg": rng.choice([
                "request completed successfully",
                "cache hit from edge node",
                "upstream connection reused",
                "token verified within budget",
                "retrying transient timeout",
            ]),
        }
        lines.append(json.dumps(rec))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

def make_csv_telemetry(path, n_rows, seed):
    rng = random.Random(seed)
    lines = ["timestamp,sensor_id,temp_c,pressure_kpa,humidity_pct,voltage_v,status"]
    ts = 1765000000 + seed * 50000
    temp = 22.0 + rng.uniform(-3, 3)
    pres = 101.3
    hum = 48.0
    for i in range(n_rows):
        ts += 10
        temp += rng.uniform(-0.08, 0.08)
        pres += rng.uniform(-0.02, 0.02)
        hum = max(10.0, min(95.0, hum + rng.uniform(-0.2, 0.2)))
        volt = 3.30 + rng.uniform(-0.02, 0.02)
        st = "OK" if volt > 3.285 else "LOW_V"
        lines.append(f"{ts},S{(i % 8):02d},{temp:.3f},{pres:.3f},{hum:.2f},{volt:.3f},{st}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

def make_float32_array(path, n_floats, seed):
    rng = random.Random(seed)
    buf = bytearray()
    val = rng.uniform(-1.0, 1.0)
    for i in range(n_floats):
        # Smooth physical signal + small Gaussian-like noise (typical tensor/sensor data)
        val = 0.96 * val + 0.04 * math.sin(i * 0.017 + seed) + rng.gauss(0, 0.015)
        buf.extend(struct.pack("<f", val))
    with open(path, "wb") as f:
        f.write(buf)

def make_english_text(path, paragraphs, seed):
    rng = random.Random(seed)
    vocab_topics = [
        "Information theory establishes fundamental bounds on lossless source coding through Shannon entropy, yet practical communication systems frequently operate with rich shared priors and structured side information.",
        "When bandwidth collapses to emergency cellular throttling, every kilobyte transmitted over the wire directly determines whether a critical document or image arrives before the connection drops.",
        "By combining compact lossy base representations with deterministic reconstruction predictors and syndrome-based probabilistic recovery, a receiver can reconstruct the exact original bitstream with high probability.",
        "Cryptographic verification using BLAKE3 guarantees that any probabilistic or list-based decoder never silently accepts a corrupted file, clearly distinguishing bit-exact recovery from approximate previews.",
        "Container formats such as PNG, GZIP, and PDF wrap structured payloads inside legacy deflate streams; reversible unpacking exposes raw structure to modern context-mixing and columnar transforms.",
        "In asymmetric environments where the decoder has local compute budget, ordered reliability guessing and list decoding trade local CPU cycles for reduced transmission redundancy.",
    ]
    out = []
    for p in range(paragraphs):
        sents = [vocab_topics[(p + j + rng.randint(0, 2)) % len(vocab_topics)] for j in range(4)]
        out.append(f"Section {p+1}. " + " ".join(sents))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(out) + "\n")

def make_rust_code(path, n_blocks, seed):
    rng = random.Random(seed)
    lines = ["// Generated benchmark Rust module for compression evaluation", "use std::collections::HashMap;", ""]
    for i in range(n_blocks):
        fn_name = f"compute_metric_{seed}_{i}"
        lines.extend([
            f"pub fn {fn_name}(input: &[u8], scale: u32) -> u64 {{",
            "    let mut acc: u64 = 0x9E37_79B9_7F4A_7C15;",
            "    for (idx, &b) in input.iter().enumerate() {",
            f"        let mixed = (b as u64).wrapping_mul({rng.randint(31, 251)}).wrapping_add(idx as u64);",
            "        acc = acc.rotate_left(7) ^ mixed.wrapping_mul(scale as u64);",
            "    }",
            "    acc",
            "}",
            "",
        ])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def make_random_bin(path, n_bytes, seed):
    rng = random.Random(seed)
    with open(path, "wb") as f:
        f.write(rng.randbytes(n_bytes))

# Build strictly separated Calibration (seed 100..199) and Evaluation (seed 200..299) sets
for split_dir, base_seed in [(CAL, 100), (EVAL, 200)]:
    make_english_text(os.path.join(split_dir, "01_text_en.txt"), 180, base_seed + 1)
    make_rust_code(os.path.join(split_dir, "02_code.rs"), 260, base_seed + 2)
    make_json_logs(os.path.join(split_dir, "03_logs.ndjson"), 450, base_seed + 3)
    make_csv_telemetry(os.path.join(split_dir, "04_sensors.csv"), 1400, base_seed + 4)
    make_float32_array(os.path.join(split_dir, "05_weights.f32"), 24576, base_seed + 5)
    make_png(os.path.join(split_dir, "06_photo.png"), 192, 192, base_seed + 6, "photo")
    make_png(os.path.join(split_dir, "07_ui_screen.png"), 192, 192, base_seed + 7, "ui")
    make_wav(os.path.join(split_dir, "08_audio.wav"), 32000, base_seed + 8)
    # GZIP container wrapping JSON
    with open(os.path.join(split_dir, "03_logs.ndjson"), "rb") as fin:
        with gzip.open(os.path.join(split_dir, "09_logs.ndjson.gz"), "wb", compresslevel=6) as fout:
            fout.write(fin.read())
    # Near-duplicate / revised version (for side-information / delta evaluation)
    with open(os.path.join(split_dir, "02_code.rs"), "r", encoding="utf-8") as fin:
        code_v2 = fin.read().replace("rotate_left(7)", "rotate_left(9)") + "\n// patch v2\n"
    with open(os.path.join(split_dir, "10_code_v2.rs"), "w", encoding="utf-8") as fout:
        fout.write(code_v2)
    # Pure high-entropy sanity check (must not crash or bloat badly)
    make_random_bin(os.path.join(split_dir, "11_random.bin"), 32768, base_seed + 11)

print("CORPUS_READY")
for name, d in [("CAL", CAL), ("EVAL", EVAL)]:
    files = sorted(os.listdir(d))
    tot = sum(os.path.getsize(os.path.join(d, f)) for f in files)
    print(f"{name}: {len(files)} files, {tot} bytes")
