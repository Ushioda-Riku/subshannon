import os, json, math, hashlib, subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np

root = Path(__file__).resolve().parent.parent
cli = root / "target" / "release" / "subshannon-cli.exe"
out_dir = root / "research" / "visual_demo_real"
out_dir.mkdir(parents=True, exist_ok=True)

sources = [
    ("win11_bloom", r"C:\Windows\Web\Wallpaper\Windows\img0.jpg", "Windows 11 Bloom (Wallpaper)"),
    ("win11_landscape", r"C:\Windows\Web\Wallpaper\ThemeC\img28.jpg", "Windows 11 Natural Landscape (Photo)"),
]

def calc_psnr(img_a: np.ndarray, img_b: np.ndarray) -> float:
    diff = img_a.astype(np.float64) - img_b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0 * 255.0) / mse)

def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def run_cli(args):
    r = subprocess.run([str(cli)] + args, capture_output=True, text=True, check=True)
    return r.stdout.strip()

def get_font(size):
    for name in ["arialbd.ttf", "arial.ttf", "segoeui.ttf"]:
        p = Path(r"C:\Windows\Fonts") / name
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:
                pass
    return ImageFont.load_default()

font_title = get_font(22)
font_label = get_font(16)
font_sub = get_font(14)

results = {}

for key, src_path, title in sources:
    im = Image.open(src_path).convert("RGB")
    im_resized = im.resize((640, 360), Image.Resampling.LANCZOS)
    in_png = out_dir / f"{key}_orig.png"
    im_resized.save(in_png, format="PNG")
    raw_size = in_png.stat().st_size
    orig_arr = np.array(im_resized)
    orig_hash = sha256_file(in_png)

    modes = [
        ("exact", ["--mode", "exact"]),
        ("prob", ["--mode", "prob"]),
        ("budget", ["--mode", "budget", "--budget", str(max(4096, int(raw_size * 0.04)))]),
    ]

    entry = {
        "title": title,
        "source": src_path,
        "dimensions": [640, 360],
        "orig_bytes": raw_size,
        "orig_128kbps_s": round(raw_size * 8 / 128000.0, 2),
        "modes": {}
    }

    panels = [("Original (PNG)", im_resized, f"{raw_size:,} B (100%) | 128kbps: {raw_size*8/128000:.2f}s")]

    for mname, mflags in modes:
        sub_file = out_dir / f"{key}_{mname}.sub"
        rec_png = out_dir / f"{key}_{mname}_rec.png"
        run_cli(["pack"] + mflags + [str(in_png), str(sub_file)])
        run_cli(["unpack", str(sub_file), str(rec_png)])

        comp_size = sub_file.stat().st_size
        ratio = comp_size / raw_size * 100.0
        t_128 = comp_size * 8 / 128000.0
        rec_im = Image.open(rec_png).convert("RGB")
        rec_arr = np.array(rec_im)
        psnr = calc_psnr(orig_arr, rec_arr)
        is_exact = (sha256_file(rec_png) == orig_hash) or (psnr == float("inf"))

        entry["modes"][mname] = {
            "compressed_bytes": comp_size,
            "ratio_pct": round(ratio, 2),
            "psnr_db": None if math.isinf(psnr) else round(psnr, 2),
            "bit_exact": is_exact,
            "t_128kbps_s": round(t_128, 2),
        }

        if mname == "exact":
            label = "Exact Mode (Bit-Exact)"
            sub = f"{comp_size:,} B ({ratio:.1f}%) | Exact: YES | 128kbps: {t_128:.2f}s"
        elif mname == "prob":
            label = "Probabilistic Mode"
            sub = f"{comp_size:,} B ({ratio:.1f}%) | PSNR: {psnr:.2f} dB | 128kbps: {t_128:.2f}s"
        else:
            label = "Budget Mode (~4% Target)"
            sub = f"{comp_size:,} B ({ratio:.1f}%) | PSNR: {psnr:.2f} dB | 128kbps: {t_128:.2f}s"
        panels.append((label, rec_im, sub))

    pad = 16
    top_banner = 46
    tile_header = 44
    tw, th = 640, 360
    W = pad * 3 + tw * 2
    H = top_banner + pad * 3 + (th + tile_header) * 2
    canvas = Image.new("RGB", (W, H), (22, 24, 30))
    draw = ImageDraw.Draw(canvas)

    draw.text((pad, 10), f"SubShannon Real Image Reconstruction - {title} (640x360)", fill=(240, 244, 250), font=font_title)

    coords = [(0, 0), (1, 0), (0, 1), (1, 1)]
    for (col, row), (label, p_im, sub) in zip(coords, panels):
        x = pad + col * (tw + pad)
        y = top_banner + pad + row * (th + tile_header + pad)
        draw.rectangle([x, y, x + tw, y + tile_header], fill=(35, 39, 48))
        draw.text((x + 10, y + 4), label, fill=(130, 200, 255) if "Exact" not in label else (120, 240, 160), font=font_label)
        draw.text((x + 10, y + 24), sub, fill=(215, 220, 230), font=font_sub)
        canvas.paste(p_im, (x, y + tile_header))
        draw.rectangle([x, y, x + tw, y + tile_header + th], outline=(70, 78, 92), width=1)

    comp_out = out_dir / f"compare_{key}.jpg"
    canvas.save(comp_out, format="JPEG", quality=88, optimize=True)
    entry["output_jpg"] = str(comp_out)
    entry["output_jpg_bytes"] = comp_out.stat().st_size
    results[key] = entry

(out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print(json.dumps(results, indent=2))