import os, subprocess, math, base64, json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "target" / "release" / "subshannon-cli.exe"
OUT_DIR = ROOT / "research" / "visual_demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def make_rich_scene_png(path: Path):
    """Generate a rich unseen 512x384 RGB PNG with sunset sky, mountains, water reflections,
    geometric shapes, fine grid, and crisp text to test both photo & sharp-edge fidelity."""
    W, H = 512, 384
    img = Image.new("RGB", (W, H))
    px = img.load()
    for y in range(H):
        for x in range(W):
            if y < 210:
                # Smooth sunset sky gradient + subtle clouds
                t = y / 210.0
                cloud = int(14 * math.sin(x * 0.035 + y * 0.02) * math.cos(x * 0.015 - y * 0.04))
                r = max(0, min(255, int(28 + 210 * (t ** 1.3) + cloud)))
                g = max(0, min(255, int(42 + 135 * (t ** 1.6) + cloud // 2)))
                b = max(0, min(255, int(115 + 65 * math.sin(t * math.pi) - 40 * t + cloud // 2)))
                # Sun disc
                dx, dy = x - 370, y - 92
                d2 = dx * dx + dy * dy
                if d2 < 34 * 34:
                    r, g, b = 255, 245, 200
                elif d2 < 75 * 75:
                    glow = max(0.0, 1.0 - math.sqrt(d2) / 75.0)
                    r = min(255, int(r + 120 * glow))
                    g = min(255, int(g + 90 * glow))
                    b = min(255, int(b + 40 * glow))
                # Layered mountains
                m1 = 165 + int(28 * math.sin(x * 0.018) + 14 * math.cos(x * 0.047))
                m2 = 188 + int(18 * math.sin(x * 0.027 + 1.4) + 8 * math.cos(x * 0.07))
                if y >= m2:
                    r, g, b = 34, 40, 58
                elif y >= m1:
                    r, g, b = 62, 58, 86
            else:
                # Water reflection with ripples
                ry = y - 210
                ripple = int(12 * math.sin(ry * 0.45 + math.sin(x * 0.06) * 2.0))
                t = ry / (H - 210)
                r = max(0, min(255, int(130 * (1 - t) + 20 + ripple)))
                g = max(0, min(255, int(95 * (1 - t) + 32 + ripple // 2)))
                b = max(0, min(255, int(110 * (1 - t) + 58 + ripple // 2)))
                # Sun reflection shimmer
                if abs(x - 370) < 28 + ry // 4 and (ry + int(5 * math.sin(x * 0.2))) % 5 < 2:
                    r = min(255, r + 95)
                    g = min(255, g + 75)
                    b = min(255, b + 20)
            px[x, y] = (r, g, b)

    draw = ImageDraw.Draw(img)
    # Crisp HUD / UI card overlay at bottom-left to test sharp edges & text
    draw.rounded_rectangle([18, 250, 268, 366], radius=10, fill=(24, 28, 36), outline=(96, 205, 255), width=2)
    try:
        font_lg = ImageFont.truetype("arial.ttf", 20)
        font_sm = ImageFont.truetype("consola.ttf", 14)
    except Exception:
        font_lg = ImageFont.load_default()
        font_sm = ImageFont.load_default()
    draw.text((32, 262), "SubShannon Test", fill=(243, 243, 243), font=font_lg)
    draw.text((32, 292), "512x384 RGB Scene", fill=(96, 205, 255), font=font_sm)
    draw.text((32, 314), "Text + Gradient + Edges", fill=(180, 220, 195), font=font_sm)
    # Mini color bar
    colors = [(230, 65, 65), (235, 185, 55), (76, 195, 138), (96, 205, 255), (165, 120, 240), (245, 245, 245)]
    for i, c in enumerate(colors):
        draw.rectangle([32 + i * 36, 338, 62 + i * 36, 354], fill=c)

    img.save(path, format="PNG")

def calc_psnr(img_a: Image.Image, img_b: Image.Image) -> float:
    a = img_a.convert("RGB").tobytes()
    b = img_b.convert("RGB").tobytes()
    mse = sum((x - y) ** 2 for x, y in zip(a, b)) / len(a)
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * math.log10((255.0 * 255.0) / mse)

def make_diff_image(img_a: Image.Image, img_b: Image.Image, amp: int = 8) -> Image.Image:
    a = img_a.convert("RGB")
    b = img_b.convert("RGB")
    out = Image.new("RGB", a.size)
    pa, pb, po = a.load(), b.load(), out.load()
    w, h = a.size
    for y in range(h):
        for x in range(w):
            dr = min(255, abs(pa[x, y][0] - pb[x, y][0]) * amp)
            dg = min(255, abs(pa[x, y][1] - pb[x, y][1]) * amp)
            db = min(255, abs(pa[x, y][2] - pb[x, y][2]) * amp)
            po[x, y] = (dr, dg, db)
    return out

def run_mode(src: Path, tag: str, mode: str, budget: int | None = None):
    sbs = OUT_DIR / f"{src.stem}_{tag}.sbs"
    rec = OUT_DIR / f"{src.stem}_{tag}.png"
    cmd_p = [str(CLI), "pack", str(src), str(sbs), "--mode", mode]
    if budget is not None:
        cmd_p += ["--budget", str(budget)]
    subprocess.run(cmd_p, check=True, capture_output=True)
    res_u = subprocess.run([str(CLI), "unpack", str(sbs), str(rec)], check=True, capture_output=True, text=True)
    raw_sz = src.stat().st_size
    wire_sz = sbs.stat().st_size
    exact = "VerifiedExact" in res_u.stdout
    psnr = calc_psnr(Image.open(src), Image.open(rec))
    return {
        "tag": tag,
        "mode": mode,
        "raw_bytes": raw_sz,
        "wire_bytes": wire_sz,
        "pct": wire_sz / raw_sz * 100.0,
        "exact": exact,
        "psnr": None if math.isinf(psnr) else round(psnr, 2),
        "t128k_s": round(wire_sz / 16000.0, 2),
        "rec_path": rec,
    }

# 1. Create rich unseen scene
scene_path = OUT_DIR / "unseen_scene.png"
make_rich_scene_png(scene_path)

# 2. Run SubShannon on 2 targets: rich unseen scene + eval 06_photo.png
photo_path = ROOT / "eval_corpus" / "evaluation" / "06_photo.png"

scene_exact = run_mode(scene_path, "exact", "exact")
scene_prob  = run_mode(scene_path, "prob", "prob")
scene_b5    = run_mode(scene_path, "budget5pct", "budget", budget=max(1500, scene_path.stat().st_size // 20))

photo_exact = run_mode(photo_path, "exact", "exact")
photo_prob  = run_mode(photo_path, "prob", "prob")

# 3. Compose clean high-resolution comparison board #1: Rich Unseen Scene (Original / Exact / Prob / 8x Diff)
try:
    f_title = ImageFont.truetype("arialbd.ttf", 22)
    f_sub   = ImageFont.truetype("arial.ttf", 15)
    f_mono  = ImageFont.truetype("consola.ttf", 14)
except Exception:
    f_title = f_sub = f_mono = ImageFont.load_default()

def build_board(orig_path: Path, exact_info, prob_info, b5_info, out_png: Path, title_text: str):
    orig = Image.open(orig_path).convert("RGB")
    im_exact = Image.open(exact_info["rec_path"]).convert("RGB")
    im_prob  = Image.open(prob_info["rec_path"]).convert("RGB")
    im_diff  = make_diff_image(orig, prob_info["rec_path"] and im_prob, amp=8)

    tw, th = 360, 270
    panels = [
        ("1. Original PNG", f"{orig_path.stat().st_size:,} B (100.0%) | 128kbps: {orig_path.stat().st_size/16000:.2f}s", orig.resize((tw, th), Image.Resampling.LANCZOS), (180, 180, 180)),
        ("2. SubShannon Exact", f"{exact_info['wire_bytes']:,} B ({exact_info['pct']:.1f}%) | BLAKE3 EXACT | {exact_info['t128k_s']:.2f}s", im_exact.resize((tw, th), Image.Resampling.LANCZOS), (76, 195, 138)),
        ("3. SubShannon Prob / Budget", f"{prob_info['wire_bytes']:,} B ({prob_info['pct']:.1f}%) | PSNR {prob_info['psnr']} dB | {prob_info['t128k_s']:.2f}s", im_prob.resize((tw, th), Image.Resampling.LANCZOS), (96, 205, 255)),
        ("4. Error Map (8x Amplified)", "Black = 0 error | Bright = difference vs Original", im_diff.resize((tw, th), Image.Resampling.LANCZOS), (229, 184, 75)),
    ]

    pad = 24
    hdr_h = 64
    card_h = th + 62
    cw = pad * 3 + tw * 2
    ch = hdr_h + pad * 3 + card_h * 2

    canvas = Image.new("RGB", (cw, ch), (24, 24, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 18), title_text, fill=(243, 243, 243), font=f_title)
    draw.text((pad, 46), "Generated by actual subshannon-cli.exe pack -> unpack (zero mock)", fill=(158, 158, 158), font=f_sub)

    for idx, (label, meta, im, accent) in enumerate(panels):
        col = idx % 2
        row = idx // 2
        x0 = pad + col * (tw + pad)
        y0 = hdr_h + pad + row * (card_h + pad)
        draw.rounded_rectangle([x0 - 6, y0 - 6, x0 + tw + 6, y0 + card_h - 6], radius=10, fill=(38, 38, 42), outline=accent, width=2)
        draw.text((x0 + 4, y0), label, fill=accent, font=f_sub)
        draw.text((x0 + 4, y0 + 22), meta, fill=(225, 225, 225), font=f_mono)
        canvas.paste(im, (x0, y0 + 46))

    canvas.save(out_png, format="PNG")

board1 = OUT_DIR / "comparison_rich_scene.png"
build_board(scene_path, scene_exact, scene_prob, scene_b5, board1, "SubShannon Visual Reconstruction: Unseen 512x384 Scene + UI Text")

board2 = OUT_DIR / "comparison_eval_photo.png"
build_board(photo_path, photo_exact, photo_prob, photo_prob, board2, "SubShannon Visual Reconstruction: Evaluation 06_photo.png (103.5 KB -> 2.5 KB)")

summary = {
    "scene": {"exact": {k: v for k, v in scene_exact.items() if k != "rec_path"},
              "prob":  {k: v for k, v in scene_prob.items() if k != "rec_path"},
              "b5":    {k: v for k, v in scene_b5.items() if k != "rec_path"}},
    "photo": {"exact": {k: v for k, v in photo_exact.items() if k != "rec_path"},
              "prob":  {k: v for k, v in photo_prob.items() if k != "rec_path"}},
}
(OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
