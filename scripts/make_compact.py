import base64, io, json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

out_dir = Path(__file__).resolve().parent.parent / "research" / "visual_demo_real"
summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))

def get_font(size):
    for name in ["arialbd.ttf", "arial.ttf"]:
        p = Path(r"C:\Windows\Fonts") / name
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:
                pass
    return ImageFont.load_default()

f_h = get_font(15)
f_s = get_font(12)

tw, th = 260, 146
pad = 10
hdr = 34
row_h = hdr + th + pad
W = pad * 4 + tw * 3
H = pad + row_h * 2 + 4

canvas = Image.new("RGB", (W, H), (22, 24, 30))
draw = ImageDraw.Draw(canvas)

rows = [
    ("win11_landscape", "Natural Photo"),
    ("win11_bloom", "Win11 Bloom"),
]

for r_idx, (key, short_name) in enumerate(rows):
    info = summary[key]
    orig_b = info["orig_bytes"]
    m = info["modes"]
    items = [
        (f"{short_name}: Original", f"{orig_b/1024:.1f} KB (100%)", out_dir / f"{key}_orig.png"),
        (f"Prob ({m['prob']['ratio_pct']}%)", f"{m['prob']['compressed_bytes']/1024:.1f} KB | {m['prob']['psnr_db']} dB", out_dir / f"{key}_prob_rec.png"),
        (f"Budget ({m['budget']['ratio_pct']}%)", f"{m['budget']['compressed_bytes']/1024:.1f} KB | {m['budget']['psnr_db']} dB", out_dir / f"{key}_budget_rec.png"),
    ]
    y0 = pad + r_idx * row_h
    for c_idx, (t1, t2, p) in enumerate(items):
        x0 = pad + c_idx * (tw + pad)
        draw.rectangle([x0, y0, x0 + tw, y0 + hdr], fill=(35, 39, 48))
        draw.text((x0 + 6, y0 + 2), t1, fill=(135, 205, 255), font=f_h)
        draw.text((x0 + 6, y0 + 18), t2, fill=(220, 225, 235), font=f_s)
        im = Image.open(p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0 + hdr))

out_jpg = out_dir / "compare_compact.jpg"
canvas.save(out_jpg, format="JPEG", quality=72, optimize=True)
raw = out_jpg.read_bytes()
b64 = base64.b64encode(raw).decode()
print("SIZE:", canvas.size, "BYTES:", len(raw), "B64:", len(b64))
print("B64_START")
print(b64)
print("B64_END")