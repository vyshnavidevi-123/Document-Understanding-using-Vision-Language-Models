"""
Builds a genuine-vs-tampered training set for the forgery detector.

Real leaked/forged-ID datasets are not publicly redistributable (for good
reason), so we generate a labeled training set by programmatically tampering
copies of genuine documents (from RVL-CDIP) — recompression, copy-move
splicing of a text region, font-mismatched text overlay, and splice-blur —
then compute the Error Level Analysis (ELA) representation for each image,
which is what the classifier actually trains on. ELA highlights compression-
inconsistency artifacts that are invisible to the naked eye but are the
standard first signal for detecting spliced/edited JPEGs.
"""
import argparse
import io
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFont


def compute_ela(image: Image.Image, quality: int = 90) -> Image.Image:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf)

    diff = ImageChops.difference(image.convert("RGB"), resaved)
    extrema = diff.getextrema()
    max_diff = max(e[1] for e in extrema) or 1
    scale = 255.0 / max_diff
    return ImageEnhance.Brightness(diff).enhance(scale)


def tamper_copy_move(image: Image.Image) -> Image.Image:
    """Copies a random patch and pastes it elsewhere — simulates splicing an altered field."""
    img = image.convert("RGB").copy()
    w, h = img.size
    pw, ph = max(20, w // 8), max(20, h // 20)
    sx, sy = random.randint(0, w - pw), random.randint(0, h - ph)
    patch = img.crop((sx, sy, sx + pw, sy + ph))
    dx, dy = random.randint(0, w - pw), random.randint(0, h - ph)
    img.paste(patch, (dx, dy))
    return img


def tamper_text_overlay(image: Image.Image) -> Image.Image:
    """Overlays new text with a mismatched font/anti-aliasing — simulates a doctored field (e.g. changed DOB)."""
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    x, y = random.randint(0, max(1, w - 100)), random.randint(0, max(1, h - 30))
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.rectangle([x, y, x + 90, y + 18], fill=(255, 255, 255))
    draw.text((x + 2, y + 2), "01/01/1999", fill=(0, 0, 0), font=font)
    return img


def tamper_recompress(image: Image.Image) -> Image.Image:
    """Double JPEG compression at a different quality — the classic forgery fingerprint."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, "JPEG", quality=random.choice([40, 55, 70]))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


TAMPER_FNS = [tamper_copy_move, tamper_text_overlay, tamper_recompress]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="folder of genuine document images (e.g. RVL-CDIP invoices)")
    parser.add_argument("--output_dir", default="data/forgery")
    parser.add_argument("--tamper_ratio", type=float, default=0.5)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    (out_dir / "genuine").mkdir(parents=True, exist_ok=True)
    (out_dir / "tampered").mkdir(parents=True, exist_ok=True)

    images = list(input_dir.rglob("*.png")) + list(input_dir.rglob("*.jpg")) + list(input_dir.rglob("*.jpeg"))
    if not images:
        print(f"No images found in {input_dir} — run prepare_rvlcdip.py first.")
        return

    n_genuine, n_tampered = 0, 0
    for img_path in images:
        try:
            img = Image.open(img_path)
        except Exception:
            continue

        is_tampered = random.random() < args.tamper_ratio
        if is_tampered:
            tamper_fn = random.choice(TAMPER_FNS)
            img = tamper_fn(img)
            ela = compute_ela(img)
            ela.save(out_dir / "tampered" / f"ela_{img_path.stem}.png")
            n_tampered += 1
        else:
            ela = compute_ela(img)
            ela.save(out_dir / "genuine" / f"ela_{img_path.stem}.png")
            n_genuine += 1

    print(f"Generated {n_genuine} genuine and {n_tampered} tampered ELA examples in {out_dir}")


if __name__ == "__main__":
    main()
