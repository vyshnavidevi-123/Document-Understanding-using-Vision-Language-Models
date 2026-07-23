"""
Prepares RVL-CDIP (Ryerson Vision Lab Complex Document Information Processing)
for document-type classification (invoice, form, letter, ID, etc.) — 16 classes,
400,000 grayscale document images.

Also used as the source pool of genuine document images for the synthetic
forgery-detection dataset (see synthetic_forgery.py).

Dataset must be requested from https://www.cs.cmu.edu/~aharley/rvl-cdip/
(large, ~40GB) and placed under --raw_dir. This script builds an ImageFolder-
style split from the official train/val/test label files.
"""
import argparse
import shutil
from pathlib import Path

CLASSES = [
    "letter", "form", "email", "handwritten", "advertisement",
    "scientific_report", "scientific_publication", "specification",
    "file_folder", "news_article", "budget", "invoice",
    "presentation", "questionnaire", "resume", "memo",
]


def build_split(raw_dir: Path, labels_file: Path, out_dir: Path, split: str, limit: int | None):
    if not labels_file.exists():
        print(f"[skip] {labels_file} not found — request RVL-CDIP and place label files under {raw_dir}")
        return

    n = 0
    with open(labels_file) as f:
        for line in f:
            rel_path, label_idx = line.strip().split()
            label_idx = int(label_idx)
            class_name = CLASSES[label_idx]

            src = raw_dir / "images" / rel_path
            dst_dir = out_dir / split / class_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / Path(rel_path).name

            if src.exists() and not dst.exists():
                shutil.copy(src, dst)
            n += 1
            if limit and n >= limit:
                break
    print(f"{split}: processed {n} entries -> {out_dir / split}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", default="data/rvlcdip/_raw")
    parser.add_argument("--output_dir", default="data/rvlcdip")
    parser.add_argument("--num_classes", type=int, default=16)
    parser.add_argument("--limit_per_split", type=int, default=None,
                         help="cap examples per split for quick smoke tests on limited disk/GPU")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.output_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    for split, fname in [("train", "train.txt"), ("val", "val.txt"), ("test", "test.txt")]:
        build_split(raw_dir, raw_dir / "labels" / fname, out_dir, split, args.limit_per_split)


if __name__ == "__main__":
    main()
