"""
Downloads FUNSD (Form Understanding in Noisy Scanned Documents) and converts it
into the (words, bboxes, ner_tags) format LayoutLMv3 expects.

FUNSD: 199 fully-annotated scanned forms (149 train / 50 test), each with
word-level bounding boxes and entity labels (HEADER, QUESTION, ANSWER, OTHER).
https://guillaumejaume.github.io/FUNSD/
"""
import argparse
import json
import os
import zipfile
from pathlib import Path

import requests
from PIL import Image

FUNSD_URL = "https://guillaumejaume.github.io/FUNSD/dataset.zip"

LABEL_MAP = {
    "other": "O",
    "header": "HEADER",
    "question": "QUESTION",
    "answer": "ANSWER",
}


def download_funsd(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / "dataset.zip"
    if not zip_path.exists():
        print(f"Downloading FUNSD from {FUNSD_URL} ...")
        r = requests.get(FUNSD_URL, stream=True, timeout=60)
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    extract_dir = dest_dir / "raw"
    if not extract_dir.exists():
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(extract_dir)
    return extract_dir


def normalize_bbox(box, width, height):
    """LayoutLMv3 expects bboxes normalized to a 0-1000 scale."""
    return [
        int(1000 * box[0] / width),
        int(1000 * box[1] / height),
        int(1000 * box[2] / width),
        int(1000 * box[3] / height),
    ]


def bio_tag(entities):
    """Convert FUNSD's per-entity word groups into BIO tags per word."""
    tags = []
    for ent in entities:
        label = LABEL_MAP.get(ent["label"], "O")
        words = ent["words"]
        for i, _ in enumerate(words):
            if label == "O":
                tags.append("O")
            else:
                tags.append(f"{'B' if i == 0 else 'I'}-{label}")
    return tags


def convert_split(raw_dir: Path, split: str, out_dir: Path):
    ann_dir = raw_dir / "dataset" / split / "annotations"
    img_dir = raw_dir / "dataset" / split / "images"
    records = []

    for ann_file in sorted(ann_dir.glob("*.json")):
        with open(ann_file) as f:
            data = json.load(f)

        img_path = img_dir / (ann_file.stem + ".png")
        with Image.open(img_path) as im:
            width, height = im.size

        words, bboxes, tags = [], [], []
        for form_item in data["form"]:
            item_words = form_item.get("words", [])
            tag_seq = bio_tag([{"label": form_item["label"], "words": item_words}])
            for w, t in zip(item_words, tag_seq):
                if not w["text"].strip():
                    continue
                words.append(w["text"])
                bboxes.append(normalize_bbox(w["box"], width, height))
                tags.append(t)

        records.append({
            "id": ann_file.stem,
            "image_path": str(img_path),
            "words": words,
            "bboxes": bboxes,
            "ner_tags": tags,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{split}.jsonl"
    with open(out_file, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"Wrote {len(records)} records to {out_file}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="data/funsd")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    raw_dir = download_funsd(out_dir / "_raw_download")
    convert_split(raw_dir, "training_data", out_dir)
    convert_split(raw_dir, "testing_data", out_dir)

    # Rename to standard train/test filenames
    (out_dir / "training_data.jsonl").rename(out_dir / "train.jsonl") if (out_dir / "training_data.jsonl").exists() else None
    (out_dir / "testing_data.jsonl").rename(out_dir / "test.jsonl") if (out_dir / "testing_data.jsonl").exists() else None

    print("FUNSD prep complete.")


if __name__ == "__main__":
    main()
