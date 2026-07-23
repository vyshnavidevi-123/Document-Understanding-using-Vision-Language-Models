"""
Converts DocVQA (question, answer, document image) triples into the
image -> target-JSON-string format Donut is fine-tuned on.

Donut is OCR-free: it takes a raw document image and directly decodes a
structured string (here, a small JSON with the question/answer, or for our
invoice/ID use case, the extracted fields), so no separate OCR step is needed
at inference time.

DocVQA must be requested from https://www.docvqa.org/ (free, requires signup)
since it isn't redistributable. This script expects the raw DocVQA files to
already be downloaded to --raw_dir and just handles the conversion.
"""
import argparse
import json
from pathlib import Path


def build_donut_target(question: str, answer: str) -> str:
    """
    Donut is trained to autoregressively decode an XML-like task sequence.
    We use a simple schema: <s_docvqa><s_question>...</s_question><s_answer>...</s_answer></s_docvqa>
    """
    return f"<s_docvqa><s_question>{question}</s_question><s_answer>{answer}</s_answer></s_docvqa>"


def convert(raw_dir: Path, split: str, out_dir: Path):
    ann_path = raw_dir / f"{split}_v1.0_withQT.json"
    if not ann_path.exists():
        print(f"[skip] {ann_path} not found — download DocVQA from docvqa.org and place it in {raw_dir}")
        return

    with open(ann_path) as f:
        data = json.load(f)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{split}.jsonl"
    n = 0
    with open(out_file, "w") as out:
        for item in data.get("data", []):
            image_path = str(raw_dir / "documents" / item["image"])
            answer = item.get("answers", [""])[0]
            record = {
                "image_path": image_path,
                "question": item["question"],
                "target_sequence": build_donut_target(item["question"], answer),
            }
            out.write(json.dumps(record) + "\n")
            n += 1
    print(f"Wrote {n} records to {out_file}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", default="data/docvqa/_raw", help="folder with DocVQA files downloaded from docvqa.org")
    parser.add_argument("--output_dir", default="data/docvqa")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.output_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    convert(raw_dir, "train", out_dir)
    convert(raw_dir, "val", out_dir)


if __name__ == "__main__":
    main()
