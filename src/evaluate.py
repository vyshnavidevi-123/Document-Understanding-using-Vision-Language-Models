"""
Runs evaluation for a trained checkpoint and writes checkpoints/<task>/metrics.json.

This is the file whose numbers you should actually copy onto your resume —
never hand-write a metric you haven't produced by running this.

Usage:
    python src/evaluate.py --task layoutlmv3 --checkpoint checkpoints/layoutlmv3
    python src/evaluate.py --task donut       --checkpoint checkpoints/donut
    python src/evaluate.py --task trocr       --checkpoint checkpoints/trocr
    python src/evaluate.py --task forgery     --checkpoint checkpoints/forgery
"""
import argparse
import json
from pathlib import Path

import yaml


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def evaluate_layoutlmv3(config, checkpoint, data_dir):
    from datasets import load_dataset
    from transformers import Trainer, TrainingArguments
    from src.models.layoutlmv3_extractor import (
        build_processor, compute_metrics, preprocess_batch, load_label_list,
    )
    from transformers import LayoutLMv3ForTokenClassification

    labels = load_label_list(config)
    label2id = {l: i for i, l in enumerate(labels)}

    processor = build_processor(config)
    model = LayoutLMv3ForTokenClassification.from_pretrained(checkpoint)

    dataset = load_dataset("json", data_files={"test": f"{data_dir}/test.jsonl"})
    dataset = dataset.map(
        lambda b: preprocess_batch(b, processor, label2id, config["layoutlmv3"]["max_seq_length"]),
        batched=True,
        remove_columns=dataset["test"].column_names,
    )

    trainer = Trainer(model=model, compute_metrics=lambda p: compute_metrics(p, labels))
    metrics = trainer.evaluate(dataset["test"])
    return metrics


def evaluate_trocr(config, checkpoint, data_dir):
    from datasets import load_dataset
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from src.models.trocr_recognizer import preprocess, compute_metrics

    processor = TrOCRProcessor.from_pretrained(checkpoint)
    model = VisionEncoderDecoderModel.from_pretrained(checkpoint)

    dataset = load_dataset("json", data_files={"test": f"{data_dir}/test_lines.jsonl"})
    dataset = dataset.map(
        lambda b: preprocess(b, processor, config["trocr"]["max_length"]),
        batched=True,
        remove_columns=dataset["test"].column_names,
    )

    args = Seq2SeqTrainingArguments(output_dir="/tmp/eval_trocr", predict_with_generate=True, report_to=[])
    trainer = Seq2SeqTrainer(model=model, args=args, compute_metrics=lambda p: compute_metrics(p, processor))
    metrics = trainer.evaluate(dataset["test"])
    return metrics


def evaluate_forgery(config, checkpoint, data_dir):
    from datasets import load_dataset
    from transformers import Trainer
    from transformers import AutoImageProcessor, ViTForImageClassification
    from src.models.forgery_detector import preprocess, compute_metrics

    processor = AutoImageProcessor.from_pretrained(checkpoint)
    model = ViTForImageClassification.from_pretrained(checkpoint)

    dataset = load_dataset("json", data_files={"test": f"{data_dir}/test.jsonl"})
    dataset = dataset.map(lambda b: preprocess(b, processor), batched=True)

    trainer = Trainer(model=model, compute_metrics=compute_metrics)
    metrics = trainer.evaluate(dataset["test"])
    return metrics


def evaluate_donut(config, checkpoint, data_dir):
    """Donut evaluation uses exact-match / field-level accuracy on decoded JSON — see README for
    the full scoring script; kept lightweight here since it depends on your chosen output schema."""
    print("Donut eval: generate predictions with parse_document() for each test image, then compare "
          "decoded fields against ground truth with exact-match / normalized edit distance. "
          "Wire up your target schema's specific fields here before reporting numbers.")
    return {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["layoutlmv3", "donut", "trocr", "forgery"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    data_dir = args.data_dir or {
        "layoutlmv3": "data/funsd",
        "donut": "data/docvqa",
        "trocr": "data/funsd",
        "forgery": "data/forgery",
    }[args.task]

    fn = {
        "layoutlmv3": evaluate_layoutlmv3,
        "donut": evaluate_donut,
        "trocr": evaluate_trocr,
        "forgery": evaluate_forgery,
    }[args.task]

    metrics = fn(config, args.checkpoint, data_dir)
    out_path = Path(args.checkpoint) / "metrics.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"\nSaved to {out_path} — use these numbers, not made-up ones, on your resume.")


if __name__ == "__main__":
    main()
