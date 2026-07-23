"""
Single CLI entry point for fine-tuning any of the four models.

Examples:
    python src/train.py --task layoutlmv3 --data_dir data/funsd --use_lora --epochs 15
    python src/train.py --task donut --data_dir data/docvqa --epochs 10
    python src/train.py --task trocr --data_dir data/funsd --epochs 8
    python src/train.py --task forgery --data_dir data/forgery --epochs 10
"""
import argparse
from pathlib import Path

import yaml


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune document AI models")
    parser.add_argument("--task", required=True, choices=["layoutlmv3", "donut", "trocr", "forgery"])
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--use_lora", action="store_true", help="LoRA fine-tuning (layoutlmv3 only currently)")
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = args.output_dir or f"{config['paths']['checkpoints_dir']}/{args.task}"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if args.task == "layoutlmv3":
        from src.models import layoutlmv3_extractor as mod
        mod.train(config, args.data_dir, output_dir, use_lora=args.use_lora, epochs=args.epochs)

    elif args.task == "donut":
        from src.models import donut_parser as mod
        mod.train(config, args.data_dir, output_dir, epochs=args.epochs)

    elif args.task == "trocr":
        from src.models import trocr_recognizer as mod
        mod.train(config, args.data_dir, output_dir, epochs=args.epochs)

    elif args.task == "forgery":
        from src.models import forgery_detector as mod
        mod.train(config, args.data_dir, output_dir, epochs=args.epochs)

    print(f"\nDone. Checkpoint saved to {output_dir}")
    print(f"Next: python src/evaluate.py --task {args.task} --checkpoint {output_dir}")


if __name__ == "__main__":
    main()
