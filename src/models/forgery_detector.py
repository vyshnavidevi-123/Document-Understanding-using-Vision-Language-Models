"""
Fine-tunes a Vision Transformer (ViT) as a binary classifier — genuine vs.
tampered — trained on the Error-Level-Analysis (ELA) representation of each
document (see src/data/synthetic_forgery.py for how that's generated).

ELA works because JPEG compresses in 8x8 blocks; a region that's been pasted
in or re-edited was compressed at a different point in the image's history,
so re-saving the whole image and diffing against the original exposes a
different error signature in the tampered region — invisible to the eye,
visible to a classifier looking at the diff.
"""
import evaluate as hf_evaluate
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoImageProcessor,
    Trainer,
    TrainingArguments,
    ViTForImageClassification,
)

accuracy_metric = hf_evaluate.load("accuracy")
f1_metric = hf_evaluate.load("f1")

LABELS = ["genuine", "tampered"]


def build_model_and_processor(config: dict):
    cfg = config["forgery"]
    processor = AutoImageProcessor.from_pretrained(cfg["base_model"])
    model = ViTForImageClassification.from_pretrained(
        cfg["base_model"],
        num_labels=cfg["num_labels"],
        id2label={i: l for i, l in enumerate(LABELS)},
        label2id={l: i for i, l in enumerate(LABELS)},
    )
    return processor, model


def preprocess(batch, processor):
    from PIL import Image

    images = [Image.open(p).convert("RGB") for p in batch["image_path"]]
    pixel_values = processor(images=images, return_tensors="pt")["pixel_values"]
    return {"pixel_values": pixel_values, "labels": batch["label"]}


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    acc = accuracy_metric.compute(predictions=preds, references=labels)
    f1 = f1_metric.compute(predictions=preds, references=labels, average="binary")
    return {**acc, **f1}


def build_manifest(data_dir: str):
    """Builds a train/test jsonl manifest from the genuine/ and tampered/ folders
    produced by synthetic_forgery.py."""
    import json
    import random
    from pathlib import Path

    data_dir = Path(data_dir)
    records = []
    for label, folder in enumerate(["genuine", "tampered"]):
        for img_path in (data_dir / folder).glob("*.png"):
            records.append({"image_path": str(img_path), "label": label})

    random.seed(42)
    random.shuffle(records)
    split = int(0.85 * len(records))
    train, test = records[:split], records[split:]

    for name, recs in [("train", train), ("test", test)]:
        with open(data_dir / f"{name}.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
    return len(train), len(test)


def train(config: dict, data_dir: str, output_dir: str, epochs: int = None):
    cfg = config["forgery"]
    processor, model = build_model_and_processor(config)

    build_manifest(data_dir)
    dataset = load_dataset(
        "json",
        data_files={"train": f"{data_dir}/train.jsonl", "test": f"{data_dir}/test.jsonl"},
    )
    dataset = dataset.map(lambda b: preprocess(b, processor), batched=True)

    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        learning_rate=cfg["learning_rate"],
        num_train_epochs=epochs or cfg["epochs"],
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=torch.cuda.is_available(),
        logging_steps=25,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)
    return trainer


def predict(image_path: str, checkpoint_dir: str) -> dict:
    from src.data.synthetic_forgery import compute_ela
    from PIL import Image

    processor = AutoImageProcessor.from_pretrained(checkpoint_dir)
    model = ViTForImageClassification.from_pretrained(checkpoint_dir)
    model.eval()

    ela_image = compute_ela(Image.open(image_path))
    inputs = processor(images=ela_image, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).squeeze().tolist()

    return {"genuine_prob": probs[0], "tampered_prob": probs[1]}
