"""
Fine-tunes LayoutLMv3 for token classification (field/entity extraction):
given a document image + OCR'd words + word bounding boxes, predict a
BIO tag per word (HEADER / QUESTION / ANSWER / OTHER — remap labels for
your own field set, e.g. INVOICE_NUMBER / DATE / TOTAL_AMOUNT / VENDOR_NAME).

LayoutLMv3 jointly encodes text, layout (bounding boxes) and image patches
in a single transformer, which is why it beats plain-text NER on documents:
it can tell "the number in the top-right box next to the word 'Total'" apart
from other numbers on the page.

Supports full fine-tuning or LoRA (via peft) on the query/value projections
of the attention layers, which cuts trainable parameters by ~95-99% — the
difference between fitting on a free-tier T4 GPU and OOM-ing.
"""
from dataclasses import dataclass
from typing import List

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoProcessor,
    LayoutLMv3ForTokenClassification,
    Trainer,
    TrainingArguments,
)


def load_label_list(config: dict) -> List[str]:
    return config["layoutlmv3"]["labels"]


def build_model(config: dict, use_lora: bool = False):
    labels = load_label_list(config)
    id2label = {i: l for i, l in enumerate(labels)}
    label2id = {l: i for i, l in enumerate(labels)}

    model = LayoutLMv3ForTokenClassification.from_pretrained(
        config["layoutlmv3"]["base_model"],
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    if use_lora:
        from peft import LoraConfig, get_peft_model, TaskType

        lora_cfg = config["layoutlmv3"]["lora"]
        peft_config = LoraConfig(
            task_type=TaskType.TOKEN_CLS,
            r=lora_cfg["r"],
            lora_alpha=lora_cfg["alpha"],
            lora_dropout=lora_cfg["dropout"],
            target_modules=lora_cfg["target_modules"],
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

    return model


def build_processor(config: dict):
    return AutoProcessor.from_pretrained(
        config["layoutlmv3"]["base_model"], apply_ocr=False
    )


def preprocess_batch(examples, processor, label2id, max_length):
    images = [ex for ex in examples["image_path"]]
    from PIL import Image
    images = [Image.open(p).convert("RGB") for p in images]

    encoding = processor(
        images,
        examples["words"],
        boxes=examples["bboxes"],
        word_labels=[[label2id[t] for t in tags] for tags in examples["ner_tags"]],
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    return encoding


def compute_metrics(eval_pred, label_list):
    import evaluate as hf_evaluate

    seqeval = hf_evaluate.load("seqeval")
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=2)

    true_predictions = [
        [label_list[p] for (p, l) in zip(pred, lab) if l != -100]
        for pred, lab in zip(predictions, labels)
    ]
    true_labels = [
        [label_list[l] for (p, l) in zip(pred, lab) if l != -100]
        for pred, lab in zip(predictions, labels)
    ]

    results = seqeval.compute(predictions=true_predictions, references=true_labels)
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }


def train(config: dict, data_dir: str, output_dir: str, use_lora: bool, epochs: int = None):
    cfg = config["layoutlmv3"]
    labels = load_label_list(config)
    label2id = {l: i for i, l in enumerate(labels)}

    processor = build_processor(config)
    model = build_model(config, use_lora=use_lora)

    dataset = load_dataset(
        "json",
        data_files={"train": f"{data_dir}/train.jsonl", "test": f"{data_dir}/test.jsonl"},
    )

    def _map_fn(batch):
        return preprocess_batch(batch, processor, label2id, cfg["max_seq_length"])

    dataset = dataset.map(_map_fn, batched=True, remove_columns=dataset["train"].column_names)

    args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=cfg["learning_rate"],
        num_train_epochs=epochs or cfg["epochs"],
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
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
        compute_metrics=lambda p: compute_metrics(p, labels),
    )

    trainer.train()
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)
    return trainer


def extract_fields(image_path: str, checkpoint_dir: str, ocr_words: List[str], ocr_boxes: List[List[int]]):
    """Inference: given an image + OCR output (words, normalized boxes), return predicted tags."""
    processor = AutoProcessor.from_pretrained(checkpoint_dir, apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(checkpoint_dir)
    model.eval()

    from PIL import Image
    image = Image.open(image_path).convert("RGB")

    encoding = processor(image, ocr_words, boxes=ocr_boxes, return_tensors="pt", truncation=True)
    with torch.no_grad():
        outputs = model(**encoding)

    predictions = outputs.logits.argmax(-1).squeeze().tolist()
    id2label = model.config.id2label
    tags = [id2label[p] for p in predictions]
    return list(zip(ocr_words, tags))
