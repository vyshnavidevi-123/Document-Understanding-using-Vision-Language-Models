"""
Fine-tunes TrOCR (a Vision Transformer encoder + text decoder) for text-line
recognition — reading individual cropped text fields (a name field, a date
field, a table cell) into a string. This is what feeds clean text into the
LayoutLMv3 extractor when documents don't already have ground-truth OCR.

Base checkpoint: microsoft/trocr-base-printed (swap for -handwritten to
target handwritten forms/signatures).
"""
import evaluate as hf_evaluate
import torch
from datasets import load_dataset
from PIL import Image
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrOCRProcessor,
    VisionEncoderDecoderModel,
)

cer_metric = hf_evaluate.load("cer")
wer_metric = hf_evaluate.load("wer")


def build_processor_and_model(config: dict):
    cfg = config["trocr"]
    processor = TrOCRProcessor.from_pretrained(cfg["base_model"])
    model = VisionEncoderDecoderModel.from_pretrained(cfg["base_model"])

    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.config.eos_token_id = processor.tokenizer.sep_token_id
    model.config.max_length = cfg["max_length"]
    model.config.early_stopping = True
    model.config.no_repeat_ngram_size = 3

    return processor, model


def preprocess(batch, processor, max_length):
    images = [Image.open(p).convert("RGB") for p in batch["image_path"]]
    pixel_values = processor(images=images, return_tensors="pt").pixel_values

    labels = processor.tokenizer(
        batch["text"], padding="max_length", max_length=max_length, truncation=True
    ).input_ids
    labels = [[l if l != processor.tokenizer.pad_token_id else -100 for l in seq] for seq in labels]

    return {"pixel_values": pixel_values, "labels": labels}


def compute_metrics(eval_pred, processor):
    pred_ids, label_ids = eval_pred
    pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
    label_str = processor.batch_decode(label_ids, skip_special_tokens=True)

    cer = cer_metric.compute(predictions=pred_str, references=label_str)
    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    return {"cer": cer, "wer": wer}


def train(config: dict, data_dir: str, output_dir: str, epochs: int = None):
    cfg = config["trocr"]
    processor, model = build_processor_and_model(config)

    dataset = load_dataset(
        "json",
        data_files={"train": f"{data_dir}/train_lines.jsonl", "test": f"{data_dir}/test_lines.jsonl"},
    )
    # Expected schema per line: {"image_path": "...", "text": "ground truth transcription"}

    dataset = dataset.map(
        lambda b: preprocess(b, processor, cfg["max_length"]),
        batched=True,
        remove_columns=dataset["train"].column_names,
    )

    args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        predict_with_generate=True,
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        learning_rate=cfg["learning_rate"],
        num_train_epochs=epochs or cfg["epochs"],
        evaluation_strategy="epoch",
        save_strategy="epoch",
        fp16=torch.cuda.is_available(),
        logging_steps=25,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        report_to=[],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        compute_metrics=lambda p: compute_metrics(p, processor),
    )

    trainer.train()
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)
    return trainer


def recognize_text(image_path: str, checkpoint_dir: str) -> str:
    processor = TrOCRProcessor.from_pretrained(checkpoint_dir)
    model = VisionEncoderDecoderModel.from_pretrained(checkpoint_dir)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    with torch.no_grad():
        generated_ids = model.generate(pixel_values, max_length=128)
    return processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
