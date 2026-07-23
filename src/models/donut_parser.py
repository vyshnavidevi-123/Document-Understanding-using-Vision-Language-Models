"""
Fine-tunes Donut (Document Understanding Transformer) to read a raw document
image and directly decode a structured output string — no separate OCR
step at inference time, which makes it well suited to messy/skewed phone
photos of Aadhaar cards, PAN cards, and passports.

We fine-tune it as a document-parsing task: image in, JSON-like tag sequence
out, e.g.:
  <s_idcard><s_doc_type>aadhaar</s_doc_type><s_name>RAVI KUMAR</s_name>
  <s_dob>12/05/1990</s_dob><s_id_number>1234 5678 9012</s_id_number></s_idcard>

This is the same "OCR-free VQA/parsing" idea DocVQA fine-tuning uses
(see prepare_docvqa.py) — same base architecture, different target schema.
"""
import json
import random

import torch
from datasets import load_dataset
from PIL import Image
from transformers import (
    DonutProcessor,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    VisionEncoderDecoderModel,
)

# Extra special tokens for our ID-document parsing schema, added on top of
# Donut's base vocabulary.
SPECIAL_TOKENS = [
    "<s_idcard>", "</s_idcard>",
    "<s_doc_type>", "</s_doc_type>",
    "<s_name>", "</s_name>",
    "<s_dob>", "</s_dob>",
    "<s_id_number>", "</s_id_number>",
    "<s_address>", "</s_address>",
    "<s_docvqa>", "</s_docvqa>",
    "<s_question>", "</s_question>",
    "<s_answer>", "</s_answer>",
]


def build_processor_and_model(config: dict):
    cfg = config["donut"]
    processor = DonutProcessor.from_pretrained(cfg["base_model"])
    model = VisionEncoderDecoderModel.from_pretrained(cfg["base_model"])

    processor.tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    model.decoder.resize_token_embeddings(len(processor.tokenizer))

    processor.image_processor.size = cfg["image_size"]
    processor.image_processor.do_align_long_axis = False

    model.config.decoder_start_token_id = processor.tokenizer.convert_tokens_to_ids(["<s>"])[0]
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.max_length = cfg["max_length"]

    return processor, model


def preprocess(batch, processor, max_length):
    images = [Image.open(p).convert("RGB") for p in batch["image_path"]]
    pixel_values = processor(images=images, random_padding=True, return_tensors="pt").pixel_values

    targets = processor.tokenizer(
        batch["target_sequence"],
        add_special_tokens=False,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    ).input_ids
    targets[targets == processor.tokenizer.pad_token_id] = -100

    return {"pixel_values": pixel_values, "labels": targets}


def train(config: dict, data_dir: str, output_dir: str, epochs: int = None):
    cfg = config["donut"]
    processor, model = build_processor_and_model(config)

    dataset = load_dataset(
        "json",
        data_files={"train": f"{data_dir}/train.jsonl", "test": f"{data_dir}/val.jsonl"},
    )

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
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        num_train_epochs=epochs or cfg["epochs"],
        evaluation_strategy="epoch",
        save_strategy="epoch",
        fp16=torch.cuda.is_available(),
        logging_steps=25,
        report_to=[],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
    )

    trainer.train()
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)
    return trainer


def parse_document(image_path: str, checkpoint_dir: str) -> dict:
    """Runs the fine-tuned Donut model on a raw document image and returns parsed fields."""
    processor = DonutProcessor.from_pretrained(checkpoint_dir)
    model = VisionEncoderDecoderModel.from_pretrained(checkpoint_dir)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values

    task_prompt = "<s_idcard>"
    decoder_input_ids = processor.tokenizer(
        task_prompt, add_special_tokens=False, return_tensors="pt"
    ).input_ids

    with torch.no_grad():
        outputs = model.generate(
            pixel_values,
            decoder_input_ids=decoder_input_ids,
            max_length=model.config.max_length,
            eos_token_id=processor.tokenizer.eos_token_id,
            pad_token_id=processor.tokenizer.pad_token_id,
        )

    sequence = processor.batch_decode(outputs, skip_special_tokens=False)[0]
    return processor.token2json(sequence)
