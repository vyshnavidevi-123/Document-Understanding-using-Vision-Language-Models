# Intelligent Document Understanding System

A multimodal document AI pipeline that reads invoices, ID documents (Aadhaar/PAN/passport),
extracts structured fields (names, dates, tables), and flags likely-forged documents —
built by fine-tuning open-weight Vision-Language / Document AI models rather than
calling a hosted LLM API.

## What this project demonstrates

| Capability | Model | Technique |
|---|---|---|
| Layout-aware entity extraction (names, dates, invoice fields, key-value pairs) | **LayoutLMv3** (microsoft/layoutlmv3-base) | Token classification fine-tuning, optional **LoRA/PEFT** |
| Handwritten / printed text recognition (OCR) | **TrOCR** (microsoft/trocr-base-handwritten & -printed) | Seq2Seq fine-tuning |
| Document parsing / VQA (structured JSON from Aadhaar, PAN, passports, invoices) | **Donut** (naver-clova-ix/donut-base) | OCR-free document parsing, Seq2Seq fine-tuning |
| Forged/tampered document detection | **ViT** (google/vit-base-patch16-224) | Binary classification on RGB + Error-Level-Analysis (ELA) input, fine-tuning |
| End-to-end orchestration | — | Custom pipeline routing document type → correct model |

**Stack:** Python, PyTorch, Hugging Face `transformers`, `datasets`, `peft` (LoRA), `accelerate`
(mixed precision + multi-GPU ready), `evaluate`, Gradio (demo UI), ONNX export for inference
optimization.

This directly targets the skills in HyperVerge's Deep Learning / ML Research Intern
(LLMs & Vision Language Models) role: hands-on PyTorch model training (not just API calls),
transformer fine-tuning, PEFT/LoRA, document/OCR/multimodal problems, and Hugging Face ecosystem.

## Datasets

| Dataset | Used for | Source |
|---|---|---|
| **FUNSD** | Form understanding / key-value & entity extraction (LayoutLMv3) | https://guillaumejaume.github.io/FUNSD/ |
| **DocVQA** | Document visual question answering (Donut) | https://www.docvqa.org/ |
| **RVL-CDIP** | Document type classification (16 classes: invoice, form, letter, etc.) | https://www.cs.cmu.edu/~aharley/rvl-cdip/ |
| **IIT-CDIP** | Large-scale pretraining corpus (used for domain-adaptive pretraining, optional) | https://ir.nist.gov/cdip/ |

Dataset download/preprocessing scripts are in `src/data/`. Datasets are NOT bundled in this
repo (they're large and license-gated) — run the prep scripts, which download and convert
them into the format each model expects.

## Project structure

```
intelligent-document-understanding/
├── README.md
├── requirements.txt
├── configs/
│   └── config.yaml              # all hyperparameters in one place
├── src/
│   ├── data/
│   │   ├── prepare_funsd.py     # FUNSD -> LayoutLMv3 token-classification format
│   │   ├── prepare_docvqa.py    # DocVQA -> Donut seq2seq format
│   │   ├── prepare_rvlcdip.py   # RVL-CDIP -> ViT classification format
│   │   └── synthetic_forgery.py # generates tampered/genuine pairs via ELA for the forgery detector
│   ├── models/
│   │   ├── layoutlmv3_extractor.py  # fine-tune + inference: entity/field extraction
│   │   ├── trocr_recognizer.py      # fine-tune + inference: text-line OCR
│   │   ├── donut_parser.py          # fine-tune + inference: doc -> structured JSON
│   │   └── forgery_detector.py      # fine-tune + inference: genuine vs tampered
│   ├── pipeline.py              # end-to-end: routes a raw doc image through the right models
│   ├── train.py                 # single CLI entry point for all 4 models, supports --use_lora
│   └── evaluate.py              # computes F1 / CER / WER / accuracy per task
├── demo/
│   └── app.py                   # Gradio demo: upload a document, see extracted fields live
├── sample_data/                 # a couple of placeholder images for smoke-testing the pipeline
└── tests/
    └── test_pipeline.py         # sanity tests that don't require trained weights
```

## Quickstart

This repo is built to run on a free-tier GPU notebook (Google Colab / Kaggle) since
LayoutLMv3/Donut fine-tuning needs a GPU.

```bash
git clone <your-repo-url>
cd intelligent-document-understanding
pip install -r requirements.txt

# 1. Prepare data (downloads + converts each dataset)
python src/data/prepare_funsd.py --output_dir data/funsd
python src/data/prepare_docvqa.py --output_dir data/docvqa
python src/data/prepare_rvlcdip.py --output_dir data/rvlcdip --num_classes 16
python src/data/synthetic_forgery.py --input_dir data/rvlcdip/images --output_dir data/forgery

# 2. Fine-tune (LoRA is optional but recommended on free-tier GPUs — cuts trainable params ~95%)
python src/train.py --task layoutlmv3 --data_dir data/funsd --use_lora --epochs 15
python src/train.py --task donut --data_dir data/docvqa --epochs 10
python src/train.py --task trocr --data_dir data/funsd --epochs 8
python src/train.py --task forgery --data_dir data/forgery --epochs 10

# 3. Evaluate (writes metrics.json per task — THESE are the numbers to put on your resume)
python src/evaluate.py --task layoutlmv3 --checkpoint checkpoints/layoutlmv3
python src/evaluate.py --task donut --checkpoint checkpoints/donut
python src/evaluate.py --task forgery --checkpoint checkpoints/forgery

# 4. Run the end-to-end pipeline on a single document
python src/pipeline.py --image sample_data/sample_invoice.png

# 5. Launch the interactive demo
python demo/app.py
```

## Why LoRA/PEFT

`--use_lora` freezes the base transformer and injects low-rank adapters into the attention
projection layers (`query`, `value`), so you fine-tune ~1-3% of parameters instead of the
full model. On a free Colab T4 (16GB), this is the difference between LayoutLMv3 fitting
in memory with room for a real batch size vs. OOM-ing on full fine-tuning.

## Notes on honesty

The metrics.json files produced by `evaluate.py` are the source of truth. Do not report
numbers you haven't actually produced by running training — the code here is real and will
produce real numbers once you run it against the datasets on a GPU.
