"""
End-to-end orchestration: given a raw document image, this:
  1. Runs the forgery detector (ELA + ViT) -> genuine/tampered probability
  2. Runs Donut to classify + parse the document into structured fields
     (works well for ID cards / passports where the layout is templated)
  3. Falls back to LayoutLMv3 (+ an OCR engine for word boxes) for
     less-templated documents like invoices with variable layouts
  4. Returns one unified JSON result

Usage:
    python src/pipeline.py --image sample_data/sample_invoice.png
"""
import argparse
import json

import pytesseract
from PIL import Image

CHECKPOINTS = {
    "donut": "checkpoints/donut",
    "layoutlmv3": "checkpoints/layoutlmv3",
    "forgery": "checkpoints/forgery",
}


def get_ocr_words_and_boxes(image_path: str):
    """Runs Tesseract to get word-level boxes for LayoutLMv3 (which needs boxes as
    input rather than doing OCR itself). Boxes are normalized to a 0-1000 scale."""
    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    words, boxes = [], []
    for i, text in enumerate(data["text"]):
        if not text.strip():
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        words.append(text)
        boxes.append([
            int(1000 * x / width),
            int(1000 * y / height),
            int(1000 * (x + w) / width),
            int(1000 * (y + h) / height),
        ])
    return words, boxes


def run_pipeline(image_path: str, doc_type_hint: str = None):
    result = {"image_path": image_path}

    # 1. Forgery check
    try:
        from src.models.forgery_detector import predict as forgery_predict
        result["forgery_check"] = forgery_predict(image_path, CHECKPOINTS["forgery"])
    except Exception as e:
        result["forgery_check"] = {"error": f"forgery model not available: {e}"}

    # 2. Structured parse via Donut (best for templated ID docs)
    if doc_type_hint in (None, "idcard", "aadhaar", "pan", "passport"):
        try:
            from src.models.donut_parser import parse_document
            result["donut_parse"] = parse_document(image_path, CHECKPOINTS["donut"])
        except Exception as e:
            result["donut_parse"] = {"error": f"donut model not available: {e}"}

    # 3. Field extraction via LayoutLMv3 (best for variable-layout invoices/forms)
    if doc_type_hint in (None, "invoice", "form"):
        try:
            from src.models.layoutlmv3_extractor import extract_fields
            words, boxes = get_ocr_words_and_boxes(image_path)
            result["layoutlmv3_fields"] = extract_fields(
                image_path, CHECKPOINTS["layoutlmv3"], words, boxes
            )
        except Exception as e:
            result["layoutlmv3_fields"] = {"error": f"layoutlmv3 model not available: {e}"}

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--doc_type", default=None, choices=[None, "idcard", "aadhaar", "pan", "passport", "invoice", "form"])
    args = parser.parse_args()

    result = run_pipeline(args.image, args.doc_type)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
