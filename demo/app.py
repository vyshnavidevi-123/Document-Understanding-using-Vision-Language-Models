"""
Interactive Gradio demo — upload a document image, see extracted fields and
the forgery-risk score live. This is the kind of demo link worth putting in
a resume/GitHub README under "Show Us What You've Built".

Run: python demo/app.py
"""
import json
import sys
from pathlib import Path

import gradio as gr

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.pipeline import run_pipeline  # noqa: E402


def analyze(image, doc_type):
    if image is None:
        return "Upload a document image first."
    tmp_path = "/tmp/_gradio_upload.png"
    image.save(tmp_path)
    result = run_pipeline(tmp_path, doc_type if doc_type != "auto" else None)
    return json.dumps(result, indent=2, default=str)


with gr.Blocks(title="Intelligent Document Understanding") as demo:
    gr.Markdown(
        "# Intelligent Document Understanding\n"
        "Upload an invoice, Aadhaar/PAN card, or passport. The pipeline runs "
        "forgery detection (ViT + ELA), structured field parsing (Donut), and "
        "layout-aware entity extraction (LayoutLMv3) — fine-tuned open-weight "
        "models, not a hosted LLM API call."
    )
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Document image")
            doc_type = gr.Dropdown(
                ["auto", "invoice", "form", "aadhaar", "pan", "passport"],
                value="auto", label="Document type hint",
            )
            submit = gr.Button("Analyze", variant="primary")
        with gr.Column():
            output = gr.Code(label="Extracted result (JSON)", language="json")

    submit.click(analyze, inputs=[image_input, doc_type], outputs=output)

if __name__ == "__main__":
    demo.launch()
