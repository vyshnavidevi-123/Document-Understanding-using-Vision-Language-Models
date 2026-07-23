"""
Lightweight sanity tests that don't require downloaded datasets or trained
checkpoints — run these first to confirm the environment is set up correctly.

Run: pytest tests/test_pipeline.py -v
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))


def test_config_loads():
    from src.train import load_config
    config = load_config("configs/config.yaml")
    assert "layoutlmv3" in config
    assert "donut" in config
    assert "trocr" in config
    assert "forgery" in config


def test_ela_computation():
    from PIL import Image
    from src.data.synthetic_forgery import compute_ela

    img = Image.new("RGB", (100, 100), color=(255, 0, 0))
    ela = compute_ela(img)
    assert ela.size == (100, 100)


def test_tamper_functions_run():
    from PIL import Image
    from src.data.synthetic_forgery import tamper_copy_move, tamper_text_overlay, tamper_recompress

    img = Image.new("RGB", (200, 200), color=(255, 255, 255))
    for fn in (tamper_copy_move, tamper_text_overlay, tamper_recompress):
        out = fn(img)
        assert out.size[0] > 0 and out.size[1] > 0


def test_normalize_bbox():
    from src.data.prepare_funsd import normalize_bbox
    box = normalize_bbox([0, 0, 100, 50], width=200, height=100)
    assert box == [0, 0, 500, 500]
