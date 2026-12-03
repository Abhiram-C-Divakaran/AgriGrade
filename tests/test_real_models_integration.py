from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ml_backend import analyzer
from ml_backend.main import app

ROOT = Path(__file__).resolve().parents[1]
FRESHNESS_WEIGHTS = ROOT / "models" / "apple_freshness_best.pt"
DEFECT_WEIGHTS = ROOT / "models" / "apple_defects_best.pt"
TEST_IMAGES_DIR = ROOT / "data" / "processed" / "apple_defects" / "images" / "test"

_MISSING_DEPS = [
    pkg for pkg in ("torch", "torchvision", "ultralytics") if importlib.util.find_spec(pkg) is None
]
_MISSING_WEIGHTS = [
    str(p.relative_to(ROOT)) for p in (FRESHNESS_WEIGHTS, DEFECT_WEIGHTS) if not p.exists()
]

_SKIP_REASON = ""
if _MISSING_DEPS or _MISSING_WEIGHTS:
    parts = []
    if _MISSING_WEIGHTS:
        parts.append(f"missing trained checkpoints: {', '.join(_MISSING_WEIGHTS)}")
    if _MISSING_DEPS:
        parts.append(f"missing ML packages: {', '.join(_MISSING_DEPS)}")
    _SKIP_REASON = (
        "Real trained-model integration tests skipped (" + "; ".join(parts) + "). "
        "Train both models in a Python 3.10-3.12 virtualenv to execute unmocked inference tests."
    )

requires_real_trained_models = pytest.mark.skipif(
    bool(_SKIP_REASON),
    reason=_SKIP_REASON or "Requires real trained checkpoints and ML dependencies.",
)


@requires_real_trained_models
def test_real_checkpoints_load_and_report_ready() -> None:
    analyzer.reset_model_cache()
    client = TestClient(app)

    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["ai_ready"] is True
    assert body["models"]["freshness_model_loaded"] is True
    assert body["models"]["defect_model_loaded"] is True
    assert body["models"]["errors"] == []


@requires_real_trained_models
def test_real_unmocked_inference_on_held_out_apple_image() -> None:
    if not TEST_IMAGES_DIR.is_dir():
        pytest.skip(f"Held-out test image folder not found at {TEST_IMAGES_DIR}")

    sample_images = sorted(
        p for p in TEST_IMAGES_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not sample_images:
        pytest.skip(f"No held-out apple test images found in {TEST_IMAGES_DIR}")

    sample = sample_images[0]
    mime = "image/png" if sample.suffix.lower() == ".png" else "image/jpeg"
    client = TestClient(app)

    response = client.post(
        "/api/analyze",
        files={"image": (sample.name, sample.read_bytes(), mime)},
        data={"produce_type": "apple"},
    )
    assert response.status_code == 200
    result = response.json()
    assert result["success"] is True
    assert result["provider"] == "ml"
    assert result["produce"] == "apple"
    assert 0 <= result["quality_score"] <= 100
    assert result["grade"] in {"A", "B", "C", "D", "Reject"}
    assert 0.0 <= result["ripeness"]["confidence"] <= 1.0
    assert 0.0 <= result["total_defect_area_percent"] <= 100.0
