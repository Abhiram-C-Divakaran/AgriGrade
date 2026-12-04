from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ml_backend import analyzer
from ml_backend.main import app

ROOT = Path(__file__).resolve().parents[1]
FRESHNESS_WEIGHTS = ROOT / "models" / "apple_freshness_best.pt"
DEFECT_WEIGHTS = ROOT / "models" / "apple_defects_best.pt"
FRESHNESS_TEST_DIR = ROOT / "data" / "processed" / "apple_freshness" / "test"
DEFECT_TEST_IMAGES_DIR = ROOT / "data" / "processed" / "apple_defects" / "images" / "test"

_MISSING_FRESHNESS_DEPS = [
    pkg for pkg in ("torch", "torchvision") if importlib.util.find_spec(pkg) is None
]
_MISSING_ALL_DEPS = [
    pkg for pkg in ("torch", "torchvision", "ultralytics") if importlib.util.find_spec(pkg) is None
]
_MISSING_WEIGHTS = [
    str(p.relative_to(ROOT)) for p in (FRESHNESS_WEIGHTS, DEFECT_WEIGHTS) if not p.exists()
]

_FRESHNESS_SKIP_REASON = ""
if _MISSING_FRESHNESS_DEPS or not FRESHNESS_WEIGHTS.exists():
    parts = []
    if not FRESHNESS_WEIGHTS.exists():
        parts.append("missing trained checkpoint: models/apple_freshness_best.pt")
    if _MISSING_FRESHNESS_DEPS:
        parts.append(f"missing ML packages: {', '.join(_MISSING_FRESHNESS_DEPS)}")
    _FRESHNESS_SKIP_REASON = (
        "Real freshness-model integration tests skipped (" + "; ".join(parts) + "). "
        "Train the freshness classifier (`python training/train_freshness.py`) to run unmocked freshness tests."
    )

_FULL_SKIP_REASON = ""
if _MISSING_ALL_DEPS or _MISSING_WEIGHTS:
    parts = []
    if _MISSING_WEIGHTS:
        parts.append(f"missing trained checkpoints: {', '.join(_MISSING_WEIGHTS)}")
    if _MISSING_ALL_DEPS:
        parts.append(f"missing ML packages: {', '.join(_MISSING_ALL_DEPS)}")
    _FULL_SKIP_REASON = (
        "Full dual-model integration tests skipped (" + "; ".join(parts) + "). "
        "Train both freshness and defect segmentation models to execute full end-to-end unmocked ML inference."
    )

requires_real_freshness_model = pytest.mark.skipif(
    bool(_FRESHNESS_SKIP_REASON),
    reason=_FRESHNESS_SKIP_REASON or "Requires real trained freshness checkpoint.",
)

requires_real_trained_models = pytest.mark.skipif(
    bool(_FULL_SKIP_REASON),
    reason=_FULL_SKIP_REASON or "Requires real trained freshness + defect checkpoints.",
)


@requires_real_freshness_model
def test_real_freshness_checkpoint_loads_and_classifies_held_out_image() -> None:
    """Verify real models/apple_freshness_best.pt loads cleanly and runs unmocked inference."""
    assert FRESHNESS_WEIGHTS.stat().st_size > 0
    analyzer.reset_model_cache()
    status = analyzer.initialize_models()

    assert status["freshness_weights_present"] is True
    assert status["freshness_model_loaded"] is True
    assert set(analyzer.freshness_classes) == {"fresh", "ripe", "overripe", "decayed"}
    assert not any(err.startswith("freshness:") for err in status["errors"])

    # Run unmocked inference on a real held-out test apple image when available (otherwise a valid RGB test image)
    sample_image = None
    if FRESHNESS_TEST_DIR.is_dir():
        candidates = sorted(
            p
            for p in FRESHNESS_TEST_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        if candidates:
            with Image.open(candidates[0]) as opened:
                sample_image = opened.convert("RGB")
    if sample_image is None:
        sample_image = Image.new("RGB", (224, 224), color=(190, 45, 40))

    pred = analyzer.classify_freshness(sample_image)
    assert pred["stage"] in {"fresh", "ripe", "overripe", "decayed"}
    assert 0.0 <= float(pred["confidence"]) <= 1.0

    # If defect weights are still absent, /health must remain HTTP 503 (never falsely report full readiness)
    if not DEFECT_WEIGHTS.exists():
        client = TestClient(app)
        health = client.get("/health")
        assert health.status_code == 503
        body = health.json()
        assert body["ai_ready"] is False
        assert body["models"]["freshness_model_loaded"] is True
        assert body["models"]["defect_model_loaded"] is False
        assert "models/apple_defects_best.pt" in body["models"]["missing_files"]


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
    if not DEFECT_TEST_IMAGES_DIR.is_dir():
        pytest.skip(f"Held-out test image folder not found at {DEFECT_TEST_IMAGES_DIR}")

    sample_images = sorted(
        p
        for p in DEFECT_TEST_IMAGES_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not sample_images:
        pytest.skip(f"No held-out apple test images found in {DEFECT_TEST_IMAGES_DIR}")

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
