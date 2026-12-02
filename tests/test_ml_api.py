from __future__ import annotations

import io
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ml_backend import analyzer
from ml_backend.main import app


def make_image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (120, 120), color=(210, 45, 45)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture(autouse=True)
def reset_analyzer_state(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Isolate model paths and cached state for every test without touching real weights."""
    analyzer.reset_model_cache()
    monkeypatch.setattr(analyzer, "FRESHNESS_WEIGHTS", tmp_path / "missing_freshness.pt")
    monkeypatch.setattr(analyzer, "DEFECT_WEIGHTS", tmp_path / "missing_defects.pt")
    yield
    analyzer.reset_model_cache()


client = TestClient(app)


def test_health_reports_unready_when_weights_missing() -> None:
    response = client.get("/health")
    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "degraded"
    assert data["ai_ready"] is False
    assert data["supported_produce"] == ["apple"]

    models = data["models"]
    assert models["ready"] is False
    assert models["freshness_model_loaded"] is False
    assert models["defect_model_loaded"] is False
    assert models["freshness_weights_present"] is False
    assert models["defect_weights_present"] is False
    assert "models/apple_freshness_best.pt" in models["missing_files"]
    assert "models/apple_defects_best.pt" in models["missing_files"]
    assert isinstance(models["missing_dependencies"], list)
    assert isinstance(models["errors"], list)
    assert isinstance(models["device"], str)

    api_health = client.get("/api/health")
    assert api_health.status_code == 503
    assert api_health.json()["ai_ready"] is False


def test_partially_loaded_pipeline_is_not_reported_as_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analyzer, "freshness_model", object())
    monkeypatch.setattr(analyzer, "defect_model", None)

    response = client.get("/health")
    assert response.status_code == 503
    data = response.json()
    assert data["ai_ready"] is False
    assert data["models"]["ready"] is False
    assert data["models"]["freshness_model_loaded"] is True
    assert data["models"]["defect_model_loaded"] is False
    assert "partially loaded" in data["message"].lower()


def test_ready_pipeline_health_and_no_unnecessary_reloads(monkeypatch: pytest.MonkeyPatch) -> None:
    load_calls = {"count": 0}
    original_file_sig = analyzer._file_signature

    def spy_file_sig(path):
        load_calls["count"] += 1
        return original_file_sig(path)

    monkeypatch.setattr(analyzer, "freshness_model", object())
    monkeypatch.setattr(analyzer, "defect_model", object())
    monkeypatch.setattr(analyzer, "_file_signature", spy_file_sig)

    r1 = client.get("/health")
    r2 = client.get("/health")
    assert r1.status_code == 200
    assert r1.json()["ai_ready"] is True
    assert r1.json()["status"] == "ok"
    assert r2.status_code == 200
    # Because both models are resident in memory, _load_models returns immediately without stat/reload.
    assert load_calls["count"] == 0


def test_invalid_image_uploads_rejected() -> None:
    # Unsupported MIME type
    r = client.post(
        "/api/analyze",
        files={"image": ("notes.txt", b"hello", "text/plain")},
        data={"produce_type": "apple"},
    )
    assert r.status_code == 415

    # Empty file
    r = client.post(
        "/api/analyze",
        files={"image": ("empty.jpg", b"", "image/jpeg")},
        data={"produce_type": "apple"},
    )
    assert r.status_code == 400

    # Corrupted bytes with valid MIME
    r = client.post(
        "/api/analyze",
        files={"image": ("corrupt.jpg", b"not-an-image-at-all", "image/jpeg")},
        data={"produce_type": "apple"},
    )
    assert r.status_code == 400

    # Oversized >10MB upload
    oversized = b"\xff\xd8\xff" + b"\x00" * (10 * 1024 * 1024 + 16)
    r = client.post(
        "/api/analyze",
        files={"image": ("huge.jpg", oversized, "image/jpeg")},
        data={"produce_type": "apple"},
    )
    assert r.status_code == 413

    # Empty produce type
    r = client.post(
        "/api/analyze",
        files={"image": ("apple.jpg", make_image_bytes(), "image/jpeg")},
        data={"produce_type": "   "},
    )
    assert r.status_code == 400


@pytest.mark.parametrize("produce", ["banana", "mango", "tomato", "orange"])
def test_unsupported_produce_types_rejected_with_422(produce: str) -> None:
    r = client.post(
        "/api/analyze",
        files={"image": (f"{produce}.jpg", make_image_bytes(), "image/jpeg")},
        data={"produce_type": produce},
    )
    assert r.status_code == 422
    assert "apple only" in r.json()["detail"].lower()


def test_missing_model_weights_returns_503_never_fabricates() -> None:
    r = client.post(
        "/api/analyze",
        files={"image": ("apple.jpg", make_image_bytes("JPEG"), "image/jpg")},
        data={"produce_type": "apple"},
    )
    assert r.status_code == 503
    body = r.json()
    assert "missing" in body["detail"].lower()
    assert "quality_score" not in body


def test_invalid_inference_outputs_return_502_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analyzer, "freshness_model", object())
    monkeypatch.setattr(analyzer, "defect_model", object())

    # 1. NaN freshness confidence -> 502
    monkeypatch.setattr(
        analyzer,
        "classify_freshness",
        lambda _img: {"stage": "ripe", "confidence": float("nan")},
    )
    monkeypatch.setattr(analyzer, "detect_defects", lambda _img: [])

    r = client.post(
        "/api/analyze",
        files={"image": ("apple.jpg", make_image_bytes(), "image/jpeg")},
        data={"produce_type": "apple"},
    )
    assert r.status_code == 502
    assert "invalid inference output" in r.json()["detail"].lower()

    # 2. Unrecognized freshness stage -> 502
    monkeypatch.setattr(
        analyzer,
        "classify_freshness",
        lambda _img: {"stage": "alien_stage", "confidence": 0.9},
    )
    r = client.post(
        "/api/analyze",
        files={"image": ("apple.jpg", make_image_bytes(), "image/jpeg")},
        data={"produce_type": "apple"},
    )
    assert r.status_code == 502

    # 3. Malformed defect bbox (x2 <= x1) -> 502
    monkeypatch.setattr(
        analyzer,
        "classify_freshness",
        lambda _img: {"stage": "ripe", "confidence": 0.9},
    )
    monkeypatch.setattr(
        analyzer,
        "detect_defects",
        lambda _img: [
            {
                "type": "bruise",
                "confidence": 0.85,
                "severity": "medium",
                "affected_area_percent": 5.0,
                "bbox": [500, 200, 100, 400],
            }
        ],
    )
    r = client.post(
        "/api/analyze",
        files={"image": ("apple.jpg", make_image_bytes(), "image/jpeg")},
        data={"produce_type": "apple"},
    )
    assert r.status_code == 502


def test_produce_foreground_not_detected_returns_422(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analyzer, "freshness_model", object())
    monkeypatch.setattr(analyzer, "defect_model", object())
    monkeypatch.setattr(
        analyzer,
        "classify_freshness",
        lambda _img: {"stage": "fresh", "confidence": 0.91},
    )

    def raise_missing_apple(_img):
        raise analyzer.ProduceDetectionError(
            "Apple foreground was not detected. Capture one clearly visible apple and retry."
        )

    monkeypatch.setattr(analyzer, "detect_defects", raise_missing_apple)

    r = client.post(
        "/api/analyze",
        files={"image": ("apple.png", make_image_bytes("PNG"), "image/png")},
        data={"produce_type": "apple"},
    )
    assert r.status_code == 422
    assert "apple foreground" in r.json()["detail"].lower()


def test_overlapping_masks_compute_consistent_union_area(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _extract_defects_and_union_area computes true union area for overlapping masks."""

    class FakeScalar:
        def __init__(self, value: float):
            self._v = value

        def item(self) -> float:
            return self._v

    class FakeTensor:
        def __init__(self, arr: np.ndarray):
            self._arr = arr

        def detach(self) -> "FakeTensor":
            return self

        def cpu(self) -> "FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def tolist(self) -> list[Any]:
            return self._arr.tolist()

    class FakeBox:
        def __init__(self, cls_id: int, conf: float, coords: list[float]):
            self.cls = FakeScalar(cls_id)
            self.conf = FakeScalar(conf)
            self.xyxy = [FakeTensor(np.array(coords, dtype=np.float32))]

    class FakeMasks:
        def __init__(self, data: np.ndarray):
            self.data = FakeTensor(data)

    class FakeResult:
        def __init__(self, boxes, masks, names):
            self.boxes = boxes
            self.masks = masks
            self.names = names

    class FakeYoloModel:
        def predict(self, **_kwargs):
            # 100x100 image; apple fills 100% (10,000 px).
            # Two identical overlapping bruise masks covering top-left 10x10 (100 px = 1.0% each).
            # Union area MUST be 1.0%, NOT double-counted as 2.0%!
            apple_mask = np.ones((100, 100), dtype=np.float32)
            defect_a = np.zeros((100, 100), dtype=np.float32)
            defect_a[:10, :10] = 1.0
            defect_b = np.zeros((100, 100), dtype=np.float32)
            defect_b[:10, :10] = 1.0

            masks = np.stack([apple_mask, defect_a, defect_b], axis=0)
            boxes = [
                FakeBox(0, 0.98, [0, 0, 100, 100]),
                FakeBox(3, 0.86, [0, 0, 10, 10]),
                FakeBox(3, 0.80, [0, 0, 10, 10]),
            ]
            names = {0: "apple", 3: "bruise"}
            return [FakeResult(boxes, FakeMasks(masks), names)]

    monkeypatch.setattr(analyzer, "freshness_model", object())
    monkeypatch.setattr(analyzer, "defect_model", FakeYoloModel())
    monkeypatch.setattr(
        analyzer,
        "classify_freshness",
        lambda _img: {"stage": "fresh", "confidence": 0.94},
    )

    r = client.post(
        "/api/analyze",
        files={"image": ("apple.png", make_image_bytes("PNG", size=(100, 100)), "image/png")},
        data={"produce_type": "apple"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["success"] is True
    assert body["provider"] == "ml"
    assert body["produce"] == "apple"
    assert body["total_defect_area_percent"] == 1.0
    assert len(body["defects"]) == 2
    assert 0 <= body["quality_score"] <= 100
    assert 0.0 <= body["model_confidence"] <= 1.0
