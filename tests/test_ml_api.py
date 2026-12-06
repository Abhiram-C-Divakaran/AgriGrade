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


def test_successful_freshness_classification_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test classify_freshness preprocessing, RGB conversion, softmax selection, and NaN rejection."""

    class FakeNoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *_args):
            return False

    class FakeArrayTensor:
        def __init__(self, arr: np.ndarray):
            self.arr = np.asarray(arr, dtype=np.float32)

        def unsqueeze(self, dim: int) -> "FakeArrayTensor":
            return FakeArrayTensor(np.expand_dims(self.arr, axis=dim))

        def to(self, _device: Any) -> "FakeArrayTensor":
            return self

        def __getitem__(self, idx: Any) -> "FakeArrayTensor":
            return FakeArrayTensor(self.arr[idx])

        def all(self) -> bool:
            return bool(np.all(self.arr))

        def item(self) -> float:
            return float(self.arr.item())

    class FakeTorch:
        @staticmethod
        def no_grad():
            return FakeNoGrad()

        @staticmethod
        def isfinite(tensor: FakeArrayTensor) -> FakeArrayTensor:
            return FakeArrayTensor(np.isfinite(tensor.arr))

        @staticmethod
        def softmax(tensor: FakeArrayTensor, dim: int = 1) -> FakeArrayTensor:
            shifted = tensor.arr - np.max(tensor.arr, axis=dim, keepdims=True)
            exp = np.exp(shifted)
            return FakeArrayTensor(exp / np.sum(exp, axis=dim, keepdims=True))

        @staticmethod
        def argmax(tensor: FakeArrayTensor) -> FakeArrayTensor:
            return FakeArrayTensor(np.array(int(np.argmax(tensor.arr))))

    captured_modes: list[str] = []

    def fake_transform(img: Image.Image) -> FakeArrayTensor:
        captured_modes.append(img.mode)
        return FakeArrayTensor(np.zeros((3, 224, 224), dtype=np.float32))

    monkeypatch.setattr(analyzer, "torch", FakeTorch)
    monkeypatch.setattr(analyzer, "DEVICE", "cpu")
    monkeypatch.setattr(analyzer, "freshness_transform", fake_transform)
    monkeypatch.setattr(analyzer, "freshness_classes", ["decayed", "fresh", "overripe", "ripe"])
    monkeypatch.setattr(
        analyzer,
        "freshness_model",
        lambda _x: FakeArrayTensor(np.array([[0.1, 2.8, 0.2, 0.4]], dtype=np.float32)),
    )

    # Pass a grayscale ("L") image to verify automatic RGB conversion
    gray_image = Image.new("L", (160, 160), color=180)
    result = analyzer.classify_freshness(gray_image)
    assert captured_modes == ["RGB"]
    assert result["stage"] == "fresh"
    assert 0.7 < result["confidence"] <= 1.0

    # Non-finite logits must raise InvalidInferenceOutputError
    monkeypatch.setattr(
        analyzer,
        "freshness_model",
        lambda _x: FakeArrayTensor(np.array([[float("nan"), 1.0, 0.0, 0.0]], dtype=np.float32)),
    )
    with pytest.raises(analyzer.InvalidInferenceOutputError):
        analyzer.classify_freshness(gray_image)


def test_defect_segmentation_selects_largest_apple_and_resizes_masks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multi-apple foreground selection, mask resizing, multi-class defects, and bbox scaling."""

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

    class FakeMultiClassYolo:
        def predict(self, **_kwargs):
            # Masks returned at 50x50 while input image is 100x200 (tests _resize_mask).
            # Small apple = 10% of 50x50; Main apple = right half (50% of 50x50 = 1250 px in 50x50).
            small_apple = np.zeros((50, 50), dtype=np.float32)
            small_apple[:10, :10] = 1.0

            main_apple = np.zeros((50, 50), dtype=np.float32)
            main_apple[:, 25:] = 1.0

            # Rot covers 20% of main apple (rows 0..9, cols 25..49 => 250 / 1250 = 20%)
            rot_mask = np.zeros((50, 50), dtype=np.float32)
            rot_mask[:10, 25:] = 1.0

            # Bruise covers 4% of main apple (rows 40..49, cols 25..29 => 50 / 1250 = 4%)
            bruise_mask = np.zeros((50, 50), dtype=np.float32)
            bruise_mask[40:, 25:30] = 1.0

            masks = np.stack([small_apple, main_apple, rot_mask, bruise_mask], axis=0)
            boxes = [
                FakeBox(0, 0.70, [0, 0, 40, 20]),
                FakeBox(0, 0.97, [100, 0, 200, 100]),
                FakeBox(1, 0.91, [100, 0, 200, 20]),
                FakeBox(3, 0.84, [100, 80, 120, 100]),
            ]
            names = {0: "apple", 1: "rot", 3: "bruise"}
            return [FakeResult(boxes, FakeMasks(masks), names)]

    monkeypatch.setattr(analyzer, "defect_model", FakeMultiClassYolo())

    img = Image.new("RGB", (200, 100), color=(200, 40, 40))
    defects, union_area = analyzer._extract_defects_and_union_area(img)
    assert len(defects) == 2
    by_type = {d["type"]: d for d in defects}
    assert by_type["rot"]["affected_area_percent"] == 20.0
    assert by_type["rot"]["severity"] == "high"
    assert by_type["rot"]["bbox"] == [500.0, 0.0, 1000.0, 200.0]
    assert by_type["bruise"]["affected_area_percent"] == 4.0
    assert by_type["bruise"]["severity"] == "medium"
    assert union_area == 24.0


def test_defect_inference_passes_pil_rgb_image_and_imgsz_640(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression guard: Ultralytics expects PIL RGB Images (numpy arrays assume OpenCV BGR)."""
    captured: dict[str, Any] = {}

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

    class SpyYolo:
        def predict(self, **kwargs):
            captured.update(kwargs)
            apple_mask = np.ones((80, 80), dtype=np.float32)
            return [
                FakeResult(
                    [FakeBox(0, 0.99, [0, 0, 80, 80])],
                    FakeMasks(np.stack([apple_mask], axis=0)),
                    {0: "apple"},
                )
            ]

    monkeypatch.setattr(analyzer, "defect_model", SpyYolo())
    rgba_img = Image.new("RGBA", (80, 80), color=(210, 45, 45, 255))
    defects, union_area = analyzer._extract_defects_and_union_area(rgba_img)

    assert defects == []
    assert union_area == 0.0
    assert isinstance(captured["source"], Image.Image)
    assert captured["source"].mode == "RGB"
    assert captured["imgsz"] == analyzer.DEFECT_IMAGE_SIZE == 640


