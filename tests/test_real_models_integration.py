from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, UnidentifiedImageError

from ml_backend import analyzer
from ml_backend.main import app

ROOT = Path(__file__).resolve().parents[1]
FRESHNESS_WEIGHTS = ROOT / "models" / "apple_freshness_best.pt"
DEFECT_WEIGHTS = ROOT / "models" / "apple_defects_best.pt"
FRESHNESS_TEST_DIR = ROOT / "data" / "processed" / "apple_freshness" / "test"
DEFECT_TEST_IMAGES_DIR = ROOT / "data" / "processed" / "apple_defects" / "images" / "test"
REAL_WORLD_TEST_DIR = ROOT / "data" / "real_world_test"

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VALID_FRESHNESS_STAGES = {"fresh", "ripe", "overripe", "decayed"}
VALID_DEFECT_CLASSES = {
    "rot",
    "mold",
    "bruise",
    "dark_spot",
    "cut",
    "crack",
    "discoloration",
    "pest_damage",
}

_MISSING_FRESHNESS_DEPS = [
    pkg for pkg in ("torch", "torchvision") if importlib.util.find_spec(pkg) is None
]
_MISSING_DEFECT_DEPS = [
    pkg for pkg in ("ultralytics",) if importlib.util.find_spec(pkg) is None
]
_MISSING_ALL_DEPS = [
    pkg for pkg in ("torch", "torchvision", "ultralytics") if importlib.util.find_spec(pkg) is None
]
_MISSING_WEIGHTS = [
    str(p.relative_to(ROOT)).replace("\\", "/")
    for p in (FRESHNESS_WEIGHTS, DEFECT_WEIGHTS)
    if not p.exists()
]


def _build_skip_reason(scope: str, missing_weights: list[str], missing_deps: list[str], guidance: str) -> str:
    if not missing_weights and not missing_deps:
        return ""
    parts: list[str] = []
    if missing_weights:
        parts.append(f"missing trained checkpoints: {', '.join(missing_weights)}")
    if missing_deps:
        parts.append(f"missing ML packages: {', '.join(missing_deps)}")
    return f"{scope} skipped ({'; '.join(parts)}). {guidance}"


_FRESHNESS_SKIP_REASON = _build_skip_reason(
    scope="Real freshness checkpoint test",
    missing_weights=[] if FRESHNESS_WEIGHTS.exists() else ["models/apple_freshness_best.pt"],
    missing_deps=_MISSING_FRESHNESS_DEPS,
    guidance="Train the freshness classifier (`python training/train_freshness.py`) to run unmocked freshness tests.",
)

_DEFECT_SKIP_REASON = _build_skip_reason(
    scope="Real defect segmentation test",
    missing_weights=[] if DEFECT_WEIGHTS.exists() else ["models/apple_defects_best.pt"],
    missing_deps=_MISSING_DEFECT_DEPS,
    guidance="Complete human defect polygon annotation and pass `python training/prepare_all_data.py` before training `python training/train_defects.py`.",
)

_FULL_SKIP_REASON = _build_skip_reason(
    scope="Full dual-model integration test",
    missing_weights=_MISSING_WEIGHTS,
    missing_deps=_MISSING_ALL_DEPS,
    guidance="Train both freshness and defect segmentation models to execute full end-to-end unmocked ML inference.",
)

requires_real_freshness_model = pytest.mark.skipif(
    bool(_FRESHNESS_SKIP_REASON),
    reason=_FRESHNESS_SKIP_REASON or "Requires real trained freshness checkpoint.",
)

requires_real_defect_model = pytest.mark.skipif(
    bool(_DEFECT_SKIP_REASON),
    reason=_DEFECT_SKIP_REASON or "Requires real trained defect segmentation checkpoint.",
)

requires_real_trained_models = pytest.mark.skipif(
    bool(_FULL_SKIP_REASON),
    reason=_FULL_SKIP_REASON or "Requires real trained freshness + defect checkpoints.",
)


def _find_real_held_out_image(*directories: Path) -> Path | None:
    """Locate an actual readable held-out apple photograph on disk; never generate synthetic fallbacks."""
    for directory in directories:
        if not directory.is_dir():
            continue
        for candidate in sorted(directory.rglob("*")):
            if not candidate.is_file() or candidate.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                continue
            if candidate.stat().st_size <= 0:
                continue
            try:
                with Image.open(candidate) as opened:
                    width, height = opened.size
                if width >= 128 and height >= 128:
                    return candidate
            except (UnidentifiedImageError, OSError, ValueError):
                continue
    return None


def _polygon_area_1000(points: list[list[float]]) -> float:
    """Compute polygon area in normalized 0..1000 coordinate space via the shoelace formula."""
    if len(points) < 3:
        return 0.0
    total = 0.0
    for idx, (x1, y1) in enumerate(points):
        x2, y2 = points[(idx + 1) % len(points)]
        total += float(x1) * float(y2) - float(x2) * float(y1)
    return abs(total) * 0.5


def _assert_valid_mask_polygon(points: object, *, min_area_1000: float = 0.0) -> None:
    assert isinstance(points, list) and len(points) >= 3, "Mask polygon must contain at least 3 vertices."
    for vertex in points:
        assert isinstance(vertex, (list, tuple)) and len(vertex) == 2
        x, y = float(vertex[0]), float(vertex[1])
        assert math.isfinite(x) and math.isfinite(y)
        assert 0.0 <= x <= 1000.0
        assert 0.0 <= y <= 1000.0
    area = _polygon_area_1000(points)
    assert area > min_area_1000, f"Segmentation mask polygon area ({area:.2f}) must exceed {min_area_1000}."


# ---------------------------------------------------------------------------
# 1. Checkpoint loading tests
# ---------------------------------------------------------------------------


@requires_real_freshness_model
def test_real_freshness_checkpoint_loads() -> None:
    """Verify real models/apple_freshness_best.pt loads cleanly with the canonical 4 freshness classes."""
    assert FRESHNESS_WEIGHTS.stat().st_size > 0
    analyzer.reset_model_cache()
    status = analyzer.initialize_models()

    assert status["freshness_weights_present"] is True
    assert status["freshness_model_loaded"] is True
    assert set(analyzer.freshness_classes) == VALID_FRESHNESS_STAGES
    assert not any(err.startswith("freshness:") for err in status["errors"])


@requires_real_defect_model
def test_real_defect_checkpoint_loads() -> None:
    """Verify real models/apple_defects_best.pt loads cleanly into YOLO11-seg."""
    assert DEFECT_WEIGHTS.stat().st_size > 0
    analyzer.reset_model_cache()
    status = analyzer.initialize_models()

    assert status["defect_weights_present"] is True
    assert status["defect_model_loaded"] is True
    assert not any(err.startswith("defects:") for err in status["errors"])


# ---------------------------------------------------------------------------
# 2. Missing-checkpoint readiness behavior
# ---------------------------------------------------------------------------


def test_missing_checkpoint_readiness_behavior_never_reports_ready() -> None:
    """FastAPI must report HTTP 503 and ai_ready=False whenever either real checkpoint or dependency is absent."""
    if not _FULL_SKIP_REASON:
        pytest.skip("Both real checkpoints and ML dependencies are installed; covered by dual-model readiness test.")

    analyzer.reset_model_cache()
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 503
    body = health.json()
    assert body["ai_ready"] is False
    models_status = body["models"]
    assert models_status["ready"] is False

    for missing_rel in _MISSING_WEIGHTS:
        assert missing_rel in models_status["missing_files"]

    if FRESHNESS_WEIGHTS.exists() and not _MISSING_FRESHNESS_DEPS:
        assert models_status["freshness_model_loaded"] is True
    if not DEFECT_WEIGHTS.exists():
        assert models_status["defect_model_loaded"] is False

    # Verify /api/analyze refuses inference cleanly rather than fabricating output when a checkpoint is missing.
    real_photo = _find_real_held_out_image(FRESHNESS_TEST_DIR, DEFECT_TEST_IMAGES_DIR, REAL_WORLD_TEST_DIR)
    if real_photo is not None:
        mime = "image/png" if real_photo.suffix.lower() == ".png" else "image/jpeg"
        resp = client.post(
            "/api/analyze",
            files={"image": (real_photo.name, real_photo.read_bytes(), mime)},
            data={"produce_type": "apple"},
        )
        assert resp.status_code == 503
        err_body = resp.json()
        detail = str(err_body.get("detail", ""))
        assert detail
        assert "quality_score" not in err_body
        assert "grade" not in err_body
        if _MISSING_WEIGHTS:
            assert any(missing_rel in detail for missing_rel in _MISSING_WEIGHTS)


# ---------------------------------------------------------------------------
# 3. Real freshness inference (actual held-out photograph only — never synthetic)
# ---------------------------------------------------------------------------


@requires_real_freshness_model
def test_real_freshness_inference_on_held_out_apple_photo() -> None:
    """Run unmocked EfficientNet-B0 inference on a genuine held-out apple photograph (never synthetic)."""
    sample_path = _find_real_held_out_image(FRESHNESS_TEST_DIR, REAL_WORLD_TEST_DIR)
    if sample_path is None:
        pytest.skip(
            f"No real held-out apple photograph found under {FRESHNESS_TEST_DIR} or {REAL_WORLD_TEST_DIR}; "
            "refusing to substitute a synthetic RGB image."
        )

    analyzer.reset_model_cache()
    status = analyzer.initialize_models()
    assert status["freshness_model_loaded"] is True

    with Image.open(sample_path) as opened:
        rgb_photo = opened.convert("RGB")

    pred_first = analyzer.classify_freshness(rgb_photo)
    pred_second = analyzer.classify_freshness(rgb_photo)

    assert pred_first["stage"] in VALID_FRESHNESS_STAGES
    assert math.isfinite(float(pred_first["confidence"]))
    assert 0.0 <= float(pred_first["confidence"]) <= 1.0
    assert pred_first == pred_second

    # Confirm the real FastAPI health surface reflects the loaded freshness checkpoint accurately.
    client = TestClient(app)
    health = client.get("/health")
    health_body = health.json()
    assert health_body["models"]["freshness_model_loaded"] is True
    if not DEFECT_WEIGHTS.exists() or _MISSING_DEFECT_DEPS:
        assert health.status_code == 503
        assert health_body["ai_ready"] is False


# ---------------------------------------------------------------------------
# 4. Real defect segmentation inference (actual held-out photograph only)
# ---------------------------------------------------------------------------


@requires_real_defect_model
def test_real_defect_segmentation_inference_on_held_out_apple_photo() -> None:
    """Run unmocked YOLO11-seg inference on a genuine held-out apple photograph and validate masks."""
    sample_path = _find_real_held_out_image(DEFECT_TEST_IMAGES_DIR, REAL_WORLD_TEST_DIR)
    if sample_path is None:
        pytest.skip(
            f"No real held-out defect apple photograph found under {DEFECT_TEST_IMAGES_DIR} or {REAL_WORLD_TEST_DIR}; "
            "refusing to substitute a synthetic RGB image."
        )

    analyzer.reset_model_cache()
    status = analyzer.initialize_models()
    assert status["defect_model_loaded"] is True

    with Image.open(sample_path) as opened:
        rgb_photo = opened.convert("RGB")

    defects, union_area_percent, apple_mask_polygon = analyzer._extract_defects_and_masks(rgb_photo)

    # Apple foreground mask must be a meaningful non-degenerate polygon (> 1% of 1000x1000 image area = 10,000)
    _assert_valid_mask_polygon(apple_mask_polygon, min_area_1000=1000.0)
    assert math.isfinite(float(union_area_percent))
    assert 0.0 <= float(union_area_percent) <= 100.0

    for defect in defects:
        assert defect["type"] in VALID_DEFECT_CLASSES
        assert defect["severity"] in {"low", "medium", "high"}
        assert 0.0 <= float(defect["confidence"]) <= 1.0
        assert 0.0 <= float(defect["affected_area_percent"]) <= 100.0
        if "mask_polygon" in defect:
            _assert_valid_mask_polygon(defect["mask_polygon"], min_area_1000=0.0)


# ---------------------------------------------------------------------------
# 5. Full dual-model FastAPI inference (actual held-out photograph only)
# ---------------------------------------------------------------------------


@requires_real_trained_models
def test_real_full_dual_model_fastapi_inference_on_held_out_apple_photo() -> None:
    """Verify full unmocked dual-model readiness and FastAPI /api/analyze response on a real held-out photo."""
    sample_path = _find_real_held_out_image(DEFECT_TEST_IMAGES_DIR, REAL_WORLD_TEST_DIR)
    if sample_path is None:
        pytest.skip(
            f"No real held-out apple photograph found under {DEFECT_TEST_IMAGES_DIR} or {REAL_WORLD_TEST_DIR}; "
            "refusing to substitute a synthetic RGB image."
        )

    analyzer.reset_model_cache()
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    health_body = health.json()
    assert health_body["ai_ready"] is True
    assert health_body["models"]["freshness_model_loaded"] is True
    assert health_body["models"]["defect_model_loaded"] is True
    assert health_body["models"]["errors"] == []

    mime = "image/png" if sample_path.suffix.lower() == ".png" else "image/jpeg"
    response = client.post(
        "/api/analyze",
        files={"image": (sample_path.name, sample_path.read_bytes(), mime)},
        data={"produce_type": "apple"},
    )
    assert response.status_code == 200
    result = response.json()
    assert result["success"] is True
    assert result["provider"] == "ml"
    assert result["produce"] == "apple"
    assert 0 <= result["quality_score"] <= 100
    assert result["grade"] in {"A", "B", "C", "D", "Reject"}
    assert result["ripeness"]["stage"] in VALID_FRESHNESS_STAGES
    assert 0.0 <= float(result["ripeness"]["confidence"]) <= 1.0
    assert 0.0 <= float(result["total_defect_area_percent"]) <= 100.0
    assert "apple_mask_polygon" in result
    _assert_valid_mask_polygon(result["apple_mask_polygon"], min_area_1000=1000.0)
    for defect in result.get("defects", []):
        assert defect["type"] in VALID_DEFECT_CLASSES
        if "mask_polygon" in defect:
            _assert_valid_mask_polygon(defect["mask_polygon"], min_area_1000=0.0)
