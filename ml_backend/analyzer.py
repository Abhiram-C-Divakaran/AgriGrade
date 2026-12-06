from __future__ import annotations

import io
import logging
import math
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

from .scoring import (
    calculate_quality_score,
    grade_from_score,
    recommendation_from_grade,
    severity_from_area,
)

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
FRESHNESS_WEIGHTS = Path(
    os.environ.get("FRESHNESS_WEIGHTS_PATH", str(MODELS_DIR / "apple_freshness_best.pt"))
)
DEFECT_WEIGHTS = Path(
    os.environ.get("DEFECT_WEIGHTS_PATH", str(MODELS_DIR / "apple_defects_best.pt"))
)

SUPPORTED_PRODUCE = ("apple",)
FRESHNESS_IMAGE_SIZE = (224, 224)
DEFECT_IMAGE_SIZE = 640
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
VALID_FRESHNESS_STAGES = {"fresh", "unripe", "nearly ripe", "nearly_ripe", "ripe", "overripe", "decayed"}

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

try:
    from torchvision import models as tv_models
    from torchvision import transforms as tv_transforms
except ImportError:
    tv_models = None  # type: ignore[assignment]
    tv_transforms = None  # type: ignore[assignment]

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore[assignment]


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be decoded as a valid image."""


class ProduceDetectionError(ValueError):
    """Raised when the target produce cannot be reliably detected in the image."""


class InvalidInferenceOutputError(RuntimeError):
    """Raised when a loaded ML model returns NaN, malformed, or out-of-contract output."""


DEVICE = (
    torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch is not None
    else None
)

_load_lock = threading.Lock()
freshness_model: Any = None
freshness_classes: List[str] = []
defect_model: Any = None
_freshness_attempt_sig: Tuple[str, int, int] | None = None
_defect_attempt_sig: Tuple[str, int, int] | None = None
_freshness_load_error: str | None = None
_defect_load_error: str | None = None

def _build_freshness_transform(
    input_size: Tuple[int, int] = FRESHNESS_IMAGE_SIZE,
    mean: List[float] = IMAGENET_MEAN,
    std: List[float] = IMAGENET_STD,
) -> Any:
    if tv_transforms is None:
        return None
    return tv_transforms.Compose(
        [
            tv_transforms.Resize(input_size),
            tv_transforms.ToTensor(),
            tv_transforms.Normalize(mean=mean, std=std),
        ]
    )


freshness_transform = _build_freshness_transform()


def _file_signature(path: Path) -> Tuple[str, int, int] | None:
    try:
        stat = path.stat()
        return (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return None


def _missing_dependencies() -> List[str]:
    missing: List[str] = []
    if torch is None:
        missing.append("torch")
    if tv_models is None or tv_transforms is None:
        missing.append("torchvision")
    if YOLO is None:
        missing.append("ultralytics")
    return missing


def _missing_weight_files() -> List[str]:
    missing: List[str] = []
    if not FRESHNESS_WEIGHTS.exists():
        missing.append("models/apple_freshness_best.pt")
    if not DEFECT_WEIGHTS.exists():
        missing.append("models/apple_defects_best.pt")
    return missing


def reset_model_cache() -> None:
    """Reset cached models and load-attempt signatures (useful for tests or manual reloads)."""
    global freshness_model, freshness_classes, defect_model
    global _freshness_attempt_sig, _defect_attempt_sig
    global _freshness_load_error, _defect_load_error

    with _load_lock:
        freshness_model = None
        freshness_classes = []
        defect_model = None
        _freshness_attempt_sig = None
        _defect_attempt_sig = None
        _freshness_load_error = None
        _defect_load_error = None


def _load_models(force: bool = False) -> None:
    global freshness_model, freshness_classes, freshness_transform, defect_model
    global _freshness_attempt_sig, _defect_attempt_sig
    global _freshness_load_error, _defect_load_error

    # Fast path: both models already resident in memory and no reload requested.
    if not force and freshness_model is not None and defect_model is not None:
        return

    with _load_lock:
        # Re-check inside lock.
        if not force and freshness_model is not None and defect_model is not None:
            return

        # Freshness model loading (only when missing and weights file is new/changed or forced).
        if force or freshness_model is None:
            sig = _file_signature(FRESHNESS_WEIGHTS)
            if sig is None:
                _freshness_attempt_sig = None
                _freshness_load_error = None
            elif force or sig != _freshness_attempt_sig:
                _freshness_attempt_sig = sig
                _freshness_load_error = None
                if torch is None or tv_models is None or DEVICE is None:
                    _freshness_load_error = (
                        "freshness: PyTorch and torchvision are required to load apple_freshness_best.pt."
                    )
                else:
                    try:
                        try:
                            checkpoint = torch.load(
                                FRESHNESS_WEIGHTS, map_location=DEVICE, weights_only=False
                            )
                        except TypeError:
                            checkpoint = torch.load(FRESHNESS_WEIGHTS, map_location=DEVICE)

                        classes = (
                            checkpoint.get("classes") if isinstance(checkpoint, dict) else None
                        )
                        state_dict = (
                            checkpoint.get("state_dict")
                            if isinstance(checkpoint, dict)
                            else checkpoint
                        )

                        if not classes or not isinstance(classes, list):
                            raise ValueError("Freshness checkpoint is missing its classes list.")
                        if not isinstance(state_dict, dict):
                            raise ValueError("Freshness checkpoint is missing a valid state_dict.")

                        model = tv_models.efficientnet_b0(weights=None)
                        model.classifier[1] = torch.nn.Linear(
                            model.classifier[1].in_features,
                            len(classes),
                        )
                        model.load_state_dict(state_dict)
                        model.to(DEVICE)
                        model.eval()

                        freshness_model = model
                        freshness_classes = [str(c).strip() for c in classes]

                        # Sync inference preprocessing with metadata stored inside the checkpoint.
                        ckpt_size = checkpoint.get("input_size") if isinstance(checkpoint, dict) else None
                        ckpt_norm = checkpoint.get("normalization") if isinstance(checkpoint, dict) else None
                        size_tuple = (
                            (int(ckpt_size[0]), int(ckpt_size[1]))
                            if isinstance(ckpt_size, (list, tuple)) and len(ckpt_size) == 2
                            else FRESHNESS_IMAGE_SIZE
                        )
                        norm_mean = (
                            [float(v) for v in ckpt_norm["mean"]]
                            if isinstance(ckpt_norm, dict)
                            and isinstance(ckpt_norm.get("mean"), (list, tuple))
                            and len(ckpt_norm["mean"]) == 3
                            else IMAGENET_MEAN
                        )
                        norm_std = (
                            [float(v) for v in ckpt_norm["std"]]
                            if isinstance(ckpt_norm, dict)
                            and isinstance(ckpt_norm.get("std"), (list, tuple))
                            and len(ckpt_norm["std"]) == 3
                            else IMAGENET_STD
                        )
                        freshness_transform = _build_freshness_transform(
                            input_size=size_tuple,
                            mean=norm_mean,
                            std=norm_std,
                        )
                        logger.info(
                            "Loaded apple freshness classifier (%d classes, input=%s) on %s",
                            len(freshness_classes),
                            size_tuple,
                            DEVICE,
                        )
                    except Exception as exc:
                        logger.exception("Failed to load freshness model")
                        freshness_model = None
                        freshness_classes = []
                        _freshness_load_error = f"freshness: {type(exc).__name__}: {exc}"

        # Defect segmentation model loading.
        if force or defect_model is None:
            sig = _file_signature(DEFECT_WEIGHTS)
            if sig is None:
                _defect_attempt_sig = None
                _defect_load_error = None
            elif force or sig != _defect_attempt_sig:
                _defect_attempt_sig = sig
                _defect_load_error = None
                if YOLO is None:
                    _defect_load_error = (
                        "defects: ultralytics is required to load apple_defects_best.pt."
                    )
                else:
                    try:
                        defect_model = YOLO(str(DEFECT_WEIGHTS))
                        logger.info("Loaded apple defect segmentation model from %s", DEFECT_WEIGHTS)
                    except Exception as exc:
                        logger.exception("Failed to load defect segmentation model")
                        defect_model = None
                        _defect_load_error = f"defects: {type(exc).__name__}: {exc}"


def initialize_models() -> Dict[str, Any]:
    """Load available models once at service startup and return readiness status."""
    _load_models(force=False)
    return model_status()


def model_status() -> Dict[str, Any]:
    _load_models(force=False)
    missing_deps = _missing_dependencies()
    missing_files = _missing_weight_files()
    freshness_loaded = freshness_model is not None
    defect_loaded = defect_model is not None
    ready = freshness_loaded and defect_loaded
    errors = [err for err in (_freshness_load_error, _defect_load_error) if err]

    return {
        "ready": ready,
        "freshness_model": freshness_loaded,
        "defect_model": defect_loaded,
        "freshness_model_loaded": freshness_loaded,
        "defect_model_loaded": defect_loaded,
        "freshness_weights_present": FRESHNESS_WEIGHTS.exists(),
        "defect_weights_present": DEFECT_WEIGHTS.exists(),
        "missing_files": missing_files,
        "missing_dependencies": missing_deps,
        "device": str(DEVICE) if DEVICE is not None else "unavailable",
        "supported_produce": list(SUPPORTED_PRODUCE),
        "errors": errors,
    }


def validate_image_bytes(image_bytes: bytes) -> Image.Image:
    if not image_bytes:
        raise InvalidImageError("Uploaded image file is empty.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as verified:
            verified.verify()

        with Image.open(io.BytesIO(image_bytes)) as opened:
            image = opened.convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise InvalidImageError(
            "Invalid or corrupted image file. Please upload a valid JPG, PNG, or WEBP image."
        ) from exc

    width, height = image.size
    if width <= 0 or height <= 0:
        raise InvalidImageError("Uploaded image has invalid dimensions.")

    return image


def _validate_freshness_output(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise InvalidInferenceOutputError("Freshness output must be a dictionary.")

    stage = raw.get("stage")
    if not isinstance(stage, str) or not stage.strip():
        raise InvalidInferenceOutputError("Freshness model returned an empty stage.")
    cleaned_stage = stage.strip()
    if cleaned_stage.lower() not in VALID_FRESHNESS_STAGES:
        raise InvalidInferenceOutputError(f"Unrecognized freshness stage: {cleaned_stage!r}.")

    try:
        confidence = float(raw.get("confidence"))
    except (TypeError, ValueError) as exc:
        raise InvalidInferenceOutputError("Freshness confidence is not numeric.") from exc

    if not math.isfinite(confidence) or confidence < 0.0 or confidence > 1.0:
        raise InvalidInferenceOutputError("Freshness confidence is out of [0, 1] bounds.")

    return {
        "stage": cleaned_stage,
        "confidence": round(confidence, 4),
    }


def _validate_defect_item(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise InvalidInferenceOutputError("Defect entry must be a dictionary.")

    defect_type = raw.get("type")
    if not isinstance(defect_type, str) or not defect_type.strip():
        raise InvalidInferenceOutputError("Defect entry is missing a valid type.")

    try:
        confidence = float(raw.get("confidence"))
        affected_area = float(raw.get("affected_area_percent"))
    except (TypeError, ValueError) as exc:
        raise InvalidInferenceOutputError("Defect metrics must be numeric.") from exc

    if not math.isfinite(confidence) or confidence < 0.0 or confidence > 1.0:
        raise InvalidInferenceOutputError("Defect confidence is out of [0, 1] bounds.")
    if not math.isfinite(affected_area) or affected_area < 0.0 or affected_area > 100.0:
        raise InvalidInferenceOutputError("Defect affected_area_percent is out of [0, 100] bounds.")

    severity = raw.get("severity")
    if not isinstance(severity, str) or severity.strip().lower() not in {"low", "medium", "high"}:
        severity = severity_from_area(affected_area)
    else:
        severity = severity.strip().lower()

    validated: Dict[str, Any] = {
        "type": defect_type.strip().lower(),
        "confidence": round(confidence, 4),
        "severity": severity,
        "affected_area_percent": round(affected_area, 2),
    }

    bbox = raw.get("bbox")
    if bbox is not None:
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise InvalidInferenceOutputError("Defect bbox must contain 4 coordinates.")
        coords: List[float] = []
        for coord in bbox:
            try:
                val = float(coord)
            except (TypeError, ValueError) as exc:
                raise InvalidInferenceOutputError("Defect bbox contains non-numeric values.") from exc
            if not math.isfinite(val):
                raise InvalidInferenceOutputError("Defect bbox contains non-finite values.")
            coords.append(round(max(0.0, min(1000.0, val)), 1))
        if coords[2] <= coords[0] or coords[3] <= coords[1]:
            raise InvalidInferenceOutputError("Defect bbox has non-positive width or height.")
        validated["bbox"] = coords

    mask_polygon = raw.get("mask_polygon")
    if mask_polygon is not None:
        if not isinstance(mask_polygon, (list, tuple)) or len(mask_polygon) < 3:
            raise InvalidInferenceOutputError("Defect mask_polygon must contain at least 3 [x, y] vertices.")
        cleaned_poly: List[List[float]] = []
        for pt in mask_polygon:
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise InvalidInferenceOutputError("Defect mask_polygon vertex must be an [x, y] pair.")
            try:
                px, py = float(pt[0]), float(pt[1])
            except (TypeError, ValueError) as exc:
                raise InvalidInferenceOutputError("Defect mask_polygon contains non-numeric coordinates.") from exc
            if not (math.isfinite(px) and math.isfinite(py)):
                raise InvalidInferenceOutputError("Defect mask_polygon contains non-finite coordinates.")
            cleaned_poly.append([round(max(0.0, min(1000.0, px)), 1), round(max(0.0, min(1000.0, py)), 1)])
        validated["mask_polygon"] = cleaned_poly

    return validated


def _convex_hull_points(points: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Compute 2D convex hull via Andrew's monotone chain (pure Python, deterministic)."""
    unique = sorted(set(points))
    if len(unique) <= 2:
        return unique

    def cross(o: Tuple[int, int], a: Tuple[int, int], b: Tuple[int, int]) -> int:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[Tuple[int, int]] = []
    for p in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper: List[Tuple[int, int]] = []
    for p in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    return lower[:-1] + upper[:-1]


def _extract_mask_polygon(
    mask_bool: np.ndarray,
    width: int,
    height: int,
    xyn_points: Any = None,
    max_points: int = 32,
) -> List[List[float]]:
    """Extract normalized 0..1000 [x, y] polygon vertices from YOLO masks.xyn or a binary mask."""
    if xyn_points is not None:
        try:
            arr = np.asarray(xyn_points, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] >= 3 and arr.shape[1] == 2 and np.isfinite(arr).all():
                if arr.shape[0] > max_points:
                    indices = np.linspace(0, arr.shape[0] - 1, max_points, dtype=int)
                    arr = arr[indices]
                return [
                    [
                        round(max(0.0, min(1000.0, float(pt[0]) * 1000.0)), 1),
                        round(max(0.0, min(1000.0, float(pt[1]) * 1000.0)), 1),
                    ]
                    for pt in arr
                ]
        except Exception:
            pass

    if mask_bool is None or not np.any(mask_bool) or width <= 0 or height <= 0:
        return []

    ys, xs = np.nonzero(mask_bool)
    if len(xs) < 3:
        return []

    # Sample per-row leftmost & rightmost foreground pixels before hull extraction for O(H) speed
    unique_ys = np.unique(ys)
    boundary_pts: List[Tuple[int, int]] = []
    for row_y in unique_ys:
        row_xs = xs[ys == row_y]
        boundary_pts.append((int(row_xs.min()), int(row_y)))
        if row_xs.max() != row_xs.min():
            boundary_pts.append((int(row_xs.max()), int(row_y)))

    hull = _convex_hull_points(boundary_pts)
    if len(hull) < 3:
        return []
    if len(hull) > max_points:
        indices = np.linspace(0, len(hull) - 1, max_points, dtype=int)
        hull = [hull[int(idx)] for idx in indices]

    return [
        [
            round(max(0.0, min(1000.0, 1000.0 * float(x) / float(width))), 1),
            round(max(0.0, min(1000.0, 1000.0 * float(y) / float(height))), 1),
        ]
        for x, y in hull
    ]


def classify_freshness(image: Image.Image) -> Dict[str, Any]:
    if freshness_model is None or freshness_transform is None or torch is None or DEVICE is None:
        raise RuntimeError("Freshness model is not loaded.")
    if not freshness_classes:
        raise InvalidInferenceOutputError("Freshness model has no configured class labels.")

    rgb_image = image.convert("RGB") if image.mode != "RGB" else image
    x = freshness_transform(rgb_image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = freshness_model(x)
        if not torch.isfinite(logits).all():
            raise InvalidInferenceOutputError("Freshness model produced non-finite logits.")
        probabilities = torch.softmax(logits, dim=1)[0]
        if not torch.isfinite(probabilities).all():
            raise InvalidInferenceOutputError("Freshness model produced non-finite probabilities.")
        index = int(torch.argmax(probabilities).item())
        if index < 0 or index >= len(freshness_classes):
            raise InvalidInferenceOutputError("Freshness model predicted an out-of-range class index.")
        confidence = float(probabilities[index].item())

    return _validate_freshness_output(
        {
            "stage": freshness_classes[index],
            "confidence": max(0.0, min(1.0, confidence)),
        }
    )


def _resize_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    if mask.ndim != 2:
        raise InvalidInferenceOutputError("Segmentation mask must be a 2D array.")
    if not np.isfinite(mask).all():
        raise InvalidInferenceOutputError("Segmentation mask contains non-finite values.")
    if mask.shape == (height, width):
        return mask

    try:
        import cv2

        return cv2.resize(
            mask.astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )
    except ImportError:
        resized = Image.fromarray(mask.astype(np.float32)).resize(
            (width, height),
            resample=Image.Resampling.NEAREST,
        )
        return np.array(resized, dtype=np.float32)


def _extract_defects_and_masks(
    image: Image.Image,
) -> Tuple[List[Dict[str, Any]], float, List[List[float]]]:
    if defect_model is None:
        raise RuntimeError("Defect segmentation model is not loaded.")

    rgb_image = image.convert("RGB") if image.mode != "RGB" else image
    width, height = rgb_image.size
    if height <= 0 or width <= 0:
        raise InvalidImageError("Uploaded image has invalid dimensions.")

    predict_kwargs: Dict[str, Any] = {
        "source": rgb_image,
        "imgsz": DEFECT_IMAGE_SIZE,
        "conf": 0.25,
        "verbose": False,
    }
    if DEVICE is not None:
        predict_kwargs["device"] = str(DEVICE)

    try:
        predictions = defect_model.predict(**predict_kwargs)
    except TypeError:
        predict_kwargs.pop("device", None)
        predict_kwargs.pop("imgsz", None)
        predictions = defect_model.predict(**predict_kwargs)

    if not predictions:
        raise ProduceDetectionError(
            "Apple foreground was not detected. Capture one clearly visible apple and retry."
        )

    result = predictions[0]

    if result.boxes is None or len(result.boxes) == 0:
        raise ProduceDetectionError(
            "Apple foreground was not detected. Capture one clearly visible apple and retry."
        )

    masks_data = None
    masks_xyn = None
    if result.masks is not None:
        masks_data = result.masks.data.detach().cpu().numpy()
        masks_xyn = getattr(result.masks, "xyn", None)

    if masks_data is None:
        raise InvalidInferenceOutputError("Segmentation model returned boxes without masks.")

    names_map = getattr(result, "names", None)
    if not isinstance(names_map, dict) or not names_map:
        raise InvalidInferenceOutputError("Segmentation model output is missing class names.")

    # Use the largest detected `apple` mask as the visible produce denominator so defect
    # coverage is relative to the apple surface rather than the full image frame.
    apple_candidates: List[Tuple[int, np.ndarray]] = []
    for i, box in enumerate(result.boxes):
        class_id = int(box.cls.item())
        if class_id not in names_map:
            raise InvalidInferenceOutputError(f"Unknown class ID in segmentation output: {class_id}")
        class_name = str(names_map[class_id]).strip().lower()
        if class_name == "apple" and i < len(masks_data):
            apple_candidates.append((i, _resize_mask(masks_data[i], height, width) > 0.5))

    if not apple_candidates:
        raise ProduceDetectionError(
            "Apple foreground was not detected. Capture one clearly visible apple and retry."
        )

    apple_idx, apple_mask = max(apple_candidates, key=lambda pair: int(pair[1].sum()))
    apple_area = float(apple_mask.sum())
    if apple_area <= 0:
        raise ProduceDetectionError("Detected apple mask has zero area.")

    apple_xyn = masks_xyn[apple_idx] if masks_xyn is not None and apple_idx < len(masks_xyn) else None
    apple_mask_polygon = _extract_mask_polygon(apple_mask, width, height, xyn_points=apple_xyn)

    defects: List[Dict[str, Any]] = []
    union_defect_mask = np.zeros((height, width), dtype=bool)

    for i, box in enumerate(result.boxes):
        class_id = int(box.cls.item())
        if class_id not in names_map:
            raise InvalidInferenceOutputError(f"Unknown class ID in segmentation output: {class_id}")
        class_name = str(names_map[class_id]).strip().lower()
        if class_name == "apple":
            continue

        confidence = float(box.conf.item())
        if not math.isfinite(confidence):
            raise InvalidInferenceOutputError("Defect detection produced a non-finite confidence.")
        confidence = max(0.0, min(1.0, confidence))

        xyxy = box.xyxy[0].detach().cpu().tolist()
        if len(xyxy) != 4 or not all(math.isfinite(float(v)) for v in xyxy):
            raise InvalidInferenceOutputError("Defect detection produced an invalid bounding box.")

        affected = 0.0
        defect_polygon: List[List[float]] = []
        if i < len(masks_data):
            defect_mask = _resize_mask(masks_data[i], height, width) > 0.5
            defect_on_apple = np.logical_and(defect_mask, apple_mask)
            union_defect_mask = np.logical_or(union_defect_mask, defect_on_apple)
            affected = 100.0 * float(defect_on_apple.sum()) / apple_area
            affected = max(0.0, min(100.0, affected))
            defect_xyn = masks_xyn[i] if masks_xyn is not None and i < len(masks_xyn) else None
            defect_polygon = _extract_mask_polygon(defect_on_apple, width, height, xyn_points=defect_xyn)

        x1, y1, x2, y2 = [float(v) for v in xyxy]
        normalized_bbox = [
            round(max(0.0, min(1000.0, 1000.0 * x1 / width)), 1),
            round(max(0.0, min(1000.0, 1000.0 * y1 / height)), 1),
            round(max(0.0, min(1000.0, 1000.0 * x2 / width)), 1),
            round(max(0.0, min(1000.0, 1000.0 * y2 / height)), 1),
        ]

        defect_payload: Dict[str, Any] = {
            "type": class_name,
            "confidence": round(confidence, 4),
            "severity": severity_from_area(affected),
            "affected_area_percent": round(affected, 2),
            "bbox": normalized_bbox,
        }
        if len(defect_polygon) >= 3:
            defect_payload["mask_polygon"] = defect_polygon

        defects.append(_validate_defect_item(defect_payload))

    union_area_percent = round(
        max(0.0, min(100.0, 100.0 * float(union_defect_mask.sum()) / apple_area)),
        2,
    )
    return defects, union_area_percent, apple_mask_polygon


def _extract_defects_and_union_area(image: Image.Image) -> Tuple[List[Dict[str, Any]], float]:
    defects, union_area, _ = _extract_defects_and_masks(image)
    return defects, union_area


def detect_defects(image: Image.Image) -> List[Dict[str, Any]]:
    defects, _, _ = _extract_defects_and_masks(image)
    return defects


_DEFAULT_DETECT_DEFECTS = detect_defects


def _build_explanation(defects: List[Dict[str, Any]], freshness: Dict[str, Any], score: int) -> str:
    if not defects:
        return (
            f"No trained defect class was detected on the visible apple surface. "
            f"Freshness model classified it as {freshness['stage']} with "
            f"{freshness['confidence'] * 100:.0f}% confidence."
        )

    ranked = sorted(defects, key=lambda item: item["affected_area_percent"], reverse=True)
    main = ranked[0]
    return (
        f"The score is driven mainly by {main['type'].replace('_', ' ')} affecting approximately "
        f"{main['affected_area_percent']:.1f}% of the visible apple surface. "
        f"Freshness was classified as {freshness['stage']}. Final score: {score}/100."
    )


def _unavailable_message(status: Dict[str, Any]) -> str:
    missing_files = status.get("missing_files") or []
    missing_deps = status.get("missing_dependencies") or []
    errors = status.get("errors") or []
    freshness_ok = bool(status.get("freshness_model_loaded"))
    defect_ok = bool(status.get("defect_model_loaded"))

    partial_prefix = ""
    if freshness_ok != defect_ok:
        loaded_name = "freshness" if freshness_ok else "defect segmentation"
        missing_name = "defect segmentation" if freshness_ok else "freshness"
        partial_prefix = (
            f"Pipeline is only partially loaded ({loaded_name} loaded, {missing_name} unavailable). "
        )

    if missing_files:
        files_text = ", ".join(missing_files)
        return (
            f"{partial_prefix}Apple ML model weights are missing ({files_text}). "
            "Train and place the model files in models/ before running ML grading."
        )

    if missing_deps:
        deps_text = ", ".join(missing_deps)
        return (
            f"{partial_prefix}Required Python ML packages are not installed ({deps_text}). "
            "Install ml_backend/requirements.txt and restart the Python ML service."
        )

    if errors:
        return (
            f"{partial_prefix}Apple ML models failed to load. "
            "Check the Python ML service logs for details."
        )

    return f"{partial_prefix}Apple ML models are not ready."


def analyze_image(image_bytes: bytes, produce_type: str) -> Dict[str, Any]:
    normalized_produce = produce_type.strip().lower()
    if not normalized_produce:
        return {
            "success": False,
            "error": "INVALID_PRODUCE",
            "message": "Produce type is required.",
        }

    # Always validate image integrity before reporting downstream availability errors.
    image = validate_image_bytes(image_bytes)

    if normalized_produce not in SUPPORTED_PRODUCE:
        return {
            "success": False,
            "error": "UNSUPPORTED_PRODUCE",
            "message": (
                f"The trained ML pipeline currently supports Apple only "
                f"(received '{normalized_produce}')."
            ),
        }

    status = model_status()
    if not status["ready"]:
        return {
            "success": False,
            "error": "MODEL_NOT_AVAILABLE",
            "message": _unavailable_message(status),
            "model_status": status,
        }

    freshness = _validate_freshness_output(classify_freshness(image))
    apple_mask_polygon: List[List[float]] = []
    if detect_defects is _DEFAULT_DETECT_DEFECTS:
        raw_defects, union_area, apple_mask_polygon = _extract_defects_and_masks(image)
        defects = [_validate_defect_item(item) for item in raw_defects]
        total_defect_area = round(max(0.0, min(100.0, float(union_area))), 2)
    else:
        raw_defects = detect_defects(image)
        if not isinstance(raw_defects, list):
            raise InvalidInferenceOutputError("Defect detector must return a list of defects.")
        defects = [_validate_defect_item(item) for item in raw_defects]
        total_defect_area = min(
            100.0,
            round(sum(float(d["affected_area_percent"]) for d in defects), 2),
        )

    score = calculate_quality_score(defects, freshness.get("stage"))
    grade = grade_from_score(score)

    confidences = [freshness["confidence"]] + [d["confidence"] for d in defects]
    model_confidence = round(
        max(0.0, min(1.0, float(sum(confidences) / len(confidences)))),
        4,
    )

    response_payload: Dict[str, Any] = {
        "success": True,
        "ai_available": True,
        "provider": "ml",
        "produce": "apple",
        "quality_score": score,
        "grade": grade,
        "ripeness": freshness,
        "defects": defects,
        "total_defect_area_percent": total_defect_area,
        "recommendation": recommendation_from_grade(grade),
        "model_confidence": model_confidence,
        "explanation": _build_explanation(defects, freshness, score),
        "model_version": {
            "freshness": "apple-freshness-v1",
            "defects": "apple-defects-v1",
        },
    }
    if len(apple_mask_polygon) >= 3:
        response_payload["apple_mask_polygon"] = apple_mask_polygon
    return response_payload
