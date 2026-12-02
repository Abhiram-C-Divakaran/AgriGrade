from __future__ import annotations

import io
import logging
import os
from pathlib import Path
from typing import Any, Dict, List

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


DEVICE = (
    torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch is not None
    else None
)

freshness_model: Any = None
freshness_classes: List[str] = []
defect_model: Any = None
load_errors: List[str] = []

freshness_transform = (
    tv_transforms.Compose(
        [
            tv_transforms.Resize((224, 224)),
            tv_transforms.ToTensor(),
            tv_transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    if tv_transforms is not None
    else None
)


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


def _load_models() -> None:
    global freshness_model, freshness_classes, defect_model, load_errors

    load_errors = []

    if freshness_model is None and FRESHNESS_WEIGHTS.exists():
        if torch is None or tv_models is None or DEVICE is None:
            load_errors.append(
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

                model = tv_models.efficientnet_b0(weights=None)
                model.classifier[1] = torch.nn.Linear(
                    model.classifier[1].in_features,
                    len(classes),
                )
                model.load_state_dict(state_dict)
                model.to(DEVICE)
                model.eval()

                freshness_model = model
                freshness_classes = [str(c) for c in classes]
            except Exception as exc:
                logger.exception("Failed to load freshness model")
                load_errors.append(f"freshness: {exc}")

    if defect_model is None and DEFECT_WEIGHTS.exists():
        if YOLO is None:
            load_errors.append(
                "defects: ultralytics is required to load apple_defects_best.pt."
            )
        else:
            try:
                defect_model = YOLO(str(DEFECT_WEIGHTS))
            except Exception as exc:
                logger.exception("Failed to load defect segmentation model")
                load_errors.append(f"defects: {exc}")


def model_status() -> Dict[str, Any]:
    _load_models()
    missing_deps = _missing_dependencies()
    missing_files = _missing_weight_files()
    ready = freshness_model is not None and defect_model is not None
    return {
        "ready": ready,
        "freshness_model": freshness_model is not None,
        "defect_model": defect_model is not None,
        "freshness_weights_present": FRESHNESS_WEIGHTS.exists(),
        "defect_weights_present": DEFECT_WEIGHTS.exists(),
        "missing_files": missing_files,
        "missing_dependencies": missing_deps,
        "device": str(DEVICE) if DEVICE is not None else "unavailable",
        "errors": list(load_errors),
    }


def validate_image_bytes(image_bytes: bytes) -> Image.Image:
    if not image_bytes:
        raise InvalidImageError("Uploaded image file is empty.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as verified:
            verified.verify()

        with Image.open(io.BytesIO(image_bytes)) as opened:
            image = opened.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(
            "Invalid or corrupted image file. Please upload a valid JPG, PNG, or WEBP image."
        ) from exc

    width, height = image.size
    if width <= 0 or height <= 0:
        raise InvalidImageError("Uploaded image has invalid dimensions.")

    return image


def classify_freshness(image: Image.Image) -> Dict[str, Any]:
    if freshness_model is None or freshness_transform is None or torch is None or DEVICE is None:
        raise RuntimeError("Freshness model is not loaded.")

    x = freshness_transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = freshness_model(x)
        probabilities = torch.softmax(logits, dim=1)[0]
        index = int(torch.argmax(probabilities).item())

    return {
        "stage": freshness_classes[index],
        "confidence": round(float(probabilities[index].item()), 4),
    }


def _resize_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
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


def detect_defects(image: Image.Image) -> List[Dict[str, Any]]:
    if defect_model is None:
        raise RuntimeError("Defect segmentation model is not loaded.")

    image_array = np.array(image)
    height, width = image_array.shape[:2]

    predictions = defect_model.predict(
        source=image_array,
        conf=0.25,
        verbose=False,
    )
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
    if result.masks is not None:
        masks_data = result.masks.data.detach().cpu().numpy()

    if masks_data is None:
        raise RuntimeError("Segmentation model returned boxes without masks.")

    # The segmentation dataset includes an `apple` class. We use its largest mask
    # as the visible produce denominator so defect coverage is relative to the apple,
    # not the whole photograph.
    apple_masks: List[np.ndarray] = []
    for i, box in enumerate(result.boxes):
        class_id = int(box.cls.item())
        class_name = str(result.names[class_id]).strip().lower()
        if class_name == "apple" and i < len(masks_data):
            apple_masks.append(_resize_mask(masks_data[i], height, width) > 0.5)

    if not apple_masks:
        raise ProduceDetectionError(
            "Apple foreground was not detected. Capture one clearly visible apple and retry."
        )

    apple_mask = max(apple_masks, key=lambda mask: int(mask.sum()))
    apple_area = float(apple_mask.sum())
    if apple_area <= 0:
        raise ProduceDetectionError("Detected apple mask has zero area.")

    defects: List[Dict[str, Any]] = []

    for i, box in enumerate(result.boxes):
        class_id = int(box.cls.item())
        class_name = str(result.names[class_id]).strip().lower()
        if class_name == "apple":
            continue

        confidence = max(0.0, min(1.0, float(box.conf.item())))
        xyxy = box.xyxy[0].detach().cpu().tolist()

        affected = 0.0
        if i < len(masks_data):
            defect_mask = _resize_mask(masks_data[i], height, width) > 0.5
            defect_on_apple = np.logical_and(defect_mask, apple_mask)
            affected = 100.0 * float(defect_on_apple.sum()) / apple_area
            affected = max(0.0, min(100.0, affected))

        # Frontend expects bbox coordinates normalized to a 0..1000 space.
        x1, y1, x2, y2 = xyxy
        normalized_bbox = [
            round(max(0.0, min(1000.0, 1000.0 * x1 / width)), 1),
            round(max(0.0, min(1000.0, 1000.0 * y1 / height)), 1),
            round(max(0.0, min(1000.0, 1000.0 * x2 / width)), 1),
            round(max(0.0, min(1000.0, 1000.0 * y2 / height)), 1),
        ]

        defects.append(
            {
                "type": class_name,
                "confidence": round(confidence, 4),
                "severity": severity_from_area(affected),
                "affected_area_percent": round(affected, 2),
                "bbox": normalized_bbox,
            }
        )

    return defects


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
        f"The score is driven mainly by {main['type']} affecting approximately "
        f"{main['affected_area_percent']:.1f}% of the visible apple surface. "
        f"Freshness was classified as {freshness['stage']}. Final score: {score}/100."
    )


def _unavailable_message(status: Dict[str, Any]) -> str:
    missing_files = status.get("missing_files") or []
    missing_deps = status.get("missing_dependencies") or []
    errors = status.get("errors") or []

    if missing_files:
        files_text = ", ".join(missing_files)
        return (
            f"Apple ML model weights are missing ({files_text}). "
            "Train and place the model files in models/ before running ML grading."
        )

    if missing_deps:
        deps_text = ", ".join(missing_deps)
        return (
            f"Required Python ML packages are not installed ({deps_text}). "
            "Install ml_backend/requirements.txt and restart the Python ML service."
        )

    if errors:
        return "Apple ML models failed to load. Check the Python ML service logs for details."

    return "Apple ML models are not ready."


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

    if normalized_produce != "apple":
        return {
            "success": False,
            "error": "UNSUPPORTED_PRODUCE",
            "message": "The trained ML pipeline currently supports Apple only.",
        }

    status = model_status()
    if not status["ready"]:
        return {
            "success": False,
            "error": "MODEL_NOT_AVAILABLE",
            "message": _unavailable_message(status),
            "model_status": status,
        }

    freshness = classify_freshness(image)
    defects = detect_defects(image)

    score = calculate_quality_score(defects, freshness.get("stage"))
    grade = grade_from_score(score)
    total_defect_area = min(
        100.0,
        round(sum(float(d["affected_area_percent"]) for d in defects), 2),
    )

    confidences = [freshness["confidence"]] + [d["confidence"] for d in defects]
    model_confidence = round(float(sum(confidences) / len(confidences)), 4)

    return {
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
