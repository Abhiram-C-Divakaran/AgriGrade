from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "apple_freshness" / "test"
MANIFEST = ROOT / "data" / "processed" / "apple_freshness_manifest.csv"
PROVENANCE = ROOT / "data" / "processed" / "apple_freshness_provenance.json"
WEIGHTS = ROOT / "models" / "apple_freshness_best.pt"
REPORT_OUTPUT = ROOT / "runs" / "apple_freshness_eval.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_INPUT_SIZE = (224, 224)
DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_provenance() -> Dict[str, Any]:
    if PROVENANCE.is_file():
        try:
            return json.loads(PROVENANCE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "manifest_present": MANIFEST.is_file(),
        "manifest_path": str(MANIFEST) if MANIFEST.is_file() else None,
        "manifest_sha256": _file_sha256(MANIFEST) if MANIFEST.is_file() else None,
    }


def main() -> None:
    if not DATA.exists():
        raise FileNotFoundError(
            f"Held-out test data is missing at {DATA}. Run training/prepare_classifier_dataset.py first."
        )
    if not WEIGHTS.exists():
        raise FileNotFoundError(
            f"Freshness model weights are missing at {WEIGHTS}. Run training/train_freshness.py first."
        )

    try:
        checkpoint = torch.load(WEIGHTS, map_location=DEVICE, weights_only=False)
    except TypeError:
        checkpoint = torch.load(WEIGHTS, map_location=DEVICE)

    if not isinstance(checkpoint, dict) or "classes" not in checkpoint or "state_dict" not in checkpoint:
        raise RuntimeError("Checkpoint is missing required 'classes' or 'state_dict' keys.")

    classes = [str(c) for c in checkpoint["classes"]]

    ckpt_size = checkpoint.get("input_size")
    input_size = (
        (int(ckpt_size[0]), int(ckpt_size[1]))
        if isinstance(ckpt_size, (list, tuple)) and len(ckpt_size) == 2
        else DEFAULT_INPUT_SIZE
    )
    ckpt_norm = checkpoint.get("normalization")
    norm_mean = (
        [float(v) for v in ckpt_norm["mean"]]
        if isinstance(ckpt_norm, dict)
        and isinstance(ckpt_norm.get("mean"), (list, tuple))
        and len(ckpt_norm["mean"]) == 3
        else DEFAULT_MEAN
    )
    norm_std = (
        [float(v) for v in ckpt_norm["std"]]
        if isinstance(ckpt_norm, dict)
        and isinstance(ckpt_norm.get("std"), (list, tuple))
        and len(ckpt_norm["std"]) == 3
        else DEFAULT_STD
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm_mean, std=norm_std),
        ]
    )

    dataset = datasets.ImageFolder(DATA, transform=eval_transform)
    if len(dataset) == 0:
        raise ValueError(f"Held-out test dataset at {DATA} contains zero images.")
    if dataset.classes != classes:
        raise RuntimeError(
            f"Class-order mismatch. Dataset={dataset.classes}, checkpoint={classes}"
        )

    batch_size = 32
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(DEVICE)
    model.eval()

    truth: list[int] = []
    predictions: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(DEVICE))
            predicted = logits.argmax(dim=1).cpu()
            truth.extend(labels.tolist())
            predictions.extend(predicted.tolist())

    sample_count = len(truth)
    accuracy = float(accuracy_score(truth, predictions))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        truth, predictions, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        truth, predictions, average="weighted", zero_division=0
    )
    per_class_dict = classification_report(
        truth,
        predictions,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(truth, predictions, labels=list(range(len(classes))))

    print(f"Model: {WEIGHTS}")
    print(f"Architecture: {checkpoint.get('architecture', 'efficientnet_b0')}")
    print(f"Device: {DEVICE}")
    print(f"Samples evaluated: {sample_count}")
    print(f"Accuracy: {accuracy:.4f}")
    print(
        f"Macro    — Precision: {macro_p:.4f} | Recall: {macro_r:.4f} | F1: {macro_f1:.4f}"
    )
    print(
        f"Weighted — Precision: {weighted_p:.4f} | Recall: {weighted_r:.4f} | F1: {weighted_f1:.4f}"
    )
    print("\nPer-class classification report:")
    print(
        classification_report(
            truth,
            predictions,
            target_names=classes,
            digits=4,
            zero_division=0,
        )
    )
    print("Confusion matrix (rows=true, cols=predicted):")
    header = " " * 12 + " ".join(f"{name:>10}" for name in classes)
    print(header)
    for row_label, row in zip(classes, cm):
        print(f"{row_label:>10}: " + " ".join(f"{int(val):>10d}" for val in row))

    REPORT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model": {
            "weights_path": str(WEIGHTS),
            "weights_sha256": _file_sha256(WEIGHTS),
            "weights_size_bytes": WEIGHTS.stat().st_size,
            "architecture": checkpoint.get("architecture", "efficientnet_b0"),
            "best_epoch": checkpoint.get("best_epoch"),
            "seed": checkpoint.get("seed"),
            "classes": classes,
        },
        "dataset_provenance": _load_provenance(),
        "evaluation_configuration": {
            "split": "test",
            "test_dir": str(DATA),
            "device": str(DEVICE),
            "batch_size": batch_size,
            "input_size": list(input_size),
            "normalization": {"mean": norm_mean, "std": norm_std},
        },
        "samples_evaluated": sample_count,
        "split_counts_from_checkpoint": checkpoint.get("split_counts"),
        "overall_metrics": {
            "accuracy": round(accuracy, 4),
            "macro_precision": round(float(macro_p), 4),
            "macro_recall": round(float(macro_r), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_precision": round(float(weighted_p), 4),
            "weighted_recall": round(float(weighted_r), 4),
            "weighted_f1": round(float(weighted_f1), 4),
        },
        "per_class": per_class_dict,
        "confusion_matrix": cm.tolist(),
        "known_limitations": [
            "Evaluates held-out apple freshness split only; generalize with independent phone-photo validation.",
            "Apple-only classifier; does not cover other produce types.",
        ],
    }
    REPORT_OUTPUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation report to: {REPORT_OUTPUT}")


if __name__ == "__main__":
    main()
