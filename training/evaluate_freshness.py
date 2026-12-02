from __future__ import annotations

import json
from pathlib import Path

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
WEIGHTS = ROOT / "models" / "apple_freshness_best.pt"
REPORT_OUTPUT = ROOT / "runs" / "apple_freshness_eval.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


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

    dataset = datasets.ImageFolder(DATA, transform=transform)
    if len(dataset) == 0:
        raise ValueError(f"Held-out test dataset at {DATA} contains zero images.")
    if dataset.classes != classes:
        raise RuntimeError(
            f"Class-order mismatch. Dataset={dataset.classes}, checkpoint={classes}"
        )

    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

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
        "weights": str(WEIGHTS),
        "architecture": checkpoint.get("architecture", "efficientnet_b0"),
        "classes": classes,
        "samples_evaluated": sample_count,
        "accuracy": round(accuracy, 4),
        "macro": {
            "precision": round(float(macro_p), 4),
            "recall": round(float(macro_r), 4),
            "f1": round(float(macro_f1), 4),
        },
        "weighted": {
            "precision": round(float(weighted_p), 4),
            "recall": round(float(weighted_r), 4),
            "f1": round(float(weighted_f1), 4),
        },
        "per_class": per_class_dict,
        "confusion_matrix": cm.tolist(),
    }
    REPORT_OUTPUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation report to: {REPORT_OUTPUT}")


if __name__ == "__main__":
    main()
