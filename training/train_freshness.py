from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

SEED = 42
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-4
EXPECTED_CLASSES = ("decayed", "fresh", "overripe", "ripe")
INPUT_SIZE = (224, 224)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "apple_freshness"
OUTPUT = ROOT / "models" / "apple_freshness_best.pt"
REPORT_OUTPUT = ROOT / "runs" / "apple_freshness_training.json"
PROVENANCE_PATH = ROOT / "data" / "processed" / "apple_freshness_provenance.json"
DATASET_VERSION_PATH = ROOT / "data" / "manifests" / "dataset_version.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json_if_present(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train EfficientNet-B0 Apple freshness classifier and write runs/apple_freshness_training.json."
    )
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--report-output", type=Path, default=REPORT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def set_reproducible_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


train_transform = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(INPUT_SIZE[0], scale=(0.85, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.08,
            hue=0.02,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)

eval_transform = transforms.Compose(
    [
        transforms.Resize(INPUT_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


def validate_splits(
    train_ds: datasets.ImageFolder,
    val_ds: datasets.ImageFolder,
    test_ds: datasets.ImageFolder,
) -> None:
    expected_set = set(EXPECTED_CLASSES)
    for split_name, ds in (("train", train_ds), ("val", val_ds), ("test", test_ds)):
        if len(ds) == 0:
            raise ValueError(f"Freshness dataset split '{split_name}' is empty.")

        found_set = set(ds.classes)
        missing = sorted(expected_set - found_set)
        unexpected = sorted(found_set - expected_set)
        if missing or unexpected:
            raise ValueError(
                f"Class mismatch in '{split_name}' split. "
                f"Expected {sorted(expected_set)}, found {ds.classes} "
                f"(missing={missing}, unexpected={unexpected})."
            )

        counts = np.bincount(ds.targets, minlength=len(ds.classes))
        empty_classes = [ds.classes[idx] for idx, cnt in enumerate(counts) if cnt == 0]
        if empty_classes:
            raise ValueError(
                f"Split '{split_name}' has zero samples for class(es): {', '.join(empty_classes)}."
            )

    if not (train_ds.classes == val_ds.classes == test_ds.classes):
        raise ValueError(
            f"Class order mismatch across splits: train={train_ds.classes}, "
            f"val={val_ds.classes}, test={test_ds.classes}."
        )


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> dict[str, float]:
    model.eval()
    total = 0
    correct = 0
    running_loss = 0.0
    truth: list[int] = []
    preds: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            logits = model(images)
            loss = criterion(logits, labels)

            running_loss += loss.item() * images.size(0)
            predictions = logits.argmax(dim=1)
            total += labels.size(0)
            correct += (predictions == labels).sum().item()
            truth.extend(labels.cpu().tolist())
            preds.extend(predictions.cpu().tolist())

    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        truth,
        preds,
        average="macro",
        zero_division=0,
    )

    return {
        "loss": running_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
    }


def main() -> None:
    args = parse_args()
    seed = args.seed
    epochs = args.epochs
    batch_size = args.batch_size
    learning_rate = args.lr
    data_dir = args.data
    output_path = args.output
    report_path = args.report_output

    started_at = datetime.now(timezone.utc).isoformat()
    start_perf = time.perf_counter()

    set_reproducible_seed(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    required = [data_dir / "train", data_dir / "val", data_dir / "test"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Prepared freshness dataset is missing. Run "
            "training/split_dataset.py --task freshness first. Missing: " + ", ".join(missing)
        )

    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_transform)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=eval_transform)
    test_ds = datasets.ImageFolder(data_dir / "test", transform=eval_transform)
    validate_splits(train_ds, val_ds, test_ds)

    dataset_version = _load_json_if_present(DATASET_VERSION_PATH)
    provenance = _load_json_if_present(PROVENANCE_PATH)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    weights = models.EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(train_ds.classes))
    model.to(DEVICE)

    class_counts = torch.bincount(
        torch.tensor(train_ds.targets), minlength=len(train_ds.classes)
    ).float()
    val_counts = torch.bincount(
        torch.tensor(val_ds.targets), minlength=len(val_ds.classes)
    )
    test_counts = torch.bincount(
        torch.tensor(test_ds.targets), minlength=len(test_ds.classes)
    )
    class_weights = class_counts.sum() / torch.clamp(class_counts, min=1)
    class_weights = class_weights / class_weights.mean()

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    best_score = (-1.0, -1.0)
    best_val_metrics: dict[str, float] | None = None
    best_epoch = 0
    best_state = None
    history: list[dict[str, Any]] = []

    train_class_map = {name: int(class_counts[i].item()) for i, name in enumerate(train_ds.classes)}
    val_class_map = {name: int(val_counts[i].item()) for i, name in enumerate(val_ds.classes)}
    test_class_map = {name: int(test_counts[i].item()) for i, name in enumerate(test_ds.classes)}
    class_weight_map = {name: round(float(class_weights[i].item()), 6) for i, name in enumerate(train_ds.classes)}

    print(f"Device: {DEVICE}")
    print(f"Seed: {seed}")
    print(f"Classes: {train_ds.classes}")
    print(f"Samples: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
    print("Train class counts:", train_class_map)
    print("Val class counts:", val_class_map)
    print("Test class counts:", test_class_map)

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        total = 0
        correct = 0
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            predictions = logits.argmax(dim=1)
            total += labels.size(0)
            correct += (predictions == labels).sum().item()

        train_loss = running_loss / max(total, 1)
        train_accuracy = correct / max(total, 1)
        val_metrics = evaluate(model, val_loader, criterion)
        epoch_secs = round(time.perf_counter() - epoch_start, 2)

        print(
            f"epoch={epoch:02d}/{epochs:02d} "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} ({epoch_secs:.1f}s)"
        )

        candidate_score = (val_metrics["macro_f1"], val_metrics["accuracy"])
        is_best = candidate_score > best_score
        if is_best:
            best_score = candidate_score
            best_val_metrics = val_metrics
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "state_dict": best_state,
                    "classes": train_ds.classes,
                    "architecture": "efficientnet_b0",
                    "input_size": list(INPUT_SIZE),
                    "normalization": {
                        "mean": IMAGENET_MEAN,
                        "std": IMAGENET_STD,
                    },
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "best_val_accuracy": val_metrics["accuracy"],
                    "best_val_macro_f1": val_metrics["macro_f1"],
                    "best_val_loss": val_metrics["loss"],
                    "dataset_version": dataset_version.get("version") if dataset_version else None,
                    "provenance_manifest_sha256": provenance.get("manifest_sha256") if provenance else None,
                    "trained_at": datetime.now(timezone.utc).isoformat(),
                    "split_counts": {
                        "train": len(train_ds),
                        "val": len(val_ds),
                        "test": len(test_ds),
                    },
                },
                output_path,
            )
            print(f"Saved best checkpoint (epoch {best_epoch}): {output_path}")

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(float(train_loss), 6),
                "train_accuracy": round(float(train_accuracy), 6),
                "val_loss": round(float(val_metrics["loss"]), 6),
                "val_accuracy": round(float(val_metrics["accuracy"]), 6),
                "val_macro_precision": round(float(val_metrics["macro_precision"]), 6),
                "val_macro_recall": round(float(val_metrics["macro_recall"]), 6),
                "val_macro_f1": round(float(val_metrics["macro_f1"]), 6),
                "duration_seconds": epoch_secs,
                "saved_best": is_best,
            }
        )

    if best_state is None or best_val_metrics is None:
        raise RuntimeError("Training completed without producing a checkpoint.")

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, criterion)
    total_seconds = round(time.perf_counter() - start_perf, 2)
    weights_sha256 = _file_sha256(output_path)
    weights_size_bytes = output_path.stat().st_size

    training_report = {
        "started_at": started_at,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": total_seconds,
        "hardware": {
            "device": str(DEVICE),
            "cuda_available": bool(torch.cuda.is_available()),
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "torch_num_threads": torch.get_num_threads(),
        },
        "training_configuration": {
            "architecture": "efficientnet_b0",
            "pretrained_weights": "EfficientNet_B0_Weights.DEFAULT",
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "optimizer": "AdamW",
            "weight_decay": 1e-4,
            "loss": "CrossEntropyLoss(class_balanced)",
            "class_weights": class_weight_map,
            "input_size": list(INPUT_SIZE),
            "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
            "data_dir": str(data_dir),
            "classes": train_ds.classes,
        },
        "dataset_version": dataset_version,
        "dataset_provenance": provenance,
        "split_counts": {
            "train": len(train_ds),
            "val": len(val_ds),
            "test": len(test_ds),
            "by_class": {
                "train": train_class_map,
                "val": val_class_map,
                "test": test_class_map,
            },
        },
        "checkpoint": {
            "path": str(output_path),
            "size_bytes": weights_size_bytes,
            "sha256": weights_sha256,
            "best_epoch": best_epoch,
            "selection_metric": "(val_macro_f1, val_accuracy)",
        },
        "best_validation_metrics": {
            "loss": round(float(best_val_metrics["loss"]), 6),
            "accuracy": round(float(best_val_metrics["accuracy"]), 6),
            "macro_precision": round(float(best_val_metrics["macro_precision"]), 6),
            "macro_recall": round(float(best_val_metrics["macro_recall"]), 6),
            "macro_f1": round(float(best_val_metrics["macro_f1"]), 6),
        },
        "held_out_test_summary": {
            "samples": len(test_ds),
            "loss": round(float(test_metrics["loss"]), 6),
            "accuracy": round(float(test_metrics["accuracy"]), 6),
            "macro_precision": round(float(test_metrics["macro_precision"]), 6),
            "macro_recall": round(float(test_metrics["macro_recall"]), 6),
            "macro_f1": round(float(test_metrics["macro_f1"]), 6),
        },
        "history": history,
    }
    report_path.write_text(json.dumps(training_report, indent=2), encoding="utf-8")

    print("\n--- Final Held-Out Test Evaluation ---")
    print(f"Best epoch: {best_epoch}")
    print(f"Checkpoint SHA-256: {weights_sha256} ({weights_size_bytes} bytes)")
    print(f"Training report: {report_path}")
    print(
        f"Best validation: acc={best_val_metrics['accuracy']:.4f} "
        f"macro_f1={best_val_metrics['macro_f1']:.4f}"
    )
    print(
        f"Held-out test ({len(test_ds)} samples): "
        f"loss={test_metrics['loss']:.4f} "
        f"acc={test_metrics['accuracy']:.4f} "
        f"macro_precision={test_metrics['macro_precision']:.4f} "
        f"macro_recall={test_metrics['macro_recall']:.4f} "
        f"macro_f1={test_metrics['macro_f1']:.4f}"
    )
    print("Run `python training/evaluate_freshness.py` for full per-class metrics and confusion matrix.")


if __name__ == "__main__":
    main()
