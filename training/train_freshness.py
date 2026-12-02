from __future__ import annotations

import copy
import random
from pathlib import Path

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
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
    set_reproducible_seed(SEED)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    required = [DATA / "train", DATA / "val", DATA / "test"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Prepared freshness dataset is missing. Run "
            "training/prepare_classifier_dataset.py first. Missing: " + ", ".join(missing)
        )

    train_ds = datasets.ImageFolder(DATA / "train", transform=train_transform)
    val_ds = datasets.ImageFolder(DATA / "val", transform=eval_transform)
    test_ds = datasets.ImageFolder(DATA / "test", transform=eval_transform)
    validate_splits(train_ds, val_ds, test_ds)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    weights = models.EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(train_ds.classes))
    model.to(DEVICE)

    class_counts = torch.bincount(
        torch.tensor(train_ds.targets), minlength=len(train_ds.classes)
    ).float()
    class_weights = class_counts.sum() / torch.clamp(class_counts, min=1)
    class_weights = class_weights / class_weights.mean()

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    best_score = (-1.0, -1.0)
    best_val_metrics: dict[str, float] | None = None
    best_epoch = 0
    best_state = None

    print(f"Device: {DEVICE}")
    print(f"Seed: {SEED}")
    print(f"Classes: {train_ds.classes}")
    print(
        f"Samples: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}"
    )
    print(
        "Train class counts:",
        {name: int(class_counts[i].item()) for i, name in enumerate(train_ds.classes)},
    )

    for epoch in range(1, EPOCHS + 1):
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

        print(
            f"epoch={epoch:02d}/{EPOCHS:02d} "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        candidate_score = (val_metrics["macro_f1"], val_metrics["accuracy"])
        if candidate_score > best_score:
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
                    "seed": SEED,
                    "best_epoch": best_epoch,
                    "best_val_accuracy": val_metrics["accuracy"],
                    "best_val_macro_f1": val_metrics["macro_f1"],
                    "best_val_loss": val_metrics["loss"],
                    "split_counts": {
                        "train": len(train_ds),
                        "val": len(val_ds),
                        "test": len(test_ds),
                    },
                },
                OUTPUT,
            )
            print(f"Saved best checkpoint (epoch {best_epoch}): {OUTPUT}")

    if best_state is None or best_val_metrics is None:
        raise RuntimeError("Training completed without producing a checkpoint.")

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, criterion)
    print("\n--- Final Held-Out Test Evaluation ---")
    print(f"Best epoch: {best_epoch}")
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
