from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.data_utils import ARTIFACTS_DIR, DATA_DIR, MANIFEST_DIR
from training.evaluate_defects import (
    DATA_ROOT,
    EXPECTED_NAMES as NAMES,
    MODEL_WEIGHTS as MODEL_OUTPUT,
    RUNS_DIR,
    evaluate_model,
    list_images,
    load_and_validate_yaml_config,
    validate_split_directory,
    write_dataset_yaml,
)
from training.prepare_all_data import evaluate_dataset_readiness

TRAINING_REPORT_OUTPUT = RUNS_DIR / "apple_defects_training_report.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_dataset_version(data_dir: Path = DATA_DIR, manifest_dir: Path = MANIFEST_DIR) -> dict[str, Any]:
    version_tag = (data_dir / "VERSION").read_text(encoding="utf-8").strip() if (data_dir / "VERSION").is_file() else None
    version_meta: dict[str, Any] = {}
    version_json = manifest_dir / "dataset_version.json"
    if version_json.is_file():
        try:
            loaded = json.loads(version_json.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                version_meta = loaded
        except (OSError, json.JSONDecodeError):
            version_meta = {}
    return {
        "version_tag": version_tag or version_meta.get("version"),
        "dataset_version_json": version_meta,
    }


def verify_training_readiness(
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Enforce the conservative Phase 3/4 dataset readiness gate before defect training starts."""
    readiness = evaluate_dataset_readiness(
        data_dir=data_dir,
        manifest_dir=manifest_dir or (data_dir / "manifests"),
        artifacts_dir=artifacts_dir,
        auto_split=False,
    )
    if not readiness["ready_for_training"]:
        blockers_text = "\n".join(f"- {b}" for b in readiness["blockers"])
        raise RuntimeError(
            "Refusing to start YOLO11 defect segmentation training because the dataset readiness gate failed "
            "(DATASET READY FOR TRAINING: NO).\n"
            f"Blockers:\n{blockers_text}"
        )
    return readiness


def write_training_report(
    checkpoint_path: Path,
    split_counts: dict[str, int],
    training_config: dict[str, Any],
    data_dir: Path = DATA_DIR,
    manifest_dir: Path = MANIFEST_DIR,
    report_path: Path = TRAINING_REPORT_OUTPUT,
) -> dict[str, Any]:
    """Record training hyperparameters, dataset version, split counts, and checkpoint SHA-256."""
    payload = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "training_config": training_config,
        "dataset_version": _read_dataset_version(data_dir=data_dir, manifest_dir=manifest_dir),
        "split_image_counts": split_counts,
        "checkpoint": {
            "path": str(checkpoint_path),
            "size_bytes": checkpoint_path.stat().st_size,
            "sha256": _sha256_file(checkpoint_path),
        },
        "classes": NAMES,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def validate_dataset_layout(data_root: Path = DATA_ROOT) -> dict[str, int]:
    names = load_and_validate_yaml_config()
    valid_ids = set(names.keys())

    train_count = validate_split_directory(data_root, "train", valid_ids)
    val_count = validate_split_directory(data_root, "val", valid_ids)

    test_images = list_images(data_root / "images" / "test")
    test_count = 0
    if test_images:
        test_count = validate_split_directory(data_root, "test", valid_ids)

    return {
        "train": train_count,
        "val": val_count,
        "test": test_count,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLO11-seg Apple defect segmentation after verifying the dataset readiness gate."
    )
    parser.add_argument("--model", default="yolo11n-seg.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        verify_training_readiness(data_dir=DATA_DIR, manifest_dir=MANIFEST_DIR, artifacts_dir=ARTIFACTS_DIR)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(3)

    counts = validate_dataset_layout(DATA_ROOT)
    data_yaml = write_dataset_yaml(data_root=DATA_ROOT, names=NAMES)

    print(
        f"Validated YOLO segmentation dataset: "
        f"train={counts['train']} val={counts['val']} test={counts['test']}"
    )

    from ultralytics import YOLO

    training_config = {
        "base_model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "seed": args.seed,
        "pretrained": True,
    }

    model = YOLO(args.model)
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        project=str(RUNS_DIR),
        name="apple_defects",
        pretrained=True,
        seed=args.seed,
        plots=True,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    if not best.exists() or best.stat().st_size == 0:
        raise RuntimeError(
            f"Training finished but a valid best checkpoint was not found at {best}"
        )

    MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, MODEL_OUTPUT)
    report = write_training_report(
        checkpoint_path=MODEL_OUTPUT,
        split_counts=counts,
        training_config=training_config,
    )
    print(
        f"Copied best defect model ({MODEL_OUTPUT.stat().st_size:,} bytes, "
        f"sha256={report['checkpoint']['sha256']}) from {best} to {MODEL_OUTPUT}"
    )
    print(f"Saved training provenance report to: {TRAINING_REPORT_OUTPUT}")

    if counts["test"] > 0:
        evaluate_model(weights_path=MODEL_OUTPUT, data_root=DATA_ROOT, split="test")
    else:
        print(
            "NOTE: Held-out test split (data/processed/apple_defects/images/test) is empty. "
            "Add held-out test images and run `python training/evaluate_defects.py` to evaluate."
        )


if __name__ == "__main__":
    main()
