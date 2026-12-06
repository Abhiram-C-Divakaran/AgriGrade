from __future__ import annotations

import shutil
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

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


def main() -> None:
    counts = validate_dataset_layout(DATA_ROOT)
    data_yaml = write_dataset_yaml(data_root=DATA_ROOT, names=NAMES)

    print(
        f"Validated YOLO segmentation dataset: "
        f"train={counts['train']} val={counts['val']} test={counts['test']}"
    )

    from ultralytics import YOLO

    model = YOLO("yolo11n-seg.pt")
    results = model.train(
        data=str(data_yaml),
        epochs=80,
        imgsz=640,
        batch=16,
        patience=15,
        project=str(RUNS_DIR),
        name="apple_defects",
        pretrained=True,
        seed=42,
        plots=True,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    if not best.exists() or best.stat().st_size == 0:
        raise RuntimeError(
            f"Training finished but a valid best checkpoint was not found at {best}"
        )

    MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, MODEL_OUTPUT)
    print(
        f"Copied best defect model ({MODEL_OUTPUT.stat().st_size:,} bytes) "
        f"from {best} to {MODEL_OUTPUT}"
    )

    if counts["test"] > 0:
        evaluate_model(weights_path=MODEL_OUTPUT, data_root=DATA_ROOT, split="test")
    else:
        print(
            "NOTE: Held-out test split (data/processed/apple_defects/images/test) is empty. "
            "Add held-out test images and run `python training/evaluate_defects.py` to evaluate."
        )


if __name__ == "__main__":
    main()
