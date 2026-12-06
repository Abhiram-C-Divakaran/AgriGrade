from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Any

import yaml

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.data_utils import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DEFECT_CLASSES,
    ROOT,
    SUPPORTED_EXTENSIONS,
    validate_image,
    write_csv,
    write_json,
)

DEFAULT_YAML_CONFIG = ROOT / "training" / "apple_defects.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate YOLO segmentation annotations for Apple defects.")
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "processed" / "apple_defects")
    parser.add_argument("--yaml-config", type=Path, default=DEFAULT_YAML_CONFIG)
    return parser.parse_args()


def validate_yaml_classes(yaml_path: Path = DEFAULT_YAML_CONFIG) -> list[str]:
    errors: list[str] = []
    if not yaml_path.exists():
        return [f"Missing YOLO config YAML: {yaml_path}"]
    try:
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Failed to parse {yaml_path}: {exc}"]
    names = raw.get("names") if isinstance(raw, dict) else None
    if not isinstance(names, dict):
        return [f"Invalid YOLO config at {yaml_path}: missing 'names' mapping."]
    expected = {idx: name for idx, name in enumerate(DEFECT_CLASSES)}
    parsed = {int(k): str(v).strip() for k, v in names.items()}
    if parsed != expected:
        errors.append(f"YAML class mismatch in {yaml_path}: expected {expected}, found {parsed}")
    return errors


def validate_label(label_path: Path) -> tuple[list[str], dict[str, int]]:
    errors: list[str] = []
    counts: dict[str, int] = {cls: 0 for cls in DEFECT_CLASSES}
    apple_seen = False
    non_empty_lines = 0

    for line_number, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        non_empty_lines += 1
        parts = line.split()
        try:
            class_id = int(parts[0])
        except ValueError:
            errors.append(f"line {line_number}: invalid class id")
            continue
        if not 0 <= class_id < len(DEFECT_CLASSES):
            errors.append(f"line {line_number}: class id {class_id} outside 0..{len(DEFECT_CLASSES) - 1}")
            continue

        values = parts[1:]
        if len(values) < 6 or len(values) % 2 != 0:
            errors.append(f"line {line_number}: polygon requires at least 3 x/y points")
            continue

        coord_valid = True
        for index, value in enumerate(values):
            try:
                number = float(value)
            except ValueError:
                errors.append(f"line {line_number}: coordinate {index} is not numeric")
                coord_valid = False
                continue
            if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                errors.append(f"line {line_number}: coordinate {number} outside 0..1")
                coord_valid = False

        if coord_valid:
            counts[DEFECT_CLASSES[class_id]] += 1
            if class_id == 0:
                apple_seen = True

    if non_empty_lines == 0:
        errors.append("label file is empty")
    elif not apple_seen:
        errors.append("missing apple foreground polygon (class 0)")
    return errors, counts


def validate_yolo_annotations(
    dataset_root: Path = DATA_DIR / "processed" / "apple_defects",
    yaml_config: Path = DEFAULT_YAML_CONFIG,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    yaml_errors = validate_yaml_classes(yaml_config)
    rows: list[dict[str, str]] = []
    orphan_labels: list[str] = []
    critical = len(yaml_errors)
    total = 0
    class_counts: dict[str, int] = {cls: 0 for cls in DEFECT_CLASSES}
    split_image_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    for split in ("train", "val", "test"):
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        images = (
            sorted(
                p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            )
            if image_dir.is_dir()
            else []
        )
        labels = sorted(label_dir.glob("*.txt")) if label_dir.is_dir() else []
        image_stems = {img.stem for img in images}

        for lbl in labels:
            if lbl.stem not in image_stems:
                orphan_labels.append(str(lbl))
                critical += 1
                rows.append(
                    {
                        "split": split,
                        "image": "",
                        "label": str(lbl),
                        "valid": "false",
                        "errors": "orphan label file without matching image",
                    }
                )

        for image in images:
            total += 1
            split_image_counts[split] += 1
            label = label_dir / f"{image.stem}.txt"
            errors: list[str] = []

            img_check = validate_image(image, minimum_size=16)
            if not img_check.valid:
                errors.append(f"invalid image ({img_check.reason})")

            if not label.exists():
                errors.append("missing label file")
            else:
                lbl_errors, lbl_counts = validate_label(label)
                errors.extend(lbl_errors)
                for cls_name, cnt in lbl_counts.items():
                    class_counts[cls_name] += cnt

            if errors:
                critical += 1
            rows.append(
                {
                    "split": split,
                    "image": str(image),
                    "label": str(label),
                    "valid": str(not errors).lower(),
                    "errors": " | ".join(errors),
                }
            )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    report_csv = artifacts_dir / "annotation_validation_report.csv"
    write_csv(report_csv, rows, ["split", "image", "label", "valid", "errors"])

    summary = {
        "dataset_root": str(dataset_root),
        "yaml_errors": yaml_errors,
        "images_checked": total,
        "split_image_counts": split_image_counts,
        "class_instance_counts": class_counts,
        "orphan_label_count": len(orphan_labels),
        "critical_error_count": critical,
        "valid": critical == 0,
        "report_csv": str(report_csv),
    }
    write_json(artifacts_dir / "annotation_validation_summary.json", summary)
    return summary


def main() -> None:
    args = parse_args()
    summary = validate_yolo_annotations(
        dataset_root=args.dataset,
        yaml_config=args.yaml_config,
        artifacts_dir=ARTIFACTS_DIR,
    )
    print(f"Segmentation images checked: {summary['images_checked']}")
    print(f"Orphan labels found: {summary['orphan_label_count']}")
    print(f"Critical annotation errors: {summary['critical_error_count']}")
    print(f"Report: {summary['report_csv']}")
    if not summary["valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
