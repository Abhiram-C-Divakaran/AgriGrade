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


def _polygon_area_normalized(coords: list[float]) -> float:
    """Compute polygon area in normalized [0, 1]^2 coordinates via the shoelace formula."""
    xs = coords[0::2]
    ys = coords[1::2]
    n = len(xs)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        j = (i + 1) % n
        total += xs[i] * ys[j] - xs[j] * ys[i]
    return abs(total) * 0.5


def _is_axis_aligned_rectangle(coords: list[float], tol: float = 1e-3) -> bool:
    """Detect suspicious 4-vertex axis-aligned boxes on defect classes (possible bbox-to-mask shortcut)."""
    if len(coords) != 8:
        return False
    pts = [(coords[i], coords[i + 1]) for i in range(0, 8, 2)]
    xs = sorted({round(p[0], 3) for p in pts})
    ys = sorted({round(p[1], 3) for p in pts})
    if len(xs) != 2 or len(ys) != 2:
        return False
    expected_corners = {(xs[0], ys[0]), (xs[1], ys[0]), (xs[1], ys[1]), (xs[0], ys[1])}
    rounded_pts = {(round(p[0], 3), round(p[1], 3)) for p in pts}
    return rounded_pts == expected_corners and (xs[1] - xs[0]) > tol and (ys[1] - ys[0]) > tol


def validate_label(label_path: Path) -> tuple[list[str], dict[str, int]]:
    errors, counts, _warnings = validate_label_detailed(label_path)
    return errors, counts


def validate_label_detailed(label_path: Path) -> tuple[list[str], dict[str, int], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    counts: dict[str, int] = {cls: 0 for cls in DEFECT_CLASSES}
    apple_seen = False
    non_empty_lines = 0
    seen_polygons: dict[tuple[tuple[float, float], ...], list[int]] = {}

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
        parsed_coords: list[float] = []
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
                continue
            parsed_coords.append(number)

        if coord_valid:
            if _polygon_area_normalized(parsed_coords) <= 1e-6:
                errors.append(f"line {line_number}: degenerate zero-area polygon")
                continue

            poly_sig = tuple(
                sorted(
                    (round(parsed_coords[i], 4), round(parsed_coords[i + 1], 4))
                    for i in range(0, len(parsed_coords), 2)
                )
            )
            prev_classes = seen_polygons.setdefault(poly_sig, [])
            if class_id in prev_classes:
                errors.append(f"line {line_number}: duplicate identical polygon for class {DEFECT_CLASSES[class_id]}")
                continue
            if prev_classes:
                prior_names = ", ".join(DEFECT_CLASSES[c] for c in prev_classes)
                errors.append(
                    f"line {line_number}: conflicting class '{DEFECT_CLASSES[class_id]}' shares identical polygon with '{prior_names}'"
                )
                continue
            prev_classes.append(class_id)

            if class_id != 0 and _is_axis_aligned_rectangle(parsed_coords):
                warnings.append(
                    f"line {line_number}: class '{DEFECT_CLASSES[class_id]}' is a 4-point axis-aligned rectangle; verify it is not a converted bounding box"
                )

            counts[DEFECT_CLASSES[class_id]] += 1
            if class_id == 0:
                apple_seen = True

    if non_empty_lines == 0:
        errors.append("label file is empty")
    elif not apple_seen:
        errors.append("missing apple foreground polygon (class 0)")
    return errors, counts, warnings


def validate_yolo_annotations(
    dataset_root: Path = DATA_DIR / "processed" / "apple_defects",
    yaml_config: Path = DEFAULT_YAML_CONFIG,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    yaml_errors = validate_yaml_classes(yaml_config)
    rows: list[dict[str, str]] = []
    orphan_labels: list[str] = []
    bbox_like_warnings: list[dict[str, str]] = []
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
                lbl_errors, lbl_counts, lbl_warnings = validate_label_detailed(label)
                errors.extend(lbl_errors)
                for warn in lbl_warnings:
                    bbox_like_warnings.append({"split": split, "label": str(label), "warning": warn})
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
        "bbox_like_warning_count": len(bbox_like_warnings),
        "bbox_like_warnings": bbox_like_warnings[:50],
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
