from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, UnidentifiedImageError

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.evaluate_defects import (
    CONFIG_YAML,
    DATA_ROOT,
    EXPECTED_NAMES,
    IMAGE_EXTENSIONS,
    load_and_validate_yaml_config,
)

REQUIRED_SPLITS = ("train", "val")
ALL_SPLITS = ("train", "val", "test")
APPLE_CLASS_ID = 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_image(path: Path) -> str | None:
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if w <= 0 or h <= 0:
                return "Image has zero width or height."
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def validate_defects_dataset(
    data_root: Path = DATA_ROOT,
    config_yaml: Path = CONFIG_YAML,
    require_test: bool = False,
) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []

    try:
        names = load_and_validate_yaml_config(config_yaml)
    except Exception as exc:
        errors.append(str(exc))
        names = dict(EXPECTED_NAMES)

    valid_class_ids = set(names.keys())
    class_instance_counts: Dict[str, Dict[str, int]] = {
        split: {name: 0 for name in names.values()} for split in ALL_SPLITS
    }
    image_counts: Dict[str, int] = {split: 0 for split in ALL_SPLITS}
    corrupted_images: List[Dict[str, str]] = []
    missing_labels: List[str] = []
    orphan_labels: List[str] = []
    invalid_label_lines: List[Dict[str, Any]] = []
    images_missing_apple_polygon: List[str] = []
    hashes_by_split: Dict[str, Dict[str, str]] = {split: {} for split in ALL_SPLITS}
    leakage: List[Dict[str, str]] = []

    if not data_root.exists():
        errors.append(f"Defect segmentation dataset directory does not exist: {data_root}")
        return {
            "valid": False,
            "data_root": str(data_root),
            "config_yaml": str(config_yaml),
            "image_counts": image_counts,
            "class_instance_counts": class_instance_counts,
            "corrupted_images": corrupted_images,
            "missing_labels": missing_labels,
            "orphan_labels": orphan_labels,
            "invalid_label_lines": invalid_label_lines,
            "images_missing_apple_polygon": images_missing_apple_polygon,
            "cross_split_leakage": leakage,
            "errors": errors,
            "warnings": warnings,
        }

    for split in ALL_SPLITS:
        images_dir = data_root / "images" / split
        labels_dir = data_root / "labels" / split
        is_required = split in REQUIRED_SPLITS or (split == "test" and require_test)

        if not images_dir.is_dir() or not labels_dir.is_dir():
            msg = f"Missing '{split}' split directories (expected {images_dir} and {labels_dir})."
            if is_required:
                errors.append(msg)
            else:
                warnings.append(msg + " Add a held-out test split before running evaluate_defects.py.")
            continue

        images = sorted(
            p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        labels = sorted(labels_dir.glob("*.txt"))
        image_by_stem = {p.stem: p for p in images}
        label_by_stem = {p.stem: p for p in labels}

        if not images:
            msg = f"Split '{split}' images directory is empty: {images_dir}"
            if is_required:
                errors.append(msg)
            else:
                warnings.append(msg)
            continue

        # Validate images and missing labels
        for stem, img_path in image_by_stem.items():
            err = _verify_image(img_path)
            if err:
                corrupted_images.append({"split": split, "path": str(img_path), "error": err})
                continue

            image_counts[split] += 1
            hashes_by_split[split][_sha256(img_path)] = str(img_path)

            if stem not in label_by_stem:
                missing_labels.append(str(img_path))

        # Check orphan label files without a corresponding image
        for stem, lbl_path in label_by_stem.items():
            if stem not in image_by_stem:
                orphan_labels.append(str(lbl_path))

        # Parse and validate polygon annotations in every label file
        for lbl_path in labels:
            has_apple_polygon = False
            lines = lbl_path.read_text(encoding="utf-8").splitlines()
            non_empty_lines = 0

            for line_num, raw_line in enumerate(lines, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                non_empty_lines += 1
                parts = line.split()
                try:
                    class_id = int(parts[0])
                    coords = [float(v) for v in parts[1:]]
                except ValueError:
                    invalid_label_lines.append(
                        {
                            "file": str(lbl_path),
                            "line": line_num,
                            "reason": "Expected integer class_id followed by float coordinates.",
                        }
                    )
                    continue

                if class_id not in valid_class_ids:
                    invalid_label_lines.append(
                        {
                            "file": str(lbl_path),
                            "line": line_num,
                            "reason": f"Invalid class_id {class_id} (expected 0..{max(valid_class_ids)}).",
                        }
                    )
                    continue

                if len(coords) < 6 or len(coords) % 2 != 0:
                    invalid_label_lines.append(
                        {
                            "file": str(lbl_path),
                            "line": line_num,
                            "reason": f"Segmentation polygon requires >= 6 even coordinates, got {len(coords)}.",
                        }
                    )
                    continue

                if any(c < 0.0 or c > 1.0 for c in coords):
                    invalid_label_lines.append(
                        {
                            "file": str(lbl_path),
                            "line": line_num,
                            "reason": "Polygon coordinates must be normalized within [0.0, 1.0].",
                        }
                    )
                    continue

                class_name = names[class_id]
                class_instance_counts[split][class_name] += 1
                if class_id == APPLE_CLASS_ID:
                    has_apple_polygon = True

            if non_empty_lines == 0 or not has_apple_polygon:
                images_missing_apple_polygon.append(str(lbl_path))

    # Cross-split SHA-256 leakage detection
    for split_a, split_b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = set(hashes_by_split[split_a].keys()) & set(hashes_by_split[split_b].keys())
        for digest in sorted(shared):
            leakage.append(
                {
                    "sha256": digest,
                    "split_a": split_a,
                    "path_a": hashes_by_split[split_a][digest],
                    "split_b": split_b,
                    "path_b": hashes_by_split[split_b][digest],
                }
            )

    if corrupted_images:
        errors.append(f"Found {len(corrupted_images)} corrupted or unreadable image(s).")
    if missing_labels:
        errors.append(f"Found {len(missing_labels)} image(s) missing corresponding .txt label files.")
    if invalid_label_lines:
        errors.append(f"Found {len(invalid_label_lines)} invalid YOLO segmentation annotation line(s).")
    if images_missing_apple_polygon:
        errors.append(
            f"Found {len(images_missing_apple_polygon)} label file(s) without a foreground 'apple' (class 0) polygon."
        )
    if leakage:
        errors.append(
            f"Detected {len(leakage)} duplicate image(s) shared across train/val/test splits (data leakage)."
        )

    if orphan_labels:
        warnings.append(f"Found {len(orphan_labels)} orphan .txt label file(s) with no matching image.")

    # Warn about missing defect classes in train split
    train_defect_counts = {
        cls: cnt for cls, cnt in class_instance_counts["train"].items() if cls != "apple"
    }
    zero_defect_classes = sorted(cls for cls, cnt in train_defect_counts.items() if cnt == 0)
    if image_counts["train"] > 0 and zero_defect_classes:
        warnings.append(
            f"Train split currently has 0 polygon instances for defect class(es): {', '.join(zero_defect_classes)}."
        )

    return {
        "valid": len(errors) == 0,
        "data_root": str(data_root),
        "config_yaml": str(config_yaml),
        "image_counts": image_counts,
        "class_instance_counts": class_instance_counts,
        "corrupted_images": corrupted_images,
        "missing_labels": missing_labels,
        "orphan_labels": orphan_labels,
        "invalid_label_lines": invalid_label_lines,
        "images_missing_apple_polygon": images_missing_apple_polygon,
        "cross_split_leakage": leakage,
        "errors": errors,
        "warnings": warnings,
    }


def _print_report(report: Dict[str, Any]) -> None:
    status = "VALID" if report["valid"] else "INVALID"
    print(f"Defect Segmentation Dataset Audit: {status}")
    print(f"Directory: {report['data_root']}")
    for split in ALL_SPLITS:
        print(
            f"  {split:<5} images={report['image_counts'][split]:<5} "
            f"polygons={report['class_instance_counts'][split]}"
        )
    print("Corrupted images:", len(report["corrupted_images"]))
    print("Missing labels:", len(report["missing_labels"]))
    print("Orphan labels:", len(report["orphan_labels"]))
    print("Invalid label lines:", len(report["invalid_label_lines"]))
    print("Labels missing apple polygon:", len(report["images_missing_apple_polygon"]))
    print("Cross-split leakage count:", len(report["cross_split_leakage"]))

    if report["warnings"]:
        print("\nWarnings:")
        for warn in report["warnings"]:
            print(f"  - {warn}")
    if report["errors"]:
        print("\nErrors:")
        for err in report["errors"]:
            print(f"  - {err}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate YOLO11 Apple defect segmentation dataset (images, polygons, class balance, leakage)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_ROOT,
        help="Path to processed YOLO segmentation dataset root.",
    )
    parser.add_argument(
        "--require-test",
        action="store_true",
        help="Fail validation if the held-out test split is missing or empty.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON audit report.",
    )
    args = parser.parse_args()

    report = validate_defects_dataset(
        data_root=args.data_dir,
        require_test=args.require_test,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_report(report)

    sys.exit(0 if report["valid"] else 1)


if __name__ == "__main__":
    main()
