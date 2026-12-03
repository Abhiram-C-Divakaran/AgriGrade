from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, UnidentifiedImageError

EXPECTED_CLASSES = ("fresh", "ripe", "overripe", "decayed")
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
IMBALANCE_WARNING_RATIO = 3.0
MIN_RECOMMENDED_TRAIN_PER_CLASS = 20

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED_DIR = ROOT / "data" / "processed" / "apple_freshness"
DEFAULT_RAW_DIR = ROOT / "data" / "raw" / "apple_freshness"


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


def _collect_images(directory: Path) -> List[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def validate_raw_freshness_dataset(data_dir: Path = DEFAULT_RAW_DIR) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    class_counts: Dict[str, int] = {cls: 0 for cls in EXPECTED_CLASSES}
    corrupted_files: List[Dict[str, str]] = []
    duplicate_hashes: Dict[str, List[str]] = {}
    seen_hashes: Dict[str, str] = {}

    if not data_dir.exists():
        errors.append(f"Raw dataset directory does not exist: {data_dir}")
        return {
            "valid": False,
            "mode": "raw",
            "data_dir": str(data_dir),
            "class_counts": class_counts,
            "imbalance_ratio": None,
            "corrupted_files": corrupted_files,
            "duplicate_count": 0,
            "errors": errors,
            "warnings": warnings,
        }

    for cls in EXPECTED_CLASSES:
        cls_dir = data_dir / cls
        if not cls_dir.is_dir():
            errors.append(f"Missing required class folder: {cls_dir}")
            continue

        images = _collect_images(cls_dir)
        valid_count = 0
        for img_path in images:
            err = _verify_image(img_path)
            if err:
                corrupted_files.append({"path": str(img_path), "error": err})
                continue
            valid_count += 1
            digest = _sha256(img_path)
            if digest in seen_hashes:
                duplicate_hashes.setdefault(digest, [seen_hashes[digest]]).append(str(img_path))
            else:
                seen_hashes[digest] = str(img_path)

        class_counts[cls] = valid_count
        if valid_count == 0:
            errors.append(f"Class '{cls}' contains 0 valid images.")
        elif valid_count < 3:
            errors.append(
                f"Class '{cls}' has only {valid_count} valid image(s); at least 3 are required for train/val/test."
            )

    if corrupted_files:
        errors.append(f"Found {len(corrupted_files)} corrupted or unreadable image(s).")

    non_zero = [c for c in class_counts.values() if c > 0]
    imbalance_ratio = (
        round(max(non_zero) / min(non_zero), 2) if len(non_zero) == len(EXPECTED_CLASSES) else None
    )
    if imbalance_ratio is not None and imbalance_ratio > IMBALANCE_WARNING_RATIO:
        warnings.append(
            f"Class imbalance detected (max/min ratio = {imbalance_ratio}x > {IMBALANCE_WARNING_RATIO}x). "
            "Training uses inverse-frequency class weights, but collecting more minority-class samples is recommended."
        )

    if duplicate_hashes:
        warnings.append(
            f"Detected {len(duplicate_hashes)} exact duplicate image group(s) in raw data "
            "(prepare_classifier_dataset.py will deduplicate before splitting)."
        )

    return {
        "valid": len(errors) == 0,
        "mode": "raw",
        "data_dir": str(data_dir),
        "class_counts": class_counts,
        "imbalance_ratio": imbalance_ratio,
        "corrupted_files": corrupted_files,
        "duplicate_count": len(duplicate_hashes),
        "errors": errors,
        "warnings": warnings,
    }


def validate_processed_freshness_dataset(data_dir: Path = DEFAULT_PROCESSED_DIR) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    split_counts: Dict[str, Dict[str, int]] = {
        split: {cls: 0 for cls in EXPECTED_CLASSES} for split in SPLITS
    }
    corrupted_files: List[Dict[str, str]] = []
    hashes_by_split: Dict[str, Dict[str, str]] = {split: {} for split in SPLITS}
    leakage: List[Dict[str, str]] = []

    if not data_dir.exists():
        errors.append(f"Processed dataset directory does not exist: {data_dir}")
        return {
            "valid": False,
            "mode": "processed",
            "data_dir": str(data_dir),
            "split_counts": split_counts,
            "totals_by_split": {s: 0 for s in SPLITS},
            "train_imbalance_ratio": None,
            "corrupted_files": corrupted_files,
            "cross_split_leakage": leakage,
            "errors": errors,
            "warnings": warnings,
        }

    for split in SPLITS:
        split_dir = data_dir / split
        if not split_dir.is_dir():
            errors.append(f"Missing required split directory: {split_dir}")
            continue

        unexpected_dirs = sorted(
            d.name for d in split_dir.iterdir() if d.is_dir() and d.name not in EXPECTED_CLASSES
        )
        if unexpected_dirs:
            errors.append(
                f"Unexpected class folder(s) in '{split}' split: {', '.join(unexpected_dirs)}"
            )

        for cls in EXPECTED_CLASSES:
            cls_dir = split_dir / cls
            if not cls_dir.is_dir():
                errors.append(f"Missing class folder '{cls}' in '{split}' split: {cls_dir}")
                continue

            images = _collect_images(cls_dir)
            valid_count = 0
            for img_path in images:
                err = _verify_image(img_path)
                if err:
                    corrupted_files.append({"path": str(img_path), "error": err})
                    continue
                valid_count += 1
                digest = _sha256(img_path)
                hashes_by_split[split][digest] = str(img_path)

            split_counts[split][cls] = valid_count
            if valid_count == 0:
                errors.append(f"Split '{split}' class '{cls}' contains 0 valid images.")
            elif split == "train" and valid_count < MIN_RECOMMENDED_TRAIN_PER_CLASS:
                warnings.append(
                    f"Train split class '{cls}' has only {valid_count} images "
                    f"(recommended >= {MIN_RECOMMENDED_TRAIN_PER_CLASS})."
                )

    # Check cross-split SHA-256 leakage between train/val/test.
    split_pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for split_a, split_b in split_pairs:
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

    if corrupted_files:
        errors.append(f"Found {len(corrupted_files)} corrupted or unreadable image(s).")
    if leakage:
        errors.append(
            f"Detected {len(leakage)} exact duplicate image(s) shared across train/val/test splits (data leakage)."
        )

    train_vals = list(split_counts["train"].values())
    train_imbalance_ratio = (
        round(max(train_vals) / min(train_vals), 2) if all(v > 0 for v in train_vals) else None
    )
    if train_imbalance_ratio is not None and train_imbalance_ratio > IMBALANCE_WARNING_RATIO:
        warnings.append(
            f"Train split class imbalance ratio is {train_imbalance_ratio}x (> {IMBALANCE_WARNING_RATIO}x)."
        )

    totals_by_split = {split: sum(split_counts[split].values()) for split in SPLITS}
    return {
        "valid": len(errors) == 0,
        "mode": "processed",
        "data_dir": str(data_dir),
        "split_counts": split_counts,
        "totals_by_split": totals_by_split,
        "train_imbalance_ratio": train_imbalance_ratio,
        "corrupted_files": corrupted_files,
        "cross_split_leakage": leakage,
        "errors": errors,
        "warnings": warnings,
    }


def _print_report(report: Dict[str, Any]) -> None:
    status = "VALID" if report["valid"] else "INVALID"
    print(f"Freshness Dataset Audit [{report['mode']}]: {status}")
    print(f"Directory: {report['data_dir']}")

    if report["mode"] == "raw":
        print("Class counts:", report["class_counts"])
        print("Imbalance ratio:", report["imbalance_ratio"])
    else:
        for split in SPLITS:
            print(
                f"  {split:<5} total={report['totals_by_split'][split]:<5} "
                f"counts={report['split_counts'][split]}"
            )
        print("Train imbalance ratio:", report["train_imbalance_ratio"])
        print("Cross-split leakage count:", len(report["cross_split_leakage"]))

    print("Corrupted images:", len(report["corrupted_files"]))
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
        description="Validate Apple freshness classification dataset (splits, balance, corrupt files, leakage)."
    )
    parser.add_argument(
        "--mode",
        choices=("processed", "raw"),
        default="processed",
        help="Validate prepared train/val/test splits ('processed') or raw class folders ('raw').",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional custom dataset root directory.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON audit report.",
    )
    args = parser.parse_args()

    if args.mode == "raw":
        target = args.data_dir or DEFAULT_RAW_DIR
        report = validate_raw_freshness_dataset(target)
    else:
        target = args.data_dir or DEFAULT_PROCESSED_DIR
        report = validate_processed_freshness_dataset(target)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_report(report)

    sys.exit(0 if report["valid"] else 1)


if __name__ == "__main__":
    main()
