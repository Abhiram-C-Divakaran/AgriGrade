from __future__ import annotations

import argparse
import csv
from datetime import date
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, UnidentifiedImageError

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.data_utils import (
    DATA_DIR,
    MANIFEST_DIR,
    append_manifest,
    ensure_dirs,
    phash_file,
    safe_relative_path,
    stable_image_id,
    upsert_source_registry,
)
from training.evaluate_defects import DATA_ROOT, EXPECTED_NAMES, IMAGE_EXTENSIONS, load_and_validate_yaml_config

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_records(records: List[Any], seed: int = SEED) -> Tuple[List[Any], List[Any], List[Any]]:
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    count = len(shuffled)
    if count < 3:
        raise ValueError(
            f"Need at least 3 annotated images to populate train/val/test splits (found {count})."
        )
    val_count = max(1, int(count * VAL_RATIO))
    test_count = max(1, int(count * (1.0 - TRAIN_RATIO - VAL_RATIO)))
    train_count = count - val_count - test_count
    if train_count < 1:
        train_count = 1
        remaining = count - train_count
        val_count = max(1, remaining // 2)
        test_count = remaining - val_count
    return (
        shuffled[:train_count],
        shuffled[train_count : train_count + val_count],
        shuffled[train_count + val_count :],
    )


def convert_labelme_directory(
    input_dir: Path,
    output_dir: Path = DATA_ROOT,
    source_name: str = "manual_annotation",
    source_license: str = "unspecified",
    source_url: str = "",
    attribution: str = "",
    seed: int = SEED,
) -> Dict[str, Any]:
    """Convert Labelme polygon JSON annotations into normalized YOLO11 segmentation splits."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Labelme annotation directory not found: {input_dir}")

    names = load_and_validate_yaml_config()
    name_to_id = {v.lower(): k for k, v in names.items()}

    json_files = sorted(input_dir.rglob("*.json"))
    if not json_files:
        raise ValueError(f"No Labelme .json files found under {input_dir}")

    parsed_entries: List[Tuple[Path, List[str], str]] = []
    seen_hashes: set[str] = set()
    skipped_duplicates = 0

    for json_path in json_files:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        image_rel = data.get("imagePath")
        if not isinstance(image_rel, str) or not image_rel.strip():
            raise ValueError(f"{json_path}: missing 'imagePath' field.")

        img_path = (json_path.parent / image_rel).resolve()
        if not img_path.is_file():
            # Fallback: look for matching stem with any valid image extension in same folder
            candidates = [
                json_path.with_suffix(ext)
                for ext in IMAGE_EXTENSIONS
                if json_path.with_suffix(ext).is_file()
            ]
            if not candidates:
                raise FileNotFoundError(f"{json_path}: referenced image not found at {img_path}")
            img_path = candidates[0]

        try:
            with Image.open(img_path) as opened:
                width, height = opened.convert("RGB").size
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError(f"Unreadable image {img_path}: {exc}") from exc

        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions for {img_path}")

        digest = _sha256(img_path)
        if digest in seen_hashes:
            skipped_duplicates += 1
            continue
        seen_hashes.add(digest)

        shapes = data.get("shapes")
        if not isinstance(shapes, list) or not shapes:
            raise ValueError(f"{json_path}: contains no polygon shapes.")

        yolo_lines: List[str] = []
        has_apple = False
        for shape in shapes:
            raw_shape_type = str(shape.get("shape_type", "")).strip().lower()
            if raw_shape_type and raw_shape_type != "polygon":
                raise ValueError(
                    f"{json_path}: unsupported Labelme shape_type '{raw_shape_type}' "
                    "(only polygon annotations are accepted; bounding boxes are never converted into masks)."
                )
            label = str(shape.get("label", "")).strip().lower().replace(" ", "_").replace("-", "_")
            if label not in name_to_id:
                raise ValueError(
                    f"{json_path}: unknown class label '{label}'. "
                    f"Expected one of: {sorted(name_to_id.keys())}"
                )
            points = shape.get("points")
            if not isinstance(points, list) or len(points) < 3:
                raise ValueError(f"{json_path}: polygon for '{label}' must have at least 3 vertices.")

            class_id = name_to_id[label]
            if class_id == 0:
                has_apple = True

            normalized_coords: List[str] = []
            for pt in points:
                if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                    raise ValueError(f"{json_path}: invalid vertex {pt!r} in '{label}'.")
                nx = max(0.0, min(1.0, float(pt[0]) / float(width)))
                ny = max(0.0, min(1.0, float(pt[1]) / float(height)))
                normalized_coords.append(f"{nx:.6f}")
                normalized_coords.append(f"{ny:.6f}")

            yolo_lines.append(f"{class_id} " + " ".join(normalized_coords))

        if not has_apple:
            raise ValueError(
                f"{json_path}: missing foreground 'apple' (class 0) polygon required for area calculation."
            )

        parsed_entries.append((img_path, yolo_lines, digest))

    train_items, val_items, test_items = _split_records(parsed_entries, seed=seed)

    if output_dir.exists():
        shutil.rmtree(output_dir)

    manifest_rows: List[Dict[str, str]] = []
    counts: Dict[str, int] = {}

    for split_name, split_entries in (("train", train_items), ("val", val_items), ("test", test_items)):
        img_out_dir = output_dir / "images" / split_name
        lbl_out_dir = output_dir / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)
        counts[split_name] = len(split_entries)

        for idx, (img_path, yolo_lines, digest) in enumerate(split_entries):
            stem = f"apple_seg_{split_name}_{idx:05d}"
            dest_img = img_out_dir / f"{stem}{img_path.suffix.lower()}"
            dest_lbl = lbl_out_dir / f"{stem}.txt"
            shutil.copy2(img_path, dest_img)
            dest_lbl.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

            manifest_rows.append(
                {
                    "image_path": str(dest_img),
                    "label_path": str(dest_lbl),
                    "split": split_name,
                    "source": source_name,
                    "license": source_license,
                    "sha256": digest,
                    "polygon_count": str(len(yolo_lines)),
                }
            )

    manifest_path = output_dir.parent / "apple_defects_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_path",
                "label_path",
                "split",
                "source",
                "license",
                "sha256",
                "polygon_count",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    class_polygon_counts: Dict[str, Dict[str, int]] = {
        split_name: {name: 0 for name in EXPECTED_NAMES.values()}
        for split_name in ("train", "val", "test")
    }
    for split_name, split_entries in (("train", train_items), ("val", val_items), ("test", test_items)):
        for _img_path, yolo_lines, _digest in split_entries:
            for line in yolo_lines:
                cls_id = int(line.split()[0])
                class_polygon_counts[split_name][EXPECTED_NAMES[cls_id]] += 1

    total_by_class = {
        name: sum(class_polygon_counts[s][name] for s in ("train", "val", "test"))
        for name in EXPECTED_NAMES.values()
    }
    missing_defect_classes = sorted(
        name for name, cnt in total_by_class.items() if name != "apple" and cnt == 0
    )

    provenance_path = output_dir.parent / "apple_defects_provenance.json"
    provenance_payload = {
        "dataset_name": "AgriGrade Apple Defect Segmentation",
        "sources": {
            source_name: {
                "name": source_name,
                "url": source_url or "local_manual_annotation",
                "license": source_license,
                "attribution": attribution or source_name,
            }
        },
        "total_images": len(manifest_rows),
        "split_counts": counts,
        "class_polygon_counts": total_by_class,
        "split_polygon_distribution": class_polygon_counts,
        "missing_defect_classes": missing_defect_classes,
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "annotation_availability": (
            "normalized YOLO polygon segmentation annotations"
            if not missing_defect_classes
            else f"partial YOLO polygon segmentation annotations (missing: {', '.join(missing_defect_classes)})"
        ),
        "seed": seed,
    }
    provenance_path.write_text(json.dumps(provenance_payload, indent=2), encoding="utf-8")

    return {
        "output_dir": str(output_dir),
        "manifest": str(manifest_path),
        "provenance": str(provenance_path),
        "counts": counts,
        "class_polygon_counts": total_by_class,
        "missing_defect_classes": missing_defect_classes,
        "skipped_duplicates": skipped_duplicates,
        "classes": EXPECTED_NAMES,
    }


def stage_labelme_to_manifest(
    input_dir: Path,
    source_name: str,
    source_url: str,
    source_license: str,
    license_url: str = "",
    attribution: str = "",
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
) -> Dict[str, Any]:
    """Convert Labelme polygon JSONs directly into Phase 3 staging + master manifest (for split_dataset.py)."""
    if not source_url.strip() or not source_license.strip():
        raise ValueError("A documented source URL and license are required before staging Labelme annotations.")
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Labelme annotation directory not found: {input_dir}")

    names = load_and_validate_yaml_config()
    name_to_id = {v.lower(): k for k, v in names.items()}
    json_files = sorted(input_dir.rglob("*.json"))
    if not json_files:
        raise ValueError(f"No Labelme .json files found under {input_dir}")

    resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
    ensure_dirs(data_dir=data_dir, manifest_dir=resolved_manifest_dir)
    staging_root = data_dir / "staging" / "defects" / source_name
    staged_labels_dir = staging_root / "labels"
    staging_root.mkdir(parents=True, exist_ok=True)
    staged_labels_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: List[Dict[str, str]] = []
    seen_hashes: set[str] = set()
    skipped_duplicates = 0
    class_counts: Dict[str, int] = {name: 0 for name in EXPECTED_NAMES.values()}

    for json_path in json_files:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        image_rel = data.get("imagePath")
        if not isinstance(image_rel, str) or not image_rel.strip():
            raise ValueError(f"{json_path}: missing 'imagePath' field.")

        img_path = (json_path.parent / image_rel).resolve()
        if not img_path.is_file():
            candidates = [
                json_path.with_suffix(ext)
                for ext in IMAGE_EXTENSIONS
                if json_path.with_suffix(ext).is_file()
            ]
            if not candidates:
                raise FileNotFoundError(f"{json_path}: referenced image not found at {img_path}")
            img_path = candidates[0]

        with Image.open(img_path) as opened:
            width, height = opened.convert("RGB").size

        digest = _sha256(img_path)
        if digest in seen_hashes:
            skipped_duplicates += 1
            continue
        seen_hashes.add(digest)

        shapes = data.get("shapes")
        if not isinstance(shapes, list) or not shapes:
            raise ValueError(f"{json_path}: contains no polygon shapes.")

        yolo_lines: List[str] = []
        present_defects: List[str] = []
        has_apple = False
        for shape in shapes:
            raw_shape_type = str(shape.get("shape_type", "")).strip().lower()
            if raw_shape_type and raw_shape_type != "polygon":
                raise ValueError(
                    f"{json_path}: unsupported Labelme shape_type '{raw_shape_type}' "
                    "(only polygon annotations are accepted; bounding boxes are never converted into masks)."
                )
            label = str(shape.get("label", "")).strip().lower().replace(" ", "_").replace("-", "_")
            if label not in name_to_id:
                raise ValueError(f"{json_path}: unknown class label '{label}'.")
            points = shape.get("points")
            if not isinstance(points, list) or len(points) < 3:
                raise ValueError(f"{json_path}: polygon for '{label}' must have at least 3 vertices.")
            class_id = name_to_id[label]
            class_counts[EXPECTED_NAMES[class_id]] += 1
            if class_id == 0:
                has_apple = True
            elif EXPECTED_NAMES[class_id] not in present_defects:
                present_defects.append(EXPECTED_NAMES[class_id])

            norm_coords: List[str] = []
            for pt in points:
                nx = max(0.0, min(1.0, float(pt[0]) / float(width)))
                ny = max(0.0, min(1.0, float(pt[1]) / float(height)))
                norm_coords.append(f"{nx:.6f}")
                norm_coords.append(f"{ny:.6f}")
            yolo_lines.append(f"{class_id} " + " ".join(norm_coords))

        if not has_apple:
            raise ValueError(f"{json_path}: missing foreground 'apple' (class 0) polygon.")

        image_id = stable_image_id(source_name, digest)
        dest_img = staging_root / f"{image_id}{img_path.suffix.lower()}"
        dest_lbl = staged_labels_dir / f"{image_id}.txt"
        if not dest_img.exists():
            shutil.copy2(img_path, dest_img)
        dest_lbl.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

        manifest_rows.append(
            {
                "image_id": image_id,
                "original_filename": img_path.name,
                "current_path": safe_relative_path(dest_img, data_dir.parent),
                "task": "defects",
                "source_dataset": source_name,
                "source_url": source_url.strip(),
                "license": source_license.strip(),
                "apple_variety": "",
                "freshness_label": "",
                "defect_labels": ";".join(present_defects),
                "annotation_status": "annotated",
                "width": str(width),
                "height": str(height),
                "file_size": str(img_path.stat().st_size),
                "sha256": digest,
                "perceptual_hash": phash_file(img_path),
                "split": "",
                "is_augmented": "false",
                "parent_image_id": "",
                "rejection_reason": "",
                "notes": f"Converted from Labelme polygon JSON ({json_path.name}).",
            }
        )

    manifest_path = resolved_manifest_dir / "apple_dataset_manifest.csv"
    append_manifest(manifest_rows, manifest_path=manifest_path)

    present_classes = [cls for cls, cnt in class_counts.items() if cnt > 0]
    upsert_source_registry(
        {
            "dataset_name": source_name,
            "task": "defects",
            "source_url": source_url.strip(),
            "license": source_license.strip(),
            "license_url": license_url.strip(),
            "download_date": date.today().isoformat(),
            "original_image_count": str(len(manifest_rows) + skipped_duplicates),
            "usable_image_count": str(len(manifest_rows)),
            "classes_available": ",".join(present_classes),
            "annotation_type": "polygon_segmentation",
            "notes": attribution.strip() or "Labelme polygon segmentation import.",
        },
        manifest_dir=resolved_manifest_dir,
    )

    missing_defect_classes = sorted(
        name for name, cnt in class_counts.items() if name != "apple" and cnt == 0
    )
    return {
        "mode": "staging",
        "source_name": source_name,
        "staging_dir": str(staging_root),
        "manifest_path": str(manifest_path),
        "annotation_type": "polygon_segmentation",
        "converted_images": len(manifest_rows),
        "skipped_duplicates": skipped_duplicates,
        "class_polygon_counts": class_counts,
        "missing_defect_classes": missing_defect_classes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Labelme polygon JSON annotations into normalized YOLO11 segmentation splits or Phase 3 staging."
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with images and Labelme .json files.")
    parser.add_argument("--mode", default="processed", choices=["processed", "staging"])
    parser.add_argument("--output-dir", type=Path, default=DATA_ROOT, help="Output YOLO dataset root (processed mode).")
    parser.add_argument("--source-name", default="manual_annotation", help="Dataset source name for manifest.")
    parser.add_argument("--license", dest="source_license", default="CC BY 4.0", help="Dataset license for manifest.")
    parser.add_argument("--url", dest="source_url", default="", help="Original dataset URL or DOI for provenance.")
    parser.add_argument("--license-url", default="", help="Optional license URL (staging mode).")
    parser.add_argument("--attribution", default="", help="Attribution statement for provenance.")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if args.mode == "staging":
        result = stage_labelme_to_manifest(
            input_dir=args.input_dir,
            source_name=args.source_name,
            source_url=args.source_url,
            source_license=args.source_license,
            license_url=args.license_url,
            attribution=args.attribution,
            data_dir=DATA_DIR,
            manifest_dir=MANIFEST_DIR,
        )
    else:
        result = convert_labelme_directory(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            source_name=args.source_name,
            source_license=args.source_license,
            source_url=args.source_url,
            attribution=args.attribution,
            seed=args.seed,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
