from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import date
import json
import math
from pathlib import Path
import random
import shutil
import sys
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.annotation_audit import append_annotation_audit_events
from training.data_utils import (
    DATA_DIR,
    DEFECT_CLASSES,
    MANIFEST_DIR,
    append_manifest,
    ensure_dirs,
    phash_file,
    read_csv,
    safe_relative_path,
    sha256_file,
    stable_image_id,
    upsert_source_registry,
    validate_image,
    write_csv,
)
from training.evaluate_defects import DATA_ROOT, EXPECTED_NAMES, load_and_validate_yaml_config

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

AMBIGUOUS_LABELS = {"ambiguous", "needs_review", "unclear", "unknown", "review"}
EXCLUSION_FIELDS = ["source_file", "image_path", "reason", "detail", "source_dataset"]
ANNOTATION_REVIEW_FIELDS = [
    "image_id",
    "source_dataset",
    "image_path",
    "annotation_file",
    "reason",
    "review_status",
]

CATEGORY_ALIASES: dict[str, str] = {
    "apple": "apple",
    "fruit": "apple",
    "whole_apple": "apple",
    "rot": "rot",
    "rotten": "rot",
    "decay": "rot",
    "mold": "mold",
    "mould": "mold",
    "moldy": "mold",
    "bruise": "bruise",
    "bruises": "bruise",
    "bruising": "bruise",
    "dark_spot": "dark_spot",
    "dark_spots": "dark_spot",
    "darkspot": "dark_spot",
    "black_spot": "dark_spot",
    "spot": "dark_spot",
    "cut": "cut",
    "cuts": "cut",
    "crack": "crack",
    "cracks": "crack",
    "cracking": "crack",
    "discoloration": "discoloration",
    "discolored": "discoloration",
    "pest_damage": "pest_damage",
    "pest": "pest_damage",
    "insect_damage": "pest_damage",
    "worm_damage": "pest_damage",
}


def _normalize_category_name(raw_name: str, name_to_id: dict[str, int]) -> tuple[str, int | None]:
    key = raw_name.strip().lower().replace("-", "_").replace(" ", "_")
    if key in AMBIGUOUS_LABELS:
        return "ambiguous", None
    canonical = CATEGORY_ALIASES.get(key, key)
    if canonical not in name_to_id:
        raise ValueError(
            f"Unknown COCO/CVAT category '{raw_name}'. "
            f"Expected one of: {sorted(name_to_id.keys())}"
        )
    return canonical, name_to_id[canonical]


def _append_annotation_review(
    review_rows: list[dict[str, str]],
    manifest_dir: Path,
) -> Path:
    review_path = manifest_dir / "annotation_review.csv"
    existing = read_csv(review_path)
    by_key = {
        (row.get("source_dataset", ""), row.get("image_path", "")): row
        for row in existing
        if row.get("image_path")
    }
    for row in review_rows:
        key = (row.get("source_dataset", ""), row.get("image_path", ""))
        prev = by_key.get(key)
        if prev and prev.get("review_status", "").strip().lower() == "resolved":
            continue
        by_key[key] = {field: str(row.get(field, "")) for field in ANNOTATION_REVIEW_FIELDS}
    write_csv(review_path, list(by_key.values()), ANNOTATION_REVIEW_FIELDS)
    return review_path


def _split_records(records: list[Any], seed: int = SEED) -> tuple[list[Any], list[Any], list[Any]]:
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


def _resolve_image_file(images_dir: Path, file_name: str) -> Path:
    direct = (images_dir / file_name).resolve()
    if direct.is_file():
        return direct
    by_basename = (images_dir / Path(file_name).name).resolve()
    if by_basename.is_file():
        return by_basename
    raise FileNotFoundError(f"COCO image '{file_name}' not found under {images_dir}")


def _parse_coco_polygons(
    coco_json: Path,
    images_dir: Path,
    source_name: str,
    minimum_size: int = 128,
    quarantine_invalid: bool = False,
) -> tuple[list[dict[str, Any]], int, list[dict[str, str]], list[dict[str, str]]]:
    if not coco_json.is_file():
        raise FileNotFoundError(f"COCO/CVAT JSON annotation file not found: {coco_json}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    names = load_and_validate_yaml_config()
    name_to_id = {v.lower(): k for k, v in names.items()}

    payload = json.loads(coco_json.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{coco_json}: expected a JSON object with images, categories, and annotations.")

    raw_categories = payload.get("categories")
    raw_images = payload.get("images")
    raw_annotations = payload.get("annotations")
    if not isinstance(raw_categories, list) or not isinstance(raw_images, list) or not isinstance(raw_annotations, list):
        raise ValueError(f"{coco_json}: missing 'images', 'categories', or 'annotations' arrays.")

    cat_id_to_target: dict[int, tuple[str, int | None]] = {}
    for cat in raw_categories:
        cat_id = int(cat["id"])
        cat_name = str(cat.get("name", ""))
        cat_id_to_target[cat_id] = _normalize_category_name(cat_name, name_to_id)

    anns_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in raw_annotations:
        anns_by_image[int(ann["image_id"])].append(ann)

    parsed_records: list[dict[str, Any]] = []
    exclusions: list[dict[str, str]] = []
    ambiguous_queue: list[dict[str, str]] = []
    seen_hashes: set[str] = set()
    skipped_duplicates = 0

    def _record_exclusion(img_ref: str, reason: str, detail: str) -> None:
        exclusions.append(
            {
                "source_file": str(coco_json),
                "image_path": img_ref,
                "reason": reason,
                "detail": detail,
                "source_dataset": source_name,
            }
        )

    for img_entry in raw_images:
        img_id_num = int(img_entry["id"])
        file_name = str(img_entry.get("file_name", "")).strip()
        if not file_name:
            msg = f"{coco_json}: image entry {img_id_num} missing 'file_name'."
            if quarantine_invalid:
                _record_exclusion("", "missing_file_name", msg)
                continue
            raise ValueError(msg)

        try:
            img_path = _resolve_image_file(images_dir, file_name)
        except FileNotFoundError as exc:
            if quarantine_invalid:
                _record_exclusion(file_name, "missing_image", str(exc))
                continue
            raise

        validation = validate_image(img_path, minimum_size=minimum_size)
        if not validation.valid:
            msg = f"Invalid image '{img_path}': {validation.reason}"
            if quarantine_invalid:
                _record_exclusion(str(img_path), validation.reason, msg)
                continue
            raise ValueError(msg)

        digest = sha256_file(img_path)
        if digest in seen_hashes:
            skipped_duplicates += 1
            _record_exclusion(str(img_path), "exact_duplicate", f"sha256={digest}")
            continue
        seen_hashes.add(digest)

        img_anns = anns_by_image.get(img_id_num, [])
        if not img_anns:
            msg = f"{coco_json}: image '{file_name}' has no annotations."
            if quarantine_invalid:
                _record_exclusion(str(img_path), "empty_annotations", msg)
                continue
            raise ValueError(msg)

        yolo_lines: list[str] = []
        present_defects: list[str] = []
        has_apple = False
        is_ambiguous = False
        invalid_reason = ""
        invalid_detail = ""

        for ann in img_anns:
            cat_id = int(ann["category_id"])
            if cat_id not in cat_id_to_target:
                invalid_reason = "unknown_category"
                invalid_detail = f"{coco_json}: annotation {ann.get('id')} references unknown category_id {cat_id}."
                break
            canonical_name, target_class_id = cat_id_to_target[cat_id]
            attrs = ann.get("attributes") if isinstance(ann.get("attributes"), dict) else {}
            ambig_flag = str(attrs.get("ambiguous", "")).strip().lower() in {"true", "1", "yes"}
            if canonical_name == "ambiguous" or target_class_id is None or ambig_flag:
                is_ambiguous = True
                continue

            seg = ann.get("segmentation")
            # Anti-fabrication guard: reject bbox-only or RLE-only entries that lack polygon vertex lists.
            if not isinstance(seg, list) or not seg:
                invalid_reason = "bbox_or_rle_not_polygon"
                invalid_detail = (
                    f"{coco_json}: annotation {ann.get('id')} for '{file_name}' has no polygon segmentation "
                    "(bounding boxes and RLE masks cannot be converted into synthetic polygon annotations)."
                )
                break

            for poly in seg:
                if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2 != 0:
                    invalid_reason = "invalid_polygon_vertices"
                    invalid_detail = (
                        f"{coco_json}: annotation {ann.get('id')} for '{file_name}' has an invalid polygon "
                        f"(expected >= 6 even x/y pixel coordinates, got {len(poly) if isinstance(poly, list) else type(poly).__name__})."
                    )
                    break
                norm_coords: list[str] = []
                for idx in range(0, len(poly), 2):
                    px = float(poly[idx])
                    py = float(poly[idx + 1])
                    if not (math.isfinite(px) and math.isfinite(py)):
                        invalid_reason = "non_finite_coordinate"
                        invalid_detail = f"{coco_json}: non-finite polygon coordinate in '{file_name}'."
                        break
                    nx = max(0.0, min(1.0, px / float(validation.width)))
                    ny = max(0.0, min(1.0, py / float(validation.height)))
                    norm_coords.append(f"{nx:.6f}")
                    norm_coords.append(f"{ny:.6f}")
                if invalid_reason:
                    break

                yolo_lines.append(f"{target_class_id} " + " ".join(norm_coords))
                if target_class_id == 0:
                    has_apple = True
                elif canonical_name not in present_defects:
                    present_defects.append(canonical_name)
            if invalid_reason:
                break

        if invalid_reason:
            if quarantine_invalid:
                _record_exclusion(str(img_path), invalid_reason, invalid_detail)
                continue
            raise ValueError(invalid_detail)

        if is_ambiguous:
            ambiguous_queue.append(
                {
                    "image_id": stable_image_id(source_name, digest),
                    "source_dataset": source_name,
                    "image_path": str(img_path),
                    "annotation_file": str(coco_json),
                    "reason": "flagged_ambiguous_in_cvat_coco",
                    "review_status": "pending",
                }
            )
            _record_exclusion(str(img_path), "ambiguous_flagged_for_review", "Routed to annotation_review.csv")
            continue

        if not has_apple:
            msg = f"{coco_json}: image '{file_name}' is missing the required foreground 'apple' (class 0) polygon."
            if quarantine_invalid:
                _record_exclusion(str(img_path), "missing_apple_polygon", msg)
                continue
            raise ValueError(msg)

        parsed_records.append(
            {
                "image_path": img_path,
                "yolo_lines": yolo_lines,
                "defect_labels": present_defects,
                "sha256": digest,
                "width": validation.width,
                "height": validation.height,
                "file_size": validation.file_size,
            }
        )

    if not parsed_records and not quarantine_invalid:
        raise ValueError(f"{coco_json}: no valid annotated images found.")
    return parsed_records, skipped_duplicates, exclusions, ambiguous_queue


def convert_coco_to_yolo_seg(
    coco_json: Path,
    images_dir: Path,
    source_name: str,
    source_url: str,
    source_license: str,
    license_url: str = "",
    attribution: str = "",
    mode: str = "staging",
    output_dir: Path = DATA_ROOT,
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
    minimum_size: int = 128,
    seed: int = SEED,
    quarantine_invalid: bool = False,
) -> dict[str, Any]:
    """Convert CVAT/COCO 1.0 polygon JSON exports to Phase 3 staging or processed YOLO11-seg splits."""
    if mode not in {"staging", "processed"}:
        raise ValueError(f"Unsupported mode '{mode}'; expected 'staging' or 'processed'.")
    if not source_url.strip() or not source_license.strip():
        raise ValueError("A documented source URL and license are required before converting annotations.")

    records, skipped_duplicates, exclusions, ambiguous_queue = _parse_coco_polygons(
        coco_json=coco_json,
        images_dir=images_dir,
        source_name=source_name,
        minimum_size=minimum_size,
        quarantine_invalid=quarantine_invalid,
    )

    class_counts: dict[str, int] = {name: 0 for name in DEFECT_CLASSES}
    for rec in records:
        for line in rec["yolo_lines"]:
            cls_id = int(line.split()[0])
            class_counts[DEFECT_CLASSES[cls_id]] += 1
    missing_defect_classes = sorted(
        name for name, cnt in class_counts.items() if name != "apple" and cnt == 0
    )

    if mode == "staging":
        resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
        ensure_dirs(data_dir=data_dir, manifest_dir=resolved_manifest_dir)
        staging_root = data_dir / "staging" / "defects" / source_name
        staged_labels_dir = staging_root / "labels"
        staging_root.mkdir(parents=True, exist_ok=True)
        staged_labels_dir.mkdir(parents=True, exist_ok=True)

        manifest_rows: list[dict[str, str]] = []
        for rec in records:
            img_path: Path = rec["image_path"]
            exact = rec["sha256"]
            image_id = stable_image_id(source_name, exact)
            dest_img = staging_root / f"{image_id}{img_path.suffix.lower()}"
            dest_lbl = staged_labels_dir / f"{image_id}.txt"
            if not dest_img.exists():
                shutil.copy2(img_path, dest_img)
            dest_lbl.write_text("\n".join(rec["yolo_lines"]) + "\n", encoding="utf-8")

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
                    "defect_labels": ";".join(rec["defect_labels"]),
                    "annotation_status": "annotated",
                    "width": str(rec["width"]),
                    "height": str(rec["height"]),
                    "file_size": str(rec["file_size"]),
                    "sha256": exact,
                    "perceptual_hash": phash_file(img_path),
                    "split": "",
                    "is_augmented": "false",
                    "parent_image_id": "",
                    "rejection_reason": "",
                    "notes": f"Converted from CVAT/COCO polygon JSON ({coco_json.name}).",
                }
            )

        manifest_path = resolved_manifest_dir / "apple_dataset_manifest.csv"
        append_manifest(manifest_rows, manifest_path=manifest_path)

        exclusions_path = resolved_manifest_dir / f"annotation_exclusions_{source_name}.csv"
        write_csv(exclusions_path, exclusions, EXCLUSION_FIELDS)
        review_path = _append_annotation_review(ambiguous_queue, resolved_manifest_dir)

        audit_events: list[dict[str, str]] = [
            {
                "image_id": row["image_id"],
                "source_dataset": source_name,
                "status": "accepted",
                "reason": "valid_cvat_coco_polygons",
                "artifact_path": row["current_path"],
            }
            for row in manifest_rows
        ]
        for excl in exclusions:
            audit_events.append(
                {
                    "image_id": "",
                    "source_dataset": source_name,
                    "status": "ambiguous_review" if excl["reason"] == "ambiguous_flagged_for_review" else "quarantined",
                    "reason": excl["reason"],
                    "artifact_path": excl["image_path"],
                }
            )
        audit_trail_path = append_annotation_audit_events(audit_events, manifest_dir=resolved_manifest_dir)

        present_classes = [cls for cls, cnt in class_counts.items() if cnt > 0]
        upsert_source_registry(
            {
                "dataset_name": source_name,
                "task": "defects",
                "source_url": source_url.strip(),
                "license": source_license.strip(),
                "license_url": license_url.strip(),
                "download_date": date.today().isoformat(),
                "original_image_count": str(len(records) + len(exclusions)),
                "usable_image_count": str(len(records)),
                "classes_available": ",".join(present_classes),
                "annotation_type": "polygon_segmentation",
                "notes": attribution.strip() or f"CVAT/COCO polygon segmentation import from {coco_json.name}.",
            },
            manifest_dir=resolved_manifest_dir,
        )

        return {
            "mode": "staging",
            "source_name": source_name,
            "staging_dir": str(staging_root),
            "manifest_path": str(manifest_path),
            "exclusions_report": str(exclusions_path),
            "annotation_review_queue": str(review_path),
            "audit_trail_path": str(audit_trail_path),
            "annotation_type": "polygon_segmentation",
            "converted_images": len(records),
            "excluded_count": len(exclusions),
            "ambiguous_flagged_count": len(ambiguous_queue),
            "skipped_duplicates": skipped_duplicates,
            "class_polygon_counts": class_counts,
            "missing_defect_classes": missing_defect_classes,
        }

    # mode == "processed": direct train/val/test YOLO segmentation output
    train_items, val_items, test_items = _split_records(records, seed=seed)
    if output_dir.exists():
        shutil.rmtree(output_dir)

    proc_manifest_rows: list[dict[str, str]] = []
    split_counts: dict[str, int] = {}
    split_poly_counts: dict[str, dict[str, int]] = {
        s: {name: 0 for name in EXPECTED_NAMES.values()} for s in ("train", "val", "test")
    }

    for split_name, split_entries in (("train", train_items), ("val", val_items), ("test", test_items)):
        img_out = output_dir / "images" / split_name
        lbl_out = output_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        split_counts[split_name] = len(split_entries)

        for idx, rec in enumerate(split_entries):
            img_path = rec["image_path"]
            stem = f"apple_coco_{split_name}_{idx:05d}"
            dest_img = img_out / f"{stem}{img_path.suffix.lower()}"
            dest_lbl = lbl_out / f"{stem}.txt"
            shutil.copy2(img_path, dest_img)
            dest_lbl.write_text("\n".join(rec["yolo_lines"]) + "\n", encoding="utf-8")

            for line in rec["yolo_lines"]:
                cls_id = int(line.split()[0])
                split_poly_counts[split_name][EXPECTED_NAMES[cls_id]] += 1

            proc_manifest_rows.append(
                {
                    "image_path": str(dest_img),
                    "label_path": str(dest_lbl),
                    "split": split_name,
                    "source": source_name,
                    "license": source_license.strip(),
                    "sha256": rec["sha256"],
                    "polygon_count": str(len(rec["yolo_lines"])),
                }
            )

    manifest_path = output_dir.parent / "apple_defects_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_path", "label_path", "split", "source", "license", "sha256", "polygon_count"],
        )
        writer.writeheader()
        writer.writerows(proc_manifest_rows)

    provenance_path = output_dir.parent / "apple_defects_provenance.json"
    provenance_payload = {
        "dataset_name": "AgriGrade Apple Defect Segmentation",
        "annotation_type": "polygon_segmentation",
        "sources": {
            source_name: {
                "name": source_name,
                "url": source_url.strip(),
                "license": source_license.strip(),
                "attribution": attribution.strip() or source_name,
            }
        },
        "total_images": len(proc_manifest_rows),
        "split_counts": split_counts,
        "class_polygon_counts": class_counts,
        "split_polygon_distribution": split_poly_counts,
        "missing_defect_classes": missing_defect_classes,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "seed": seed,
    }
    provenance_path.write_text(json.dumps(provenance_payload, indent=2), encoding="utf-8")

    return {
        "mode": "processed",
        "output_dir": str(output_dir),
        "manifest": str(manifest_path),
        "provenance": str(provenance_path),
        "counts": split_counts,
        "class_polygon_counts": class_counts,
        "missing_defect_classes": missing_defect_classes,
        "skipped_duplicates": skipped_duplicates,
        "classes": EXPECTED_NAMES,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert CVAT / COCO 1.0 polygon JSON annotations to YOLO11 segmentation format."
    )
    parser.add_argument("--coco-json", type=Path, required=True, help="Path to CVAT/COCO instances JSON file.")
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory containing referenced images.")
    parser.add_argument("--source-name", required=True, help="Registered dataset slug.")
    parser.add_argument("--source-url", required=True, help="Verifiable dataset URL, DOI, or 'local_capture'.")
    parser.add_argument("--license", dest="source_license", required=True, help="SPDX license or 'user-owned'.")
    parser.add_argument("--license-url", default="")
    parser.add_argument("--attribution", default="")
    parser.add_argument("--mode", default="staging", choices=["staging", "processed"])
    parser.add_argument("--output-dir", type=Path, default=DATA_ROOT)
    parser.add_argument("--minimum-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--quarantine-invalid",
        action="store_true",
        help="Log invalid/bbox-only/missing-apple records to annotation_exclusions_<source>.csv instead of aborting.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = convert_coco_to_yolo_seg(
        coco_json=args.coco_json,
        images_dir=args.images_dir,
        source_name=args.source_name,
        source_url=args.source_url,
        source_license=args.source_license,
        license_url=args.license_url,
        attribution=args.attribution,
        mode=args.mode,
        output_dir=args.output_dir,
        data_dir=DATA_DIR,
        manifest_dir=MANIFEST_DIR,
        minimum_size=args.minimum_size,
        seed=args.seed,
        quarantine_invalid=args.quarantine_invalid,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
