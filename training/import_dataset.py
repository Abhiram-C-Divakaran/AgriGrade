from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import shutil
import sys
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.data_utils import (
    DATA_DIR,
    MANIFEST_DIR,
    append_manifest,
    ensure_dirs,
    iter_candidate_files,
    phash_file,
    safe_relative_path,
    sha256_file,
    stable_image_id,
    upsert_source_registry,
    validate_image,
    write_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import a licensed Apple dataset into AgriGrade staging.")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--task", required=True, choices=["freshness", "defects"])
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--license", required=True)
    parser.add_argument("--license-url", default="")
    parser.add_argument("--classes", default="")
    parser.add_argument(
        "--annotation-type",
        default="",
        choices=["", "classification_only", "bbox_only", "polygon_segmentation", "unlabeled_raw"],
        help="Explicitly record whether source provides classification_only, bbox_only, polygon_segmentation, or unlabeled_raw data.",
    )
    parser.add_argument("--notes", default="")
    parser.add_argument("--split", default="", choices=["", "train", "val", "test"])
    parser.add_argument("--minimum-size", type=int, default=128)
    return parser.parse_args()


def import_external_dataset(
    source: Path,
    name: str,
    task: str,
    source_url: str,
    license_name: str,
    license_url: str = "",
    classes: str = "",
    notes: str = "",
    split: str = "",
    minimum_size: int = 128,
    annotation_type: str = "",
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
) -> dict[str, Any]:
    resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
    ensure_dirs(data_dir=data_dir, manifest_dir=resolved_manifest_dir)

    if not source.exists():
        raise FileNotFoundError(source)
    if not license_name.strip() or not source_url.strip():
        raise ValueError("A documented source URL and license are required before importing data.")

    staging_root = data_dir / "staging" / task / name
    staging_root.mkdir(parents=True, exist_ok=True)
    rejected_root = data_dir / "rejected" / name
    rejected_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    rejection_rows: list[dict[str, str]] = []
    discovered = 0
    usable = 0
    staged_polygon_labels = 0
    non_segmentation_source = annotation_type in {"classification_only", "bbox_only"}

    for path in iter_candidate_files(source):
        discovered += 1
        validation = validate_image(path, minimum_size=minimum_size)
        if not validation.valid:
            rejection_rows.append(
                {
                    "path": str(path),
                    "reason": validation.reason,
                    "source_dataset": name,
                }
            )
            try:
                target_rej = rejected_root / path.name
                if target_rej.exists():
                    target_rej = rejected_root / f"{discovered:06d}_{path.name}"
                shutil.copy2(path, target_rej)
            except Exception:
                pass
            continue

        exact = sha256_file(path)
        visual = phash_file(path)
        image_id = stable_image_id(name, exact)
        suffix = path.suffix.lower()
        destination = staging_root / f"{image_id}{suffix}"
        if not destination.exists():
            shutil.copy2(path, destination)

        freshness_label = ""
        defect_labels = ""
        annotation_status = "unlabeled"
        if task == "freshness":
            parent_label = path.parent.name.lower().strip().replace(" ", "_")
            freshness_label = parent_label
            annotation_status = "needs_review"
        elif task == "defects":
            # Anti-fabrication guard: never stage classification-only or bbox-only files as polygon masks.
            if not non_segmentation_source:
                label_candidates = [
                    path.with_suffix(".txt"),
                    path.parent / "labels" / f"{path.stem}.txt",
                    path.parent.parent / "labels" / f"{path.stem}.txt",
                ]
                matched_label = next((c for c in label_candidates if c.is_file()), None)
                if matched_label is not None:
                    staged_labels_dir = staging_root / "labels"
                    staged_labels_dir.mkdir(parents=True, exist_ok=True)
                    staged_lbl = staged_labels_dir / f"{image_id}.txt"
                    if not staged_lbl.exists():
                        shutil.copy2(matched_label, staged_lbl)
                    annotation_status = "annotated"
                    staged_polygon_labels += 1

        row_notes = notes
        if task == "defects" and non_segmentation_source:
            guard_note = (
                f"Imported as raw RGB pool ({annotation_type}); requires manual polygon annotation in Labelme/CVAT."
            )
            row_notes = f"{notes} | {guard_note}".strip(" |")

        rows.append(
            {
                "image_id": image_id,
                "original_filename": path.name,
                "current_path": safe_relative_path(destination, data_dir.parent),
                "task": task,
                "source_dataset": name,
                "source_url": source_url.strip(),
                "license": license_name.strip(),
                "apple_variety": "",
                "freshness_label": freshness_label,
                "defect_labels": defect_labels,
                "annotation_status": annotation_status,
                "width": str(validation.width),
                "height": str(validation.height),
                "file_size": str(validation.file_size),
                "sha256": exact,
                "perceptual_hash": visual,
                "split": split,
                "is_augmented": "false",
                "parent_image_id": "",
                "rejection_reason": "",
                "notes": row_notes,
            }
        )
        usable += 1

    manifest_path = resolved_manifest_dir / "apple_dataset_manifest.csv"
    append_manifest(rows, manifest_path=manifest_path)

    rejections_report = resolved_manifest_dir / f"rejections_{name}.csv"
    write_csv(rejections_report, rejection_rows, ["path", "reason", "source_dataset"])

    resolved_annotation_type = annotation_type.strip()
    if not resolved_annotation_type:
        if task == "freshness":
            resolved_annotation_type = "classification_only"
        elif staged_polygon_labels > 0:
            resolved_annotation_type = "polygon_segmentation"
        else:
            resolved_annotation_type = "unlabeled_raw"

    upsert_source_registry(
        {
            "dataset_name": name,
            "task": task,
            "source_url": source_url.strip(),
            "license": license_name.strip(),
            "license_url": license_url.strip(),
            "download_date": date.today().isoformat(),
            "original_image_count": str(discovered),
            "usable_image_count": str(usable),
            "classes_available": classes,
            "annotation_type": resolved_annotation_type,
            "notes": notes,
        },
        manifest_dir=resolved_manifest_dir,
    )

    return {
        "dataset_name": name,
        "task": task,
        "annotation_type": resolved_annotation_type,
        "discovered": discovered,
        "usable": usable,
        "staged_polygon_labels": staged_polygon_labels,
        "rejected": discovered - usable,
        "staging_path": str(staging_root),
        "rejections_report": str(rejections_report),
        "manifest_path": str(manifest_path),
    }


def main() -> None:
    args = parse_args()
    summary = import_external_dataset(
        source=args.source,
        name=args.name,
        task=args.task,
        source_url=args.source_url,
        license_name=args.license,
        license_url=args.license_url,
        classes=args.classes,
        notes=args.notes,
        split=args.split,
        minimum_size=args.minimum_size,
        annotation_type=args.annotation_type,
        data_dir=DATA_DIR,
        manifest_dir=MANIFEST_DIR,
    )
    print(f"Imported dataset: {summary['dataset_name']}")
    print(f"Discovered images: {summary['discovered']}")
    print(f"Usable images: {summary['usable']}")
    print(f"Rejected images: {summary['rejected']}")
    print(f"Staging path: {summary['staging_path']}")
    print(f"Rejections report: {summary['rejections_report']}")


if __name__ == "__main__":
    main()
