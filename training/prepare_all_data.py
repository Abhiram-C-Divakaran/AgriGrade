from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.data_utils import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DEFECT_CLASSES,
    FRESHNESS_CLASSES,
    MANIFEST_DIR,
    MASTER_FIELDS,
    ensure_dirs,
    iter_images,
    read_csv,
    read_manifest,
    write_json,
)
from training.dataset_report import generate_dataset_report
from training.deduplicate import run_deduplication
from training.normalize_labels import normalize_freshness_labels
from training.split_dataset import DEFAULT_SEED, split_staged_datasets
from training.validate_annotations import DEFAULT_YAML_CONFIG, validate_yolo_annotations
from training.validate_freshness_dataset import validate_processed_freshness_dataset
from training.validate_images import validate_image_directories

VALID_MANIFEST_SPLITS = {"", "train", "val", "test", "real_world_test"}

DEFAULT_FRESHNESS_MIN_PER_CLASS = 1000
DEFAULT_APPLE_MASK_MIN = 3000
DEFAULT_DEFECT_MINIMUMS: dict[str, int] = {
    "rot": 1000,
    "bruise": 700,
    "dark_spot": 700,
    "discoloration": 500,
    "mold": 300,
    "cut": 300,
    "crack": 300,
    "pest_damage": 200,
}
DEFAULT_REAL_WORLD_MIN = 200


def discover_registered_datasets(
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
) -> dict[str, Any]:
    """Step 1: Discover registered sources, staging folders, and provenance gaps."""
    resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
    sources = read_csv(resolved_manifest_dir / "dataset_sources.csv")
    manifest = read_manifest(resolved_manifest_dir / "apple_dataset_manifest.csv")

    registered: list[str] = []
    undocumented: list[str] = []
    for row in sources:
        ds_name = row.get("dataset_name", "").strip()
        if not ds_name:
            continue
        if row.get("license", "").strip() and row.get("source_url", "").strip():
            registered.append(ds_name)
        else:
            undocumented.append(ds_name)

    registered_set = set(registered)
    manifest_sources = sorted(
        {row.get("source_dataset", "").strip() for row in manifest if row.get("source_dataset", "").strip()}
    )
    unregistered_manifest_sources = sorted(set(manifest_sources) - registered_set)

    staging_folders: list[str] = []
    unregistered_staging_folders: list[str] = []
    for task_name in ("freshness", "defects"):
        task_dir = data_dir / "staging" / task_name
        if not task_dir.is_dir():
            continue
        for child in sorted(task_dir.iterdir()):
            if child.is_dir():
                staging_folders.append(f"{task_name}/{child.name}")
                if child.name not in registered_set:
                    unregistered_staging_folders.append(f"{task_name}/{child.name}")

    return {
        "registered_sources": sorted(registered_set),
        "undocumented_sources": sorted(undocumented),
        "manifest_sources": manifest_sources,
        "unregistered_manifest_sources": unregistered_manifest_sources,
        "staging_folders": staging_folders,
        "unregistered_staging_folders": unregistered_staging_folders,
    }


def audit_manifest_integrity(manifest_path: Path) -> dict[str, Any]:
    """Validate master manifest CSV schema, unique image_ids, provenance fields, and split values."""
    missing_columns: list[str] = []
    if manifest_path.is_file():
        with manifest_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, [])
        if header:
            missing_columns = [col for col in MASTER_FIELDS if col not in header]

    rows = read_manifest(manifest_path)
    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    missing_image_id_rows = 0
    missing_provenance_rows = 0
    invalid_split_rows: list[str] = []

    for row in rows:
        img_id = row.get("image_id", "").strip()
        if not img_id:
            missing_image_id_rows += 1
        elif img_id in seen_ids:
            duplicate_ids.append(img_id)
        else:
            seen_ids.add(img_id)

        if (
            not row.get("source_dataset", "").strip()
            or not row.get("source_url", "").strip()
            or not row.get("license", "").strip()
        ):
            missing_provenance_rows += 1

        split_val = row.get("split", "").strip().lower()
        if split_val not in VALID_MANIFEST_SPLITS:
            invalid_split_rows.append(f"{img_id or 'unknown'}={split_val}")

    return {
        "missing_columns": missing_columns,
        "missing_image_id_rows": missing_image_id_rows,
        "duplicate_image_ids": sorted(set(duplicate_ids)),
        "missing_provenance_rows": missing_provenance_rows,
        "invalid_split_rows": invalid_split_rows,
    }


def _count_unique_freshness_originals(manifest: list[dict[str, str]]) -> Counter:
    """Count unique, non-augmented, non-rejected original images per canonical freshness class."""
    seen_keys_per_class: dict[str, set[str]] = {cls: set() for cls in FRESHNESS_CLASSES}
    for row in manifest:
        if row.get("task", "").strip().lower() != "freshness":
            continue
        if row.get("rejection_reason", "").strip():
            continue
        if row.get("is_augmented", "").strip().lower() == "true":
            continue
        label = row.get("freshness_label", "").strip().lower()
        if label not in seen_keys_per_class:
            continue
        dedup_key = row.get("sha256", "").strip() or row.get("image_id", "").strip()
        if dedup_key:
            seen_keys_per_class[label].add(dedup_key)
    return Counter({cls: len(keys) for cls, keys in seen_keys_per_class.items()})


def evaluate_dataset_readiness(
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    yaml_config: Path = DEFAULT_YAML_CONFIG,
    freshness_min_per_class: int = DEFAULT_FRESHNESS_MIN_PER_CLASS,
    apple_mask_min: int = DEFAULT_APPLE_MASK_MIN,
    defect_minimums: dict[str, int] | None = None,
    real_world_min: int = DEFAULT_REAL_WORLD_MIN,
    auto_split: bool = True,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute the 8-step dataset readiness workflow and emit a conservative Go/No-Go verdict."""
    resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
    ensure_dirs(data_dir=data_dir, manifest_dir=resolved_manifest_dir, artifacts_dir=artifacts_dir)
    min_defects = dict(DEFAULT_DEFECT_MINIMUMS if defect_minimums is None else defect_minimums)

    blockers: list[str] = []

    # Step 1: Discover registered datasets & validate directory/manifest structure
    required_dirs = [
        data_dir / "raw" / "freshness",
        data_dir / "raw" / "defects",
        data_dir / "staging",
        data_dir / "processed",
        data_dir / "real_world_test",
        data_dir / "rejected",
        resolved_manifest_dir,
    ]
    missing_dirs = [str(d) for d in required_dirs if not d.is_dir()]
    if missing_dirs:
        blockers.append("Missing dataset directories: " + ", ".join(missing_dirs))

    manifest_file = resolved_manifest_dir / "apple_dataset_manifest.csv"
    initial_missing_columns = audit_manifest_integrity(manifest_file)["missing_columns"]

    discovery = discover_registered_datasets(data_dir=data_dir, manifest_dir=resolved_manifest_dir)
    if discovery["undocumented_sources"]:
        blockers.append(
            "Dataset sources missing license/source_url metadata in dataset_sources.csv: "
            + ", ".join(discovery["undocumented_sources"])
        )
    if discovery["unregistered_manifest_sources"]:
        blockers.append(
            "Manifest references sources not registered in dataset_sources.csv: "
            + ", ".join(discovery["unregistered_manifest_sources"])
        )
    if discovery["unregistered_staging_folders"]:
        blockers.append(
            "Unregistered staging folders found (import with import_dataset.py or import_custom_images.py): "
            + ", ".join(discovery["unregistered_staging_folders"])
        )

    # Step 2: Validate image files across staging and real_world_test (combined reports, zero clobbering)
    staging_dir = data_dir / "staging"
    real_world_dir = data_dir / "real_world_test"
    combined_validation = validate_image_directories(
        sources=[staging_dir, real_world_dir],
        data_dir=data_dir,
        manifest_dir=resolved_manifest_dir,
    )
    staging_validation = combined_validation["per_source"][str(staging_dir)]
    real_world_validation = combined_validation["per_source"][str(real_world_dir)]
    if staging_validation["invalid"] > 0:
        blockers.append(
            f"Image validation found {staging_validation['invalid']} invalid or corrupted image(s) in staging "
            f"(see {combined_validation['rejection_report']})."
        )
    if real_world_validation["invalid"] > 0:
        blockers.append(
            f"Real-world test folder contains {real_world_validation['invalid']} invalid or corrupted image(s) "
            f"(see {combined_validation['rejection_report']})."
        )

    # Step 3: Detect exact & near duplicates before splitting
    dedup_summary = run_deduplication(
        data_dir=data_dir,
        manifest_dir=resolved_manifest_dir,
    )

    # Step 4: Validate & normalize freshness and defect labels
    label_summary = normalize_freshness_labels(
        data_dir=data_dir,
        manifest_dir=resolved_manifest_dir,
        artifacts_dir=artifacts_dir,
    )
    if label_summary["needs_review_count"] > 0:
        blockers.append(
            f"{label_summary['needs_review_count']} freshness labels still need manual review "
            f"(resolve data/manifests/label_review.csv and re-run normalize_labels.py)."
        )
    if label_summary["invalid_defect_label_count"] > 0:
        blockers.append(
            f"Found {label_summary['invalid_defect_label_count']} manifest row(s) with invalid defect category labels "
            f"(see {label_summary['report_path']})."
        )
    if label_summary["inconsistent_label_count"] > 0:
        blockers.append(
            f"Detected {label_summary['inconsistent_label_count']} exact-duplicate image group(s) with conflicting freshness labels."
        )

    # Step 5: Generate reproducible leakage-free train/val/test splits when manifest has eligible unsplit rows
    split_summary: dict[str, Any] | None = None
    manifest_file = resolved_manifest_dir / "apple_dataset_manifest.csv"
    manifest_pre_split = read_manifest(manifest_file)
    already_split_shas = {
        row.get("sha256", "").strip()
        for row in manifest_pre_split
        if row.get("sha256", "").strip() and row.get("split", "").strip()
    }
    has_unsplit_staged = any(
        row.get("task") in {"freshness", "defects"}
        and not row.get("split", "").strip()
        and not row.get("rejection_reason", "").strip()
        and (
            row.get("task") == "defects"
            or (
                row.get("freshness_label", "").strip().lower() in FRESHNESS_CLASSES
                and row.get("annotation_status", "").strip().lower() not in {"needs_review", "unlabeled"}
            )
        )
        and (not row.get("sha256", "").strip() or row.get("sha256", "").strip() not in already_split_shas)
        for row in manifest_pre_split
    )
    if auto_split and has_unsplit_staged:
        split_summary = split_staged_datasets(
            task="all",
            seed=seed,
            data_dir=data_dir,
            manifest_dir=resolved_manifest_dir,
        )
        # Re-run deduplication after splitting to verify zero post-split leakage
        dedup_summary = run_deduplication(
            data_dir=data_dir,
            manifest_dir=resolved_manifest_dir,
        )

    version_file = resolved_manifest_dir / "dataset_version.json"
    if not version_file.is_file():
        blockers.append(f"Missing dataset version metadata file: {version_file}")
    else:
        try:
            parsed_version = json.loads(version_file.read_text(encoding="utf-8"))
            if not isinstance(parsed_version, dict):
                blockers.append(f"Invalid dataset version metadata JSON object: {version_file}")
        except (OSError, json.JSONDecodeError):
            blockers.append(f"Corrupted dataset version metadata JSON: {version_file}")

    manifest_audit = audit_manifest_integrity(manifest_file)
    if initial_missing_columns:
        manifest_audit["missing_columns"] = sorted(
            set(initial_missing_columns) | set(manifest_audit["missing_columns"])
        )
    if manifest_audit["missing_columns"]:
        blockers.append(
            "Master manifest is missing required column(s): " + ", ".join(manifest_audit["missing_columns"])
        )
    if manifest_audit["missing_image_id_rows"] > 0:
        blockers.append(
            f"Master manifest contains {manifest_audit['missing_image_id_rows']} row(s) with blank image_id."
        )
    if manifest_audit["duplicate_image_ids"]:
        blockers.append(
            f"Master manifest contains {len(manifest_audit['duplicate_image_ids'])} duplicate image_id(s)."
        )
    if manifest_audit["missing_provenance_rows"] > 0:
        blockers.append(
            f"Master manifest contains {manifest_audit['missing_provenance_rows']} row(s) missing source_dataset, source_url, or license metadata."
        )
    if manifest_audit["invalid_split_rows"]:
        blockers.append(
            "Master manifest contains invalid split assignment(s): "
            + ", ".join(manifest_audit["invalid_split_rows"][:5])
        )

    if dedup_summary["pending_exact_duplicates"] > 0:
        blockers.append(
            f"{dedup_summary['pending_exact_duplicates']} exact-duplicate record(s) still require review "
            "(review data/manifests/duplicates.csv and mark resolved or remove duplicates)."
        )
    if dedup_summary["pending_near_duplicates"] > 0:
        blockers.append(
            f"{dedup_summary['pending_near_duplicates']} near-duplicate pairs still require manual review "
            "(review data/manifests/near_duplicates.csv and mark resolved)."
        )
    if dedup_summary["cross_split_leakage"] > 0:
        blockers.append(
            f"Detected {dedup_summary['cross_split_leakage']} cross-split or real-world-test leakage record(s) "
            "(see data/manifests/cross_split_leakage.csv)."
        )

    # Step 6: Validate YOLO segmentation annotations & human annotation review queue
    ann_summary = validate_yolo_annotations(
        dataset_root=data_dir / "processed" / "apple_defects",
        yaml_config=yaml_config,
        artifacts_dir=artifacts_dir,
    )
    if not ann_summary["valid"]:
        blockers.append(
            f"YOLO segmentation annotation validation failed with {ann_summary['critical_error_count']} critical error(s) "
            f"(see {ann_summary['report_csv']})."
        )

    annotation_review_rows = read_csv(resolved_manifest_dir / "annotation_review.csv")
    pending_annotation_review = sum(
        1 for row in annotation_review_rows if row.get("review_status", "").strip().lower() != "resolved"
    )
    if pending_annotation_review > 0:
        blockers.append(
            f"{pending_annotation_review} ambiguous defect annotation image(s) still require human review "
            "(resolve data/manifests/annotation_review.csv and re-import corrected polygons)."
        )

    excluded_annotations_count = sum(
        len(read_csv(path)) for path in sorted(resolved_manifest_dir.glob("annotation_exclusions_*.csv"))
    )

    # Step 7: Audit manifest counts, splits, and real-world held-out set
    manifest = read_manifest(manifest_file)
    if not manifest:
        blockers.append(
            "No real images have been imported into the master manifest "
            "(run training/import_dataset.py and training/import_custom_images.py)."
        )

    freshness = _count_unique_freshness_originals(manifest)
    for cls in FRESHNESS_CLASSES:
        if freshness.get(cls, 0) < freshness_min_per_class:
            blockers.append(
                f"Freshness class {cls} has {freshness.get(cls, 0)} unique original images; "
                f"target is at least {freshness_min_per_class} originals."
            )

    defect_instances = ann_summary["class_instance_counts"]
    if defect_instances.get("apple", 0) < apple_mask_min:
        blockers.append(
            f"Apple foreground masks: {defect_instances.get('apple', 0)}; "
            f"target is at least {apple_mask_min}."
        )
    for cls, target in min_defects.items():
        if defect_instances.get(cls, 0) < target:
            blockers.append(
                f"{cls}: {defect_instances.get(cls, 0)} annotated instances; "
                f"target is at least {target}."
            )

    # Verify processed train/val/test separation for both freshness and defect tasks
    pre_report = generate_dataset_report(
        data_dir=data_dir,
        manifest_dir=resolved_manifest_dir,
        artifacts_dir=artifacts_dir,
    )
    fresh_splits = pre_report["processed_freshness_splits"]
    for split_name in ("train", "val", "test"):
        split_total = sum(fresh_splits[split_name].values())
        if split_total == 0:
            blockers.append(
                f"Processed freshness '{split_name}' split is empty "
                f"(expected images under data/processed/apple_freshness/{split_name}/)."
            )
        else:
            missing_split_classes = [
                cls for cls in FRESHNESS_CLASSES if fresh_splits[split_name].get(cls, 0) == 0
            ]
            if missing_split_classes:
                blockers.append(
                    f"Processed freshness '{split_name}' split is missing class(es): "
                    + ", ".join(missing_split_classes)
                )

    processed_freshness_root = data_dir / "processed" / "apple_freshness"
    processed_freshness_corrupted = 0
    if processed_freshness_root.is_dir():
        pf_audit = validate_processed_freshness_dataset(processed_freshness_root)
        processed_freshness_corrupted = len(pf_audit["corrupted_files"])
        if processed_freshness_corrupted > 0:
            blockers.append(
                f"Processed freshness dataset contains {processed_freshness_corrupted} corrupted or unreadable image(s)."
            )
        for err in pf_audit["errors"]:
            if err.startswith("Unexpected class folder"):
                blockers.append(f"Processed freshness dataset error: {err}")

    defect_splits = pre_report["processed_defect_splits"]
    for split_name in ("train", "val", "test"):
        if defect_splits.get(split_name, 0) == 0:
            blockers.append(
                f"Processed defect segmentation '{split_name}' split is empty "
                f"(expected images under data/processed/apple_defects/images/{split_name}/)."
            )

    real_world_count = sum(1 for _ in iter_images(data_dir / "real_world_test"))
    if real_world_count < real_world_min:
        blockers.append(
            f"Real-world held-out phone test set has {real_world_count} images; "
            f"target is at least {real_world_min}."
        )

    # Step 8: Final readiness verdict + comprehensive report
    ready = not blockers
    generate_dataset_report(
        data_dir=data_dir,
        manifest_dir=resolved_manifest_dir,
        artifacts_dir=artifacts_dir,
        readiness_status=ready,
        readiness_blockers=blockers,
    )

    readiness_payload: dict[str, Any] = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "ready_for_training": ready,
        "discovery": discovery,
        "manifest_total_images": len(manifest),
        "freshness_counts": {cls: freshness.get(cls, 0) for cls in FRESHNESS_CLASSES},
        "processed_freshness_splits": fresh_splits,
        "defect_instances": defect_instances,
        "processed_defect_splits": defect_splits,
        "real_world_test_images": real_world_count,
        "split_executed": split_summary is not None,
        "manifest_integrity": manifest_audit,
        "validation_checks": {
            "staging_images_valid": staging_validation["valid"],
            "staging_images_invalid": staging_validation["invalid"],
            "real_world_images_valid": real_world_validation["valid"],
            "real_world_images_invalid": real_world_validation["invalid"],
            "processed_freshness_corrupted": processed_freshness_corrupted,
            "exact_duplicates": dedup_summary["exact_duplicates"],
            "pending_exact_duplicates": dedup_summary["pending_exact_duplicates"],
            "pending_near_duplicates": dedup_summary["pending_near_duplicates"],
            "cross_split_leakage": dedup_summary["cross_split_leakage"],
            "pending_label_review": label_summary["needs_review_count"],
            "invalid_defect_labels": label_summary["invalid_defect_label_count"],
            "inconsistent_labels": label_summary["inconsistent_label_count"],
            "annotation_critical_errors": ann_summary["critical_error_count"],
            "pending_annotation_review": pending_annotation_review,
            "excluded_annotations_logged": excluded_annotations_count,
        },
        "blockers": blockers,
    }
    readiness_report_path = artifacts_dir / "dataset_readiness_report.json"
    write_json(readiness_report_path, readiness_payload)
    readiness_payload["readiness_report_path"] = str(readiness_report_path)
    return readiness_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 8-step AgriGrade Apple dataset preparation and training readiness gate."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic split seed (default: 42).")
    parser.add_argument(
        "--skip-split",
        action="store_true",
        help="Audit existing processed splits without auto-running split_dataset.py.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_dataset_readiness(
        data_dir=DATA_DIR,
        manifest_dir=MANIFEST_DIR,
        artifacts_dir=ARTIFACTS_DIR,
        yaml_config=DEFAULT_YAML_CONFIG,
        auto_split=not args.skip_split,
        seed=args.seed,
    )
    print("\n========================================")
    print("AGRIGRADE APPLE DATA READINESS REPORT")
    print("========================================")
    print(f"Registered sources: {', '.join(result['discovery']['registered_sources']) or 'none'}")
    for cls in FRESHNESS_CLASSES:
        print(f"{cls.capitalize()}: {result['freshness_counts'].get(cls, 0)}")
    for cls in DEFECT_CLASSES:
        print(f"{cls}: {result['defect_instances'].get(cls, 0)}")
    print(f"Real-world test: {result['real_world_test_images']}")
    print(f"Cross-split leakage: {result['validation_checks']['cross_split_leakage']}")
    print(f"Report written: {result['readiness_report_path']}")
    print(f"DATASET READY FOR TRAINING: {'YES' if result['ready_for_training'] else 'NO'}")
    if result["blockers"]:
        print("\nBLOCKERS:")
        for blocker in result["blockers"]:
            print(f"- {blocker}")
    print("========================================")
    raise SystemExit(0 if result["ready_for_training"] else 3)


if __name__ == "__main__":
    main()
