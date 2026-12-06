from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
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
from training.validate_images import validate_image_directory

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

    # Step 2: Validate image files across staging and real_world_test
    staging_validation = validate_image_directory(
        source=data_dir / "staging",
        data_dir=data_dir,
        manifest_dir=resolved_manifest_dir,
    )
    if staging_validation["invalid"] > 0:
        blockers.append(
            f"Image validation found {staging_validation['invalid']} invalid or corrupted image(s) in staging "
            f"(see {staging_validation['rejection_report']})."
        )

    real_world_validation = validate_image_directory(
        source=data_dir / "real_world_test",
        data_dir=data_dir,
        manifest_dir=resolved_manifest_dir,
    )
    if real_world_validation["invalid"] > 0:
        blockers.append(
            f"Real-world test folder contains {real_world_validation['invalid']} invalid or corrupted image(s)."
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

    # Step 5: Generate reproducible leakage-free train/val/test splits when manifest has splittable rows
    split_summary: dict[str, Any] | None = None
    manifest_file = resolved_manifest_dir / "apple_dataset_manifest.csv"
    manifest_pre_split = read_manifest(manifest_file)
    has_unsplit_staged = any(
        row.get("task") in {"freshness", "defects"} and not row.get("split", "").strip()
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

    # Step 6: Validate YOLO segmentation annotations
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

    # Step 7: Audit manifest counts, splits, and real-world held-out set
    manifest = read_manifest(manifest_file)
    if not manifest:
        blockers.append(
            "No real images have been imported into the master manifest "
            "(run training/import_dataset.py and training/import_custom_images.py)."
        )

    freshness = Counter(
        row.get("freshness_label", "") for row in manifest if row.get("task") == "freshness"
    )
    for cls in FRESHNESS_CLASSES:
        if freshness.get(cls, 0) < freshness_min_per_class:
            blockers.append(
                f"Freshness class {cls} has {freshness.get(cls, 0)} images; "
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
        "validation_checks": {
            "staging_images_valid": staging_validation["valid"],
            "staging_images_invalid": staging_validation["invalid"],
            "real_world_images_valid": real_world_validation["valid"],
            "real_world_images_invalid": real_world_validation["invalid"],
            "exact_duplicates": dedup_summary["exact_duplicates"],
            "pending_near_duplicates": dedup_summary["pending_near_duplicates"],
            "cross_split_leakage": dedup_summary["cross_split_leakage"],
            "pending_label_review": label_summary["needs_review_count"],
            "invalid_defect_labels": label_summary["invalid_defect_label_count"],
            "inconsistent_labels": label_summary["inconsistent_label_count"],
            "annotation_critical_errors": ann_summary["critical_error_count"],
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
