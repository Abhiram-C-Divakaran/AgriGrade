from __future__ import annotations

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


def evaluate_dataset_readiness(
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    yaml_config: Path = DEFAULT_YAML_CONFIG,
    freshness_min_per_class: int = DEFAULT_FRESHNESS_MIN_PER_CLASS,
    apple_mask_min: int = DEFAULT_APPLE_MASK_MIN,
    defect_minimums: dict[str, int] | None = None,
    real_world_min: int = DEFAULT_REAL_WORLD_MIN,
) -> dict[str, Any]:
    resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
    ensure_dirs(data_dir=data_dir, manifest_dir=resolved_manifest_dir, artifacts_dir=artifacts_dir)
    min_defects = dict(DEFAULT_DEFECT_MINIMUMS if defect_minimums is None else defect_minimums)

    blockers: list[str] = []

    # 1. Validate expected directory structure & manifest files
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
    sources_file = resolved_manifest_dir / "dataset_sources.csv"
    version_file = resolved_manifest_dir / "dataset_version.json"
    if not version_file.is_file():
        blockers.append(f"Missing dataset version metadata file: {version_file}")

    # 2. Run image integrity validation on staging & real-world test folders
    staging_validation = validate_image_directory(
        source=data_dir / "staging",
        data_dir=data_dir,
        manifest_dir=resolved_manifest_dir,
    )
    if staging_validation["invalid"] > 0:
        blockers.append(
            f"Image validation found {staging_validation['invalid']} invalid or corrupted image(s) in staging."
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

    # 3. Run deduplication + cross-split / real-world leakage check
    dedup_summary = run_deduplication(
        data_dir=data_dir,
        manifest_dir=resolved_manifest_dir,
    )
    if dedup_summary["pending_near_duplicates"] > 0:
        blockers.append(
            f"{dedup_summary['pending_near_duplicates']} near-duplicate pairs still require manual review."
        )
    if dedup_summary["cross_split_leakage"] > 0:
        blockers.append(
            f"Detected {dedup_summary['cross_split_leakage']} cross-split or real-world-test leakage record(s)."
        )

    # 4. Normalize freshness labels & verify manual-review queue is clear
    norm_summary = normalize_freshness_labels(
        data_dir=data_dir,
        manifest_dir=resolved_manifest_dir,
    )
    if norm_summary["needs_review_count"] > 0:
        blockers.append(
            f"{norm_summary['needs_review_count']} freshness labels still need manual review."
        )

    # 5. Validate YOLO segmentation annotations
    ann_summary = validate_yolo_annotations(
        dataset_root=data_dir / "processed" / "apple_defects",
        yaml_config=yaml_config,
        artifacts_dir=artifacts_dir,
    )
    if not ann_summary["valid"]:
        blockers.append(
            f"YOLO segmentation annotation validation failed with {ann_summary['critical_error_count']} critical error(s)."
        )

    # 6. Generate full dataset statistics report
    report = generate_dataset_report(
        data_dir=data_dir,
        manifest_dir=resolved_manifest_dir,
        artifacts_dir=artifacts_dir,
    )

    # 7. Audit master manifest & source/license documentation
    manifest = read_manifest(manifest_file)
    sources = read_csv(sources_file)
    documented_sources = {
        row.get("dataset_name", "").strip()
        for row in sources
        if row.get("dataset_name", "").strip()
        and row.get("license", "").strip()
        and row.get("source_url", "").strip()
    }
    undocumented_sources = [
        row.get("dataset_name", "")
        for row in sources
        if not row.get("license", "").strip() or not row.get("source_url", "").strip()
    ]
    manifest_sources = {
        row.get("source_dataset", "").strip()
        for row in manifest
        if row.get("source_dataset", "").strip()
    }
    unregistered_manifest_sources = sorted(manifest_sources - documented_sources)

    if not manifest:
        blockers.append("No real images have been imported into the master manifest.")
    if undocumented_sources:
        blockers.append(
            "Dataset sources missing license/source metadata: " + ", ".join(sorted(undocumented_sources))
        )
    if unregistered_manifest_sources:
        blockers.append(
            "Manifest references sources not documented in dataset_sources.csv: "
            + ", ".join(unregistered_manifest_sources)
        )

    # 8. Check freshness class minimums
    freshness = Counter(
        row.get("freshness_label", "") for row in manifest if row.get("task") == "freshness"
    )
    for cls in FRESHNESS_CLASSES:
        if freshness.get(cls, 0) < freshness_min_per_class:
            blockers.append(
                f"Freshness class {cls} has {freshness.get(cls, 0)} images; "
                f"target is at least {freshness_min_per_class} originals."
            )

    # 9. Check defect segmentation class minimums
    defect_instances = report["defect_instances"]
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

    # 10. Check train / val / test split separation for both freshness and defect datasets
    fresh_splits = report["processed_freshness_splits"]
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

    defect_splits = report["processed_defect_splits"]
    for split_name in ("train", "val", "test"):
        if defect_splits.get(split_name, 0) == 0:
            blockers.append(
                f"Processed defect segmentation '{split_name}' split is empty "
                f"(expected images under data/processed/apple_defects/images/{split_name}/)."
            )

    # 11. Check separate real-world phone-photo test set
    real_world_count = sum(1 for _ in iter_images(data_dir / "real_world_test"))
    if real_world_count < real_world_min:
        blockers.append(
            f"Real-world held-out phone test set has {real_world_count} images; "
            f"target is at least {real_world_min}."
        )

    ready = not blockers
    readiness_payload: dict[str, Any] = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "ready_for_training": ready,
        "manifest_total_images": len(manifest),
        "freshness_counts": {cls: freshness.get(cls, 0) for cls in FRESHNESS_CLASSES},
        "processed_freshness_splits": fresh_splits,
        "defect_instances": defect_instances,
        "processed_defect_splits": defect_splits,
        "real_world_test_images": real_world_count,
        "validation_checks": {
            "staging_images_invalid": staging_validation["invalid"],
            "real_world_images_invalid": real_world_validation["invalid"],
            "exact_duplicates": dedup_summary["exact_duplicates"],
            "pending_near_duplicates": dedup_summary["pending_near_duplicates"],
            "cross_split_leakage": dedup_summary["cross_split_leakage"],
            "pending_label_review": norm_summary["needs_review_count"],
            "annotation_critical_errors": ann_summary["critical_error_count"],
        },
        "blockers": blockers,
    }
    readiness_report_path = artifacts_dir / "dataset_readiness_report.json"
    write_json(readiness_report_path, readiness_payload)
    readiness_payload["readiness_report_path"] = str(readiness_report_path)
    return readiness_payload


def main() -> None:
    result = evaluate_dataset_readiness(
        data_dir=DATA_DIR,
        manifest_dir=MANIFEST_DIR,
        artifacts_dir=ARTIFACTS_DIR,
        yaml_config=DEFAULT_YAML_CONFIG,
    )
    print("\n========================================")
    print("AGRIGRADE APPLE DATA READINESS REPORT")
    print("========================================")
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
