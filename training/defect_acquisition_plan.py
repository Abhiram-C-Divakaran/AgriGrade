from __future__ import annotations

import argparse
from collections import Counter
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
    iter_images,
    load_source_registry,
    read_csv,
    read_manifest,
    write_json,
)
from training.dataset_report import count_processed_freshness_splits
from training.prepare_all_data import (
    DEFAULT_APPLE_MASK_MIN,
    DEFAULT_DEFECT_MINIMUMS,
    DEFAULT_FRESHNESS_MIN_PER_CLASS,
    DEFAULT_REAL_WORLD_MIN,
    evaluate_dataset_readiness,
)
from training.validate_annotations import DEFAULT_YAML_CONFIG, validate_yolo_annotations

DEFECT_TARGETS: dict[str, int] = {
    "apple": DEFAULT_APPLE_MASK_MIN,
    **DEFAULT_DEFECT_MINIMUMS,
}

DEFAULT_CATALOG_PATH = MANIFEST_DIR / "verified_dataset_catalog.json"

CLASS_CAPTURE_GUIDANCE: dict[str, str] = {
    "apple": "Every defect image must include a class-0 foreground apple polygon excluding hand, tray, shadows, and background.",
    "rot": "Trace clearly decomposed/softened tissue; source from Mendeley CC BY 4.0 datasets plus controlled aged apples.",
    "bruise": "Trace localized impact dents/softened areas under angled side-lighting so surface depressions are visible.",
    "dark_spot": "Trace localized dark blemishes that do not show soft tissue breakdown/rot.",
    "discoloration": "Capture sunscald, russeting, and abnormal browning across multiple apple cultivars (Red Delicious, Gala, Granny Smith, Fuji).",
    "mold": "Capture visible fungal/mold-like growth on spoiled apples (smartphone close-ups + raw rotten pools) without microbiological claims.",
    "cut": "Capture open knife slices, stem punctures, and mechanical harvest cuts on consumer apples.",
    "crack": "Capture natural skin splits and dehydration cracking around stem/calyx and cheek surfaces.",
    "pest_damage": "Capture localized insect boreholes and feeding scars from orchard/market cull apples.",
}


def _priority_for_class(cls_name: str, current: int, target: int) -> str:
    if current >= target:
        return "MET"
    if cls_name in {"apple", "rot", "bruise", "dark_spot"}:
        return "P0_CRITICAL"
    if cls_name in {"discoloration", "mold", "cut", "crack"}:
        return "P1_HIGH"
    return "P2_MEDIUM"


def _load_verified_catalog(catalog_path: Path = DEFAULT_CATALOG_PATH) -> dict[str, Any]:
    if not catalog_path.is_file():
        return {"sources": [], "excluded_sources": []}
    try:
        loaded = json.loads(catalog_path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {"sources": [], "excluded_sources": []}
    except (OSError, json.JSONDecodeError):
        return {"sources": [], "excluded_sources": []}


def _count_annotated_images_and_split_polygons(
    dataset_root: Path,
) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    """Count distinct polygon-annotated images per class and per-split polygon instances."""
    annotated_images_per_class: dict[str, int] = {cls: 0 for cls in DEFECT_CLASSES}
    split_polygon_counts: dict[str, dict[str, int]] = {
        split: {cls: 0 for cls in DEFECT_CLASSES} for split in ("train", "val", "test")
    }
    for split in ("train", "val", "test"):
        label_dir = dataset_root / "labels" / split
        if not label_dir.is_dir():
            continue
        for lbl_file in sorted(label_dir.glob("*.txt")):
            seen_in_image: set[str] = set()
            for raw in lbl_file.read_text(encoding="utf-8").splitlines():
                parts = raw.strip().split()
                if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
                    continue
                try:
                    class_id = int(parts[0])
                except ValueError:
                    continue
                if 0 <= class_id < len(DEFECT_CLASSES):
                    cls_name = DEFECT_CLASSES[class_id]
                    split_polygon_counts[split][cls_name] += 1
                    seen_in_image.add(cls_name)
            for cls_name in seen_in_image:
                annotated_images_per_class[cls_name] += 1
    return annotated_images_per_class, split_polygon_counts


def generate_defect_acquisition_plan(
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    yaml_config: Path = DEFAULT_YAML_CONFIG,
    targets: dict[str, int] | None = None,
    real_world_target: int = DEFAULT_REAL_WORLD_MIN,
    catalog_path: Path = DEFAULT_CATALOG_PATH,
    include_readiness_gate: bool = True,
) -> dict[str, Any]:
    """Audit verified imported data, polygon coverage, duplicates, invalid annotations, and targets."""
    resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
    target_map = dict(DEFECT_TARGETS if targets is None else targets)

    defects_root = data_dir / "processed" / "apple_defects"
    ann_summary = validate_yolo_annotations(
        dataset_root=defects_root,
        yaml_config=yaml_config,
        artifacts_dir=artifacts_dir,
    )
    current_instances = ann_summary["class_instance_counts"]
    split_counts = ann_summary["split_image_counts"]
    annotated_images_per_class, split_polygon_counts = _count_annotated_images_and_split_polygons(defects_root)

    manifest = read_manifest(resolved_manifest_dir / "apple_dataset_manifest.csv")
    registered_sources = load_source_registry(resolved_manifest_dir)

    # Actual imported image counts broken down by task, source, and freshness/defect label hints
    imported_by_task: Counter = Counter()
    imported_by_source: Counter = Counter()
    imported_freshness_by_class: Counter = Counter()
    imported_defects_by_class_tag: Counter = Counter()
    unlabeled_defect_images = 0
    annotated_manifest_defect_images = 0

    for row in manifest:
        task = row.get("task", "").strip().lower() or "unknown"
        src = row.get("source_dataset", "").strip() or "unknown"
        imported_by_task[task] += 1
        imported_by_source[src] += 1
        if task == "freshness":
            lbl = row.get("freshness_label", "").strip().lower() or "unlabeled"
            imported_freshness_by_class[lbl] += 1
        elif task == "defects":
            status = row.get("annotation_status", "").strip().lower()
            if status == "annotated":
                annotated_manifest_defect_images += 1
            else:
                unlabeled_defect_images += 1
            raw_def = row.get("defect_labels", "").strip()
            if raw_def:
                for tok in raw_def.replace(",", ";").split(";"):
                    clean = tok.strip().lower()
                    if clean:
                        imported_defects_by_class_tag[clean] += 1

    staged_defect_images = sum(1 for _ in iter_images(data_dir / "staging" / "defects"))
    staged_freshness_images = sum(1 for _ in iter_images(data_dir / "staging" / "freshness"))
    real_world_images = sum(1 for _ in iter_images(data_dir / "real_world_test"))
    real_world_gt_present = (data_dir / "real_world_test" / "ground_truth.csv").is_file()
    processed_freshness_splits = count_processed_freshness_splits(data_dir / "processed" / "apple_freshness")

    # Duplicate & leakage statistics from manifest CSVs
    exact_dups = read_csv(resolved_manifest_dir / "duplicates.csv")
    near_dups = read_csv(resolved_manifest_dir / "near_duplicates.csv")
    leakage_rows = read_csv(resolved_manifest_dir / "cross_split_leakage.csv")
    duplicate_counts = {
        "exact_duplicates": len(exact_dups),
        "pending_exact_duplicates": sum(1 for r in exact_dups if r.get("review_status") != "resolved"),
        "near_duplicates": len(near_dups),
        "pending_near_duplicates": sum(1 for r in near_dups if r.get("review_status") != "resolved"),
        "cross_split_leakage": len(leakage_rows),
    }

    # Invalid / excluded / ambiguous annotation statistics
    exclusion_files = sorted(resolved_manifest_dir.glob("annotation_exclusions_*.csv"))
    exclusion_reason_counts: Counter = Counter()
    total_excluded_annotations = 0
    for excl_file in exclusion_files:
        for row in read_csv(excl_file):
            total_excluded_annotations += 1
            exclusion_reason_counts[row.get("reason", "unknown") or "unknown"] += 1

    ann_review_rows = read_csv(resolved_manifest_dir / "annotation_review.csv")
    invalid_annotation_counts = {
        "critical_error_count": ann_summary["critical_error_count"],
        "orphan_label_count": ann_summary["orphan_label_count"],
        "yaml_errors": ann_summary["yaml_errors"],
        "excluded_annotations_logged": total_excluded_annotations,
        "exclusion_reasons": dict(sorted(exclusion_reason_counts.items())),
        "pending_annotation_review": sum(
            1 for r in ann_review_rows if r.get("review_status", "").strip().lower() != "resolved"
        ),
    }

    class_gaps: list[dict[str, Any]] = []
    missing_classes: list[str] = []
    insufficient_classes: list[str] = []

    for cls_id, cls_name in enumerate(DEFECT_CLASSES):
        current_inst = int(current_instances.get(cls_name, 0))
        current_imgs = int(annotated_images_per_class.get(cls_name, 0))
        imported_tagged = (
            annotated_manifest_defect_images if cls_name == "apple" else int(imported_defects_by_class_tag.get(cls_name, 0))
        )
        target = int(target_map.get(cls_name, 200))
        deficit = max(0, target - current_inst)
        pct = round(min(100.0, (100.0 * current_inst / target)) if target > 0 else 100.0, 2)
        priority = _priority_for_class(cls_name, current_inst, target)
        if current_inst == 0:
            missing_classes.append(cls_name)
        if deficit > 0:
            insufficient_classes.append(cls_name)
        class_gaps.append(
            {
                "class_id": cls_id,
                "class_name": cls_name,
                "imported_tagged_images": imported_tagged,
                "polygon_annotated_images": current_imgs,
                "current_instances": current_inst,
                "target_instances": target,
                "deficit": deficit,
                "completion_percent": pct,
                "priority": priority,
                "capture_and_annotation_guidance": CLASS_CAPTURE_GUIDANCE.get(cls_name, ""),
            }
        )

    real_world_deficit = max(0, real_world_target - real_world_images)
    defect_ready = (
        ann_summary["valid"]
        and invalid_annotation_counts["pending_annotation_review"] == 0
        and duplicate_counts["cross_split_leakage"] == 0
        and not insufficient_classes
        and all(split_counts.get(s, 0) > 0 for s in ("train", "val", "test"))
        and real_world_deficit == 0
    )

    readiness_blockers: list[str] = []
    overall_ready_for_training: bool | None = None
    if include_readiness_gate:
        readiness = evaluate_dataset_readiness(
            data_dir=data_dir,
            manifest_dir=resolved_manifest_dir,
            artifacts_dir=artifacts_dir,
            yaml_config=yaml_config,
            auto_split=False,
        )
        overall_ready_for_training = bool(readiness["ready_for_training"])
        readiness_blockers = list(readiness["blockers"])

    source_provenance = [
        {
            "dataset_name": row.get("dataset_name", ""),
            "task": row.get("task", ""),
            "source_url": row.get("source_url", ""),
            "license": row.get("license", ""),
            "license_url": row.get("license_url", ""),
            "annotation_type": row.get("annotation_type", "unspecified") or "unspecified",
            "original_image_count": int(row.get("original_image_count") or 0),
            "usable_image_count": int(row.get("usable_image_count") or 0),
            "classes_available": row.get("classes_available", ""),
            "notes": row.get("notes", ""),
        }
        for row in registered_sources
    ]

    catalog = _load_verified_catalog(catalog_path)

    plan: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "defect_dataset_ready": defect_ready,
        "overall_dataset_ready_for_training": overall_ready_for_training,
        "conservative_targets": {
            "freshness_originals_per_class": DEFAULT_FRESHNESS_MIN_PER_CLASS,
            "defect_polygon_instances_per_class": target_map,
            "real_world_phone_test_images": real_world_target,
        },
        "actual_verified_data": {
            "manifest_total_images": len(manifest),
            "imported_by_task": dict(sorted(imported_by_task.items())),
            "imported_by_source": dict(sorted(imported_by_source.items())),
            "imported_freshness_by_class": {
                cls: int(imported_freshness_by_class.get(cls, 0)) for cls in FRESHNESS_CLASSES
            },
            "staged_freshness_images": staged_freshness_images,
            "staged_defect_images": staged_defect_images,
            "unlabeled_defect_images_in_manifest": unlabeled_defect_images,
            "annotated_defect_images_in_manifest": annotated_manifest_defect_images,
            "processed_defect_images_total": ann_summary["images_checked"],
            "polygon_annotated_images_per_class": annotated_images_per_class,
            "polygon_instances_per_class": current_instances,
        },
        "processed_images_total": ann_summary["images_checked"],
        "processed_split_images": split_counts,
        "split_distribution": {
            "processed_defect_images": split_counts,
            "processed_defect_polygons_by_split": split_polygon_counts,
            "processed_freshness_images": processed_freshness_splits,
        },
        "staged_defect_images": staged_defect_images,
        "annotation_validation_valid": ann_summary["valid"],
        "annotation_critical_errors": ann_summary["critical_error_count"],
        "duplicate_counts": duplicate_counts,
        "invalid_annotation_counts": invalid_annotation_counts,
        "missing_classes": missing_classes,
        "insufficient_classes": insufficient_classes,
        "class_gaps": class_gaps,
        "real_world_test": {
            "current_images": real_world_images,
            "target_images": real_world_target,
            "deficit": real_world_deficit,
            "ground_truth_csv_present": real_world_gt_present,
        },
        "registered_sources_provenance": source_provenance,
        "registered_defect_sources": [s for s in source_provenance if s["task"].lower() == "defects"],
        "readiness_blockers": readiness_blockers,
        "verified_public_catalog": catalog.get("sources", []),
        "excluded_public_sources": catalog.get("excluded_sources", []),
        "recommended_workflow": [
            "1. Import licensed CC BY 4.0 RGB pools via training/import_dataset.py --task defects --annotation-type classification_only (never auto-create masks).",
            "2. Capture custom smartphone photos covering physical defects (mold, cut, crack, pest_damage) and separate held-out phone photos (--task real_world_test).",
            "3. Package annotation tasks with training/prepare_annotation_batch.py to export cvat_labels.json, labelme_labels.txt, and REVIEW_CHECKLIST.md.",
            "4. Annotate true polygons in CVAT (convert_coco_to_yolo_seg.py --mode staging --quarantine-invalid) or Labelme (convert_labelme_to_yolo_seg.py --mode staging --quarantine-invalid). Every image MUST include class 0 (apple).",
            "5. Resolve any pending items in data/manifests/annotation_review.csv, label_review.csv, duplicates.csv, and near_duplicates.csv.",
            "6. Run training/split_dataset.py --task all --seed 42, training/validate_annotations.py, training/preview_annotations.py --count 50, and python training/prepare_all_data.py.",
            "7. Launch python training/train_defects.py ONLY after prepare_all_data.py prints DATASET READY FOR TRAINING: YES.",
        ],
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    json_path = artifacts_dir / "defect_acquisition_plan.json"
    write_json(json_path, plan)

    md_lines = [
        "# AgriGrade Apple Defect Segmentation — Verified Acquisition & Annotation Report",
        "",
        f"- **Generated:** `{plan['generated_at']}`",
        f"- **Defect Dataset Ready for Training:** `{'YES' if defect_ready else 'NO'}`",
        f"- **Overall Readiness Gate (`prepare_all_data.py`):** `{'YES' if overall_ready_for_training else 'NO'}`",
        "",
        "## 1. Actual Verified Data vs Targets",
        "",
        f"- **Master Manifest Imported Images (Actual):** `{len(manifest)}` (`by task: {dict(sorted(imported_by_task.items()))}`)",
        f"- **Staged Defect RGB Pool (Actual):** `{staged_defect_images}` (`unlabeled={unlabeled_defect_images}`, `annotated={annotated_manifest_defect_images}`)",
        f"- **Processed Polygon-Annotated Defect Images (Actual):** `{ann_summary['images_checked']}` (`train={split_counts['train']}`, `val={split_counts['val']}`, `test={split_counts['test']}`)",
        f"- **Held-Out Real-World Phone Test Set (Actual vs Target):** `{real_world_images} / {real_world_target}` (deficit: `{real_world_deficit}`, `ground_truth.csv`: `{real_world_gt_present}`)",
        f"- **Duplicates & Leakage (Actual):** exact=`{duplicate_counts['exact_duplicates']}` (pending=`{duplicate_counts['pending_exact_duplicates']}`), near=`{duplicate_counts['near_duplicates']}` (pending=`{duplicate_counts['pending_near_duplicates']}`), cross-split leakage=`{duplicate_counts['cross_split_leakage']}`",
        f"- **Invalid / Excluded / Ambiguous Annotations (Actual):** critical errors=`{invalid_annotation_counts['critical_error_count']}`, orphan labels=`{invalid_annotation_counts['orphan_label_count']}`, logged exclusions=`{invalid_annotation_counts['excluded_annotations_logged']}`, pending ambiguous review=`{invalid_annotation_counts['pending_annotation_review']}`",
        "",
        "## 2. Per-Class Coverage (Actual Verified vs Conservative Targets)",
        "",
        "| ID | Class | Imported Tagged Images | Polygon-Annotated Images | Polygon Instances (Actual) | Target Instances | Deficit | Progress | Priority |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in class_gaps:
        md_lines.append(
            f"| {item['class_id']} | `{item['class_name']}` | {item['imported_tagged_images']} | "
            f"{item['polygon_annotated_images']} | {item['current_instances']} | "
            f"{item['target_instances']} | {item['deficit']} | {item['completion_percent']:.1f}% | {item['priority']} |"
        )

    md_lines.extend(["", "## 3. Registered Source Provenance & Licenses", ""])
    if source_provenance:
        md_lines.extend(
            [
                "| Dataset | Task | License | Annotation Type | Usable / Original | URL |",
                "| --- | --- | --- | --- | ---: | --- |",
            ]
        )
        for src in source_provenance:
            md_lines.append(
                f"| `{src['dataset_name']}` | `{src['task']}` | {src['license']} | `{src['annotation_type']}` | "
                f"{src['usable_image_count']} / {src['original_image_count']} | {src['source_url']} |"
            )
    else:
        md_lines.append("_No datasets have been registered in `data/manifests/dataset_sources.csv` yet._")

    md_lines.extend(
        [
            "",
            "## 4. Audited Public Dataset Catalog (Targets & Candidates — NOT Yet Annotated Masks)",
            "",
            "| Dataset | License | Annotation Type | Status | Polygon Masks? |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for pool in plan["verified_public_catalog"]:
        md_lines.append(
            f"| {pool.get('name', '')} | {pool.get('license', '')} | `{pool.get('annotation_type', '')}` | "
            f"`{pool.get('status', '')}` | {'Yes (partial)' if pool.get('has_polygon_masks') else 'No'} |"
        )

    if readiness_blockers:
        md_lines.extend(["", "## 5. Remaining Readiness Blockers", ""])
        for blocker in readiness_blockers:
            md_lines.append(f"- {blocker}")

    md_lines.extend(["", "## 6. Recommended Next Steps", ""])
    for step in plan["recommended_workflow"]:
        md_lines.append(f"- {step}")
    md_lines.append("")

    md_path = artifacts_dir / "defect_acquisition_plan.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    plan["json_path"] = str(json_path)
    plan["markdown_path"] = str(md_path)
    return plan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit Apple defect segmentation verified counts, deficits, provenance, duplicates, and blockers."
    )
    parser.add_argument("--json", action="store_true", help="Print full machine-readable JSON report.")
    parser.add_argument(
        "--skip-readiness-gate",
        action="store_true",
        help="Skip running prepare_all_data.py blockers check inside this report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plan = generate_defect_acquisition_plan(
        data_dir=DATA_DIR,
        manifest_dir=MANIFEST_DIR,
        artifacts_dir=ARTIFACTS_DIR,
        yaml_config=DEFAULT_YAML_CONFIG,
        include_readiness_gate=not args.skip_readiness_gate,
    )
    if args.json:
        print(json.dumps(plan, indent=2))
        return

    print("========================================")
    print("AGRIGRADE DEFECT ACQUISITION & GAP PLAN")
    print("========================================")
    print(f"Defect dataset ready: {'YES' if plan['defect_dataset_ready'] else 'NO'}")
    if plan["overall_dataset_ready_for_training"] is not None:
        print(f"Overall readiness gate: {'YES' if plan['overall_dataset_ready_for_training'] else 'NO'}")
    print(f"Manifest imported images: {plan['actual_verified_data']['manifest_total_images']}")
    print(f"Processed defect splits: {plan['processed_split_images']}")
    print(
        f"Duplicates/leakage: exact={plan['duplicate_counts']['exact_duplicates']} "
        f"near={plan['duplicate_counts']['near_duplicates']} "
        f"leakage={plan['duplicate_counts']['cross_split_leakage']}"
    )
    print(
        f"Invalid/excluded annotations: critical={plan['invalid_annotation_counts']['critical_error_count']} "
        f"excluded={plan['invalid_annotation_counts']['excluded_annotations_logged']} "
        f"pending_review={plan['invalid_annotation_counts']['pending_annotation_review']}"
    )
    print(
        f"Real-world test: {plan['real_world_test']['current_images']} / "
        f"{plan['real_world_test']['target_images']}"
    )
    print("\nPer-class polygon targets vs actual verified:")
    for item in plan["class_gaps"]:
        print(
            f"  [{item['class_id']}] {item['class_name']:<14} "
            f"imgs={item['polygon_annotated_images']:<4} "
            f"inst={item['current_instances']:>4} / {item['target_instances']:<4} "
            f"(deficit={item['deficit']:<4}, priority={item['priority']})"
        )
    print(f"\nJSON plan: {plan['json_path']}")
    print(f"Markdown plan: {plan['markdown_path']}")


if __name__ == "__main__":
    main()
