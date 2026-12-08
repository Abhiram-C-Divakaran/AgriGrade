from __future__ import annotations

import argparse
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
    MANIFEST_DIR,
    iter_images,
    load_source_registry,
    write_json,
)
from training.prepare_all_data import (
    DEFAULT_APPLE_MASK_MIN,
    DEFAULT_DEFECT_MINIMUMS,
    DEFAULT_REAL_WORLD_MIN,
)
from training.validate_annotations import DEFAULT_YAML_CONFIG, validate_yolo_annotations

DEFECT_TARGETS: dict[str, int] = {
    "apple": DEFAULT_APPLE_MASK_MIN,
    **DEFAULT_DEFECT_MINIMUMS,
}

# Verified public Apple image repositories audited in Phases 2-4.
# Explicitly separates image-level classification and bbox-only datasets from true polygon segmentation sets.
VERIFIED_PUBLIC_RGB_POOLS: list[dict[str, Any]] = [
    {
        "name": "Mendeley Apple Defect Dataset (2025)",
        "url": "https://data.mendeley.com/datasets/zwy59mxryb/1",
        "license": "CC BY 4.0",
        "annotation_type": "classification_only",
        "usable_as_rgb_pool_for": ["apple", "rot", "bruise", "dark_spot", "crack", "pest_damage"],
        "requires_manual_polygon_annotation": True,
        "notes": "Image-level class folders only; never fabricate masks from folder labels. Annotate polygons in Labelme or CVAT.",
    },
    {
        "name": "Good and Bad Classification of Apple (Mandal & Sarkar, 2025)",
        "url": "https://data.mendeley.com/datasets/n2gsjb3vk3/1",
        "license": "CC BY 4.0",
        "annotation_type": "classification_only",
        "usable_as_rgb_pool_for": ["apple", "rot", "bruise", "cut", "crack", "discoloration"],
        "requires_manual_polygon_annotation": True,
        "notes": "Post-harvest RGB apples with physical defects; requires manual polygon tracing for class 0 (apple) + defects.",
    },
    {
        "name": "FruitNet (Meshram & Patil, Data in Brief 2022)",
        "url": "https://data.mendeley.com/datasets/b6fftwbr2v",
        "license": "CC BY 4.0",
        "annotation_type": "classification_only",
        "usable_as_rgb_pool_for": ["apple", "rot", "bruise", "dark_spot", "discoloration"],
        "requires_manual_polygon_annotation": True,
        "notes": "Varied smartphone lighting/backgrounds; image-level Good/Mixed/Bad labels only.",
    },
    {
        "name": "Fresh and Rotten Fruits Dataset — raw config (Sultana et al., 2022)",
        "url": "https://huggingface.co/datasets/Project-AgML/fresh_rotten_fruit_classification",
        "license": "CC BY 4.0",
        "annotation_type": "classification_only",
        "usable_as_rgb_pool_for": ["apple", "rot", "mold", "discoloration"],
        "requires_manual_polygon_annotation": True,
        "notes": "Original DSLR images (exclude augmented config); requires manual polygon annotation.",
    },
    {
        "name": "MinneApple (University of Minnesota)",
        "url": "https://github.com/nicolaihaeni/MinneApple",
        "license": "MIT",
        "annotation_type": "polygon_segmentation",
        "usable_as_rgb_pool_for": ["apple"],
        "requires_manual_polygon_annotation": False,
        "notes": "Orchard foreground apple masks only; zero post-harvest defect classes.",
    },
    {
        "name": "Roboflow Apple Defects Object Detection (appledefectdetection / appledefectsdetection)",
        "url": "https://universe.roboflow.com/appledefectdetection/apple-defects-yafjq",
        "license": "MIT / CC BY 4.0 (verify per export)",
        "annotation_type": "bbox_only",
        "usable_as_rgb_pool_for": ["apple", "rot", "bruise", "crack", "pest_damage"],
        "requires_manual_polygon_annotation": True,
        "notes": "Bounding boxes only — NEVER convert rectangles into synthetic polygon masks. Re-annotate polygons in CVAT/Labelme.",
    },
    {
        "name": "CIDIS Apple Defects Dataset (ICPRS 2024)",
        "url": "https://github.com/cidis-vision/apple-defects",
        "license": "UNSPECIFIED (no LICENSE file in repo)",
        "annotation_type": "pixel_masks_partial_unlicensed",
        "usable_as_rgb_pool_for": [],
        "requires_manual_polygon_annotation": True,
        "notes": "EXCLUDED until authors publish an explicit SPDX license; also lacks apple foreground mask and 5 defect classes.",
    },
]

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


def generate_defect_acquisition_plan(
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    yaml_config: Path = DEFAULT_YAML_CONFIG,
    targets: dict[str, int] | None = None,
    real_world_target: int = DEFAULT_REAL_WORLD_MIN,
) -> dict[str, Any]:
    """Audit current YOLO defect annotations and emit an itemized acquisition & annotation plan."""
    resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
    target_map = dict(DEFECT_TARGETS if targets is None else targets)

    ann_summary = validate_yolo_annotations(
        dataset_root=data_dir / "processed" / "apple_defects",
        yaml_config=yaml_config,
        artifacts_dir=artifacts_dir,
    )
    current_counts = ann_summary["class_instance_counts"]
    split_counts = ann_summary["split_image_counts"]

    staged_defect_images = sum(1 for _ in iter_images(data_dir / "staging" / "defects"))
    real_world_images = sum(1 for _ in iter_images(data_dir / "real_world_test"))
    registered_sources = load_source_registry(resolved_manifest_dir)

    class_gaps: list[dict[str, Any]] = []
    missing_classes: list[str] = []
    insufficient_classes: list[str] = []

    for cls_id, cls_name in enumerate(DEFECT_CLASSES):
        current = int(current_counts.get(cls_name, 0))
        target = int(target_map.get(cls_name, 200))
        deficit = max(0, target - current)
        pct = round(min(100.0, (100.0 * current / target)) if target > 0 else 100.0, 2)
        priority = _priority_for_class(cls_name, current, target)
        if current == 0:
            missing_classes.append(cls_name)
        if deficit > 0:
            insufficient_classes.append(cls_name)
        class_gaps.append(
            {
                "class_id": cls_id,
                "class_name": cls_name,
                "current_instances": current,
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
        and not insufficient_classes
        and all(split_counts.get(s, 0) > 0 for s in ("train", "val", "test"))
        and real_world_deficit == 0
    )

    plan: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "defect_dataset_ready": defect_ready,
        "processed_images_total": ann_summary["images_checked"],
        "processed_split_images": split_counts,
        "staged_defect_images": staged_defect_images,
        "annotation_validation_valid": ann_summary["valid"],
        "annotation_critical_errors": ann_summary["critical_error_count"],
        "missing_classes": missing_classes,
        "insufficient_classes": insufficient_classes,
        "class_gaps": class_gaps,
        "real_world_test": {
            "current_images": real_world_images,
            "target_images": real_world_target,
            "deficit": real_world_deficit,
        },
        "registered_defect_sources": [
            {
                "dataset_name": row.get("dataset_name", ""),
                "license": row.get("license", ""),
                "annotation_type": row.get("annotation_type", "unspecified"),
                "usable_image_count": row.get("usable_image_count", "0"),
            }
            for row in registered_sources
            if row.get("task", "").strip().lower() == "defects"
        ],
        "verified_public_rgb_pools": VERIFIED_PUBLIC_RGB_POOLS,
        "recommended_workflow": [
            "1. Import licensed CC BY 4.0 RGB source pools via training/import_dataset.py --task defects --annotation-type classification_only (never auto-create masks).",
            "2. Capture custom smartphone photos covering rare physical defects (mold, cut, crack, pest_damage) and separate held-out phone photos (--task real_world_test).",
            "3. Annotate true polygons in CVAT (export COCO 1.0 JSON -> training/convert_coco_to_yolo_seg.py --mode staging) or Labelme (training/convert_labelme_to_yolo_seg.py --mode staging). Every image MUST include class 0 (apple).",
            "4. Run training/validate_images.py, training/deduplicate.py, training/split_dataset.py --task defects --seed 42, training/validate_annotations.py, and training/preview_annotations.py --count 50.",
            "5. Run python training/prepare_all_data.py and begin python training/train_defects.py ONLY after DATASET READY FOR TRAINING: YES.",
        ],
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    json_path = artifacts_dir / "defect_acquisition_plan.json"
    write_json(json_path, plan)

    md_lines = [
        "# AgriGrade Apple Defect Segmentation — Acquisition & Annotation Plan",
        "",
        f"- **Generated:** `{plan['generated_at']}`",
        f"- **Defect Dataset Ready for Training:** `{'YES' if defect_ready else 'NO'}`",
        f"- **Processed Annotated Images:** `{ann_summary['images_checked']}` (`train={split_counts['train']}`, `val={split_counts['val']}`, `test={split_counts['test']}`)",
        f"- **Staged Defect Images:** `{staged_defect_images}`",
        f"- **Real-World Held-Out Phone Photos:** `{real_world_images} / {real_world_target}` (deficit: `{real_world_deficit}`)",
        "",
        "## Per-Class Polygon Instance Deficits",
        "",
        "| ID | Class | Current | Target | Deficit | Progress | Priority |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in class_gaps:
        md_lines.append(
            f"| {item['class_id']} | `{item['class_name']}` | {item['current_instances']} | "
            f"{item['target_instances']} | {item['deficit']} | {item['completion_percent']:.1f}% | {item['priority']} |"
        )
    md_lines.extend(
        [
            "",
            "## Verified Public RGB Image Pools (Annotation Type Audit)",
            "",
            "| Dataset | License | Annotation Type | Manual Polygons Needed? |",
            "| --- | --- | --- | --- |",
        ]
    )
    for pool in VERIFIED_PUBLIC_RGB_POOLS:
        md_lines.append(
            f"| {pool['name']} | {pool['license']} | `{pool['annotation_type']}` | "
            f"{'Yes' if pool['requires_manual_polygon_annotation'] else 'No (apple only)'} |"
        )
    md_lines.extend(["", "## Next Steps", ""])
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
        description="Audit Apple defect segmentation class deficits and emit an acquisition/annotation plan."
    )
    parser.add_argument("--json", action="store_true", help="Print full machine-readable JSON plan.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plan = generate_defect_acquisition_plan(
        data_dir=DATA_DIR,
        manifest_dir=MANIFEST_DIR,
        artifacts_dir=ARTIFACTS_DIR,
        yaml_config=DEFAULT_YAML_CONFIG,
    )
    if args.json:
        print(json.dumps(plan, indent=2))
        return

    print("========================================")
    print("AGRIGRADE DEFECT ACQUISITION & GAP PLAN")
    print("========================================")
    print(f"Defect dataset ready: {'YES' if plan['defect_dataset_ready'] else 'NO'}")
    print(f"Processed splits: {plan['processed_split_images']}")
    print(f"Real-world test: {plan['real_world_test']['current_images']} / {plan['real_world_test']['target_images']}")
    print("\nPer-class polygon targets vs current:")
    for item in plan["class_gaps"]:
        print(
            f"  [{item['class_id']}] {item['class_name']:<14} "
            f"{item['current_instances']:>4} / {item['target_instances']:<4} "
            f"(deficit={item['deficit']:<4}, priority={item['priority']})"
        )
    print(f"\nJSON plan: {plan['json_path']}")
    print(f"Markdown plan: {plan['markdown_path']}")


if __name__ == "__main__":
    main()
