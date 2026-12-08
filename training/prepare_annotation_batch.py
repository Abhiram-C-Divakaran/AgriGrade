from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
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
    read_manifest,
    write_csv,
    write_json,
)

# Color palette aligned with training/preview_annotations.py
CLASS_HEX_COLORS: dict[str, str] = {
    "apple": "#22c55e",
    "rot": "#ef4444",
    "mold": "#06b6d4",
    "bruise": "#a855f7",
    "dark_spot": "#f97316",
    "cut": "#eab308",
    "crack": "#ec4899",
    "discoloration": "#f59e0b",
    "pest_damage": "#3b82f6",
    "ambiguous": "#94a3b8",
}

BATCH_MANIFEST_FIELDS = [
    "batch_filename",
    "image_id",
    "original_filename",
    "source_dataset",
    "license",
    "sha256",
    "source_hint_label",
    "annotation_status",
]


def build_cvat_label_schema() -> list[dict[str, Any]]:
    """Build exact CVAT polygon-only label schema matching training/apple_defects.yaml + ambiguous flag."""
    schema: list[dict[str, Any]] = []
    for cls_name in DEFECT_CLASSES:
        schema.append(
            {
                "name": cls_name,
                "color": CLASS_HEX_COLORS[cls_name],
                "type": "polygon",
                "attributes": [
                    {
                        "name": "ambiguous",
                        "mutable": True,
                        "input_type": "checkbox",
                        "default_value": "false",
                        "values": ["false"],
                    }
                ],
            }
        )
    # Dedicated review tag so annotators never guess unclear regions
    schema.append(
        {
            "name": "ambiguous",
            "color": CLASS_HEX_COLORS["ambiguous"],
            "type": "polygon",
            "attributes": [],
        }
    )
    return schema


def _resolve_manifest_image(row: dict[str, str], data_dir: Path) -> Path | None:
    raw_path = row.get("current_path", "").strip()
    if not raw_path:
        return None
    direct = Path(raw_path)
    if direct.is_file():
        return direct
    rel = data_dir.parent / raw_path
    if rel.is_file():
        return rel
    return None


def prepare_annotation_batch(
    batch_name: str,
    max_images: int = 100,
    source_filter: str = "",
    include_freshness_pool: bool = False,
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Package unlabeled licensed RGB images into a CVAT/Labelme-ready polygon annotation batch."""
    resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
    manifest = read_manifest(resolved_manifest_dir / "apple_dataset_manifest.csv")

    allowed_tasks = {"defects", "freshness"} if include_freshness_pool else {"defects"}
    candidates: list[tuple[dict[str, str], Path]] = []
    seen_sha: set[str] = set()

    for row in manifest:
        task = row.get("task", "").strip().lower()
        if task not in allowed_tasks:
            continue
        if row.get("rejection_reason", "").strip():
            continue
        if task == "defects" and row.get("annotation_status", "").strip().lower() == "annotated":
            continue
        if source_filter and row.get("source_dataset", "").strip() != source_filter:
            continue
        sha = row.get("sha256", "").strip()
        if sha and sha in seen_sha:
            continue
        img_path = _resolve_manifest_image(row, data_dir)
        if img_path is None:
            continue
        if sha:
            seen_sha.add(sha)
        candidates.append((row, img_path))
        if max_images > 0 and len(candidates) >= max_images:
            break

    batch_dir = artifacts_dir / "annotation_batches" / batch_name
    images_out = batch_dir / "images"
    images_out.mkdir(parents=True, exist_ok=True)

    batch_rows: list[dict[str, str]] = []
    for row, src_img in candidates:
        img_id = row.get("image_id", src_img.stem).strip() or src_img.stem
        batch_fname = f"{img_id}{src_img.suffix.lower()}"
        dest_img = images_out / batch_fname
        if not dest_img.exists():
            shutil.copy2(src_img, dest_img)
        batch_rows.append(
            {
                "batch_filename": batch_fname,
                "image_id": img_id,
                "original_filename": row.get("original_filename", src_img.name),
                "source_dataset": row.get("source_dataset", ""),
                "license": row.get("license", ""),
                "sha256": row.get("sha256", ""),
                "source_hint_label": row.get("freshness_label", "") or "unlabeled_rgb_pool",
                "annotation_status": "pending_polygon_annotation",
            }
        )

    cvat_schema_path = batch_dir / "cvat_labels.json"
    cvat_schema_path.write_text(json.dumps(build_cvat_label_schema(), indent=2) + "\n", encoding="utf-8")

    labelme_labels_path = batch_dir / "labelme_labels.txt"
    labelme_labels_path.write_text("\n".join(list(DEFECT_CLASSES) + ["ambiguous"]) + "\n", encoding="utf-8")

    batch_manifest_path = batch_dir / "batch_manifest.csv"
    write_csv(batch_manifest_path, batch_rows, BATCH_MANIFEST_FIELDS)

    checklist_path = batch_dir / "REVIEW_CHECKLIST.md"
    checklist_path.write_text(
        "\n".join(
            [
                f"# Annotation Batch Checklist — `{batch_name}`",
                "",
                f"- **Images packaged:** {len(batch_rows)}",
                "- **Required foreground mask:** Every image MUST include at least one `apple` (class 0) polygon excluding hands, trays, backgrounds, and shadows.",
                "- **Polygon tool only:** NEVER use bounding boxes / rectangles. Use CVAT Polygon or Labelme Polygon (`--labels labelme_labels.txt --nodata`).",
                "- **Exact 9 classes:** `apple`, `rot`, `mold`, `bruise`, `dark_spot`, `cut`, `crack`, `discoloration`, `pest_damage`.",
                "- **Ambiguous images:** If a blemish or image is unclear, draw/tag `ambiguous` (or check the CVAT `ambiguous` attribute) instead of guessing — the converter automatically routes it to `data/manifests/annotation_review.csv`.",
                "- **After annotating:**",
                f"  - CVAT (COCO 1.0 JSON): `python training/convert_coco_to_yolo_seg.py --coco-json <export.json> --images-dir {images_out} --source-name {batch_name} --source-url <url> --license \"CC BY 4.0\" --mode staging --quarantine-invalid`",
                f"  - Labelme JSONs: `python training/convert_labelme_to_yolo_seg.py --input-dir {images_out} --mode staging --source-name {batch_name} --url <url> --license \"CC BY 4.0\" --quarantine-invalid`",
                "  - QA preview: `python training/validate_annotations.py && python training/preview_annotations.py --count 50`",
                "",
            ]
        ),
        encoding="utf-8",
    )

    summary = {
        "batch_name": batch_name,
        "batch_dir": str(batch_dir),
        "images_dir": str(images_out),
        "packaged_images": len(batch_rows),
        "cvat_labels_json": str(cvat_schema_path),
        "labelme_labels_txt": str(labelme_labels_path),
        "batch_manifest_csv": str(batch_manifest_path),
        "review_checklist_md": str(checklist_path),
    }
    write_json(batch_dir / "batch_summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package unlabeled licensed Apple RGB images into a CVAT/Labelme polygon annotation batch."
    )
    parser.add_argument("--batch-name", required=True, help="Output folder name under artifacts/annotation_batches/.")
    parser.add_argument("--max-images", type=int, default=100, help="Maximum images per annotation batch (0 = all).")
    parser.add_argument("--source", default="", help="Optional source_dataset filter.")
    parser.add_argument(
        "--include-freshness-pool",
        action="store_true",
        help="Also allow packaging staged licensed freshness RGB images for manual defect polygon annotation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = prepare_annotation_batch(
        batch_name=args.batch_name,
        max_images=args.max_images,
        source_filter=args.source,
        include_freshness_pool=args.include_freshness_pool,
        data_dir=DATA_DIR,
        manifest_dir=MANIFEST_DIR,
        artifacts_dir=ARTIFACTS_DIR,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
