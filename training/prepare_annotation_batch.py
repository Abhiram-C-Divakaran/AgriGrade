from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
from PIL import Image

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.data_utils import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DEFECT_CLASSES,
    MANIFEST_DIR,
    phash_file,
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
    "part",
    "batch_filename",
    "image_id",
    "original_filename",
    "source_dataset",
    "license",
    "width",
    "height",
    "sharpness_var",
    "impulse_noise_ratio",
    "sha256",
    "perceptual_hash",
    "source_hint_label",
    "annotation_status",
]

PRESCREEN_EXCLUSION_FIELDS = [
    "image_id",
    "original_filename",
    "source_dataset",
    "path",
    "reason",
    "detail",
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
    schema.append(
        {
            "name": "ambiguous",
            "color": CLASS_HEX_COLORS["ambiguous"],
            "type": "polygon",
            "attributes": [],
        }
    )
    return schema


def _measure_image_quality(path: Path) -> tuple[int, int, float, float]:
    """Return (width, height, laplacian_sharpness_var, impulse_noise_ratio) using pure NumPy."""
    with Image.open(path) as opened:
        rgb = opened.convert("RGB")
        width, height = rgb.size
        gray = np.asarray(
            rgb.convert("L").resize((256, 256), resample=Image.Resampling.BILINEAR),
            dtype=np.float64,
        )
        # Measure salt-and-pepper synthetic impulse spikes on native resolution (capped at 512px)
        probe_gray = np.asarray(
            rgb.convert("L") if max(width, height) <= 512 else rgb.convert("L").resize((512, 512), resample=Image.Resampling.NEAREST),
            dtype=np.float64,
        )

    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    sharpness = float(np.var(lap))

    # Isolated pure-black/pure-white pixels deviating strongly from their 4-neighbor average indicate
    # synthetic salt-and-pepper augmentation (e.g., Roboflow noise transforms).
    center = probe_gray[1:-1, 1:-1]
    neighbor_avg = 0.25 * (
        probe_gray[:-2, 1:-1]
        + probe_gray[2:, 1:-1]
        + probe_gray[1:-1, :-2]
        + probe_gray[1:-1, 2:]
    )
    extreme_pixel = (center <= 5.0) | (center >= 250.0)
    isolated_spike = extreme_pixel & (np.abs(center - neighbor_avg) >= 65.0)
    impulse_ratio = float(np.mean(isolated_spike)) if center.size else 0.0
    return width, height, round(sharpness, 2), round(impulse_ratio, 5)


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


def _write_checklist(path: Path, batch_label: str, image_count: int, images_dir: Path) -> None:
    path.write_text(
        "\n".join(
            [
                f"# Annotation Batch Checklist — `{batch_label}`",
                "",
                f"- **Images packaged:** {image_count} (human annotation status: `PENDING — NOT YET ANNOTATED`)",
                "- **Required foreground mask:** Every image MUST include at least one `apple` (class 0) polygon excluding hands, trays, backgrounds, and shadows. If multiple apples appear in one frame, trace each visible apple.",
                "- **Polygon tool only:** NEVER use bounding boxes / rectangles. Use CVAT Polygon (`cvat_labels.json`) or Labelme Polygon (`labelme images --labels labelme_labels.txt --nodata`).",
                "- **Exact 9 classes (must match `training/apple_defects.yaml`):** `0: apple`, `1: rot`, `2: mold`, `3: bruise`, `4: dark_spot`, `5: cut`, `6: crack`, `7: discoloration`, `8: pest_damage`.",
                "- **Multiple polygons & non-guessing:** Draw separate polygons per distinct defect region. Do NOT label invisible or guessed defects.",
                "- **Ambiguous images:** Tag unclear, heavily occluded, or borderline images with `ambiguous` (or CVAT `ambiguous=true`) — the converter automatically routes them to `data/manifests/annotation_review.csv`.",
                "- **Return-trip import & QA commands (after human annotation is complete):**",
                f"  - CVAT (COCO 1.0 JSON): `python training/convert_coco_to_yolo_seg.py --coco-json <export.json> --images-dir {images_dir} --source-name {batch_label} --source-url <url> --license \"CC BY 4.0\" --mode staging --quarantine-invalid`",
                f"  - Labelme JSONs: `python training/convert_labelme_to_yolo_seg.py --input-dir {images_dir} --mode staging --source-name {batch_label} --url <url> --license \"CC BY 4.0\" --quarantine-invalid`",
                "  - Split & validate: `python training/split_dataset.py --task defects --seed 42 && python training/validate_annotations.py && python training/preview_annotations.py --count 50`",
                "  - Readiness gate: `python training/defect_acquisition_plan.py && python training/prepare_all_data.py`",
                "",
            ]
        ),
        encoding="utf-8",
    )


def prepare_annotation_batch(
    batch_name: str,
    max_images: int = 100,
    source_filter: str = "",
    include_freshness_pool: bool = False,
    chunk_size: int = 0,
    min_resolution: int = 0,
    min_sharpness: float = 0.0,
    max_impulse_noise_ratio: float = 1.0,
    dedup_phash_threshold: int = -1,
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Pre-screen and package unlabeled licensed RGB images into CVAT/Labelme polygon annotation tasks."""
    resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
    manifest = read_manifest(resolved_manifest_dir / "apple_dataset_manifest.csv")

    allowed_tasks = {"defects", "freshness"} if include_freshness_pool else {"defects"}
    candidates: list[dict[str, Any]] = []
    exclusions: list[dict[str, str]] = []
    seen_sha: set[str] = set()
    kept_phashes: list[tuple[str, int]] = []

    def _log_excl(row: dict[str, str], img_ref: str, reason: str, detail: str) -> None:
        exclusions.append(
            {
                "image_id": row.get("image_id", ""),
                "original_filename": row.get("original_filename", ""),
                "source_dataset": row.get("source_dataset", ""),
                "path": img_ref,
                "reason": reason,
                "detail": detail,
            }
        )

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

        img_path = _resolve_manifest_image(row, data_dir)
        if img_path is None:
            _log_excl(row, row.get("current_path", ""), "missing_file", "Staged image path not found on disk.")
            continue

        sha = row.get("sha256", "").strip()
        if sha and sha in seen_sha:
            _log_excl(row, str(img_path), "exact_duplicate", f"sha256={sha}")
            continue

        try:
            width, height, sharpness, impulse_ratio = _measure_image_quality(img_path)
            phash_hex = row.get("perceptual_hash", "").strip() or phash_file(img_path)
            phash_int = int(phash_hex, 16)
        except Exception as exc:
            _log_excl(row, str(img_path), "decode_error", str(exc))
            continue

        if min_resolution > 0 and min(width, height) < min_resolution:
            _log_excl(
                row,
                str(img_path),
                "below_min_resolution",
                f"{width}x{height} < min_resolution={min_resolution}",
            )
            continue

        if min_sharpness > 0.0 and sharpness < min_sharpness:
            _log_excl(
                row,
                str(img_path),
                "low_sharpness_blur",
                f"sharpness_var={sharpness} < min_sharpness={min_sharpness}",
            )
            continue

        if max_impulse_noise_ratio < 1.0 and impulse_ratio > max_impulse_noise_ratio:
            _log_excl(
                row,
                str(img_path),
                "synthetic_impulse_noise",
                f"impulse_noise_ratio={impulse_ratio} > max={max_impulse_noise_ratio} (likely Roboflow salt-and-pepper augmentation)",
            )
            continue

        if dedup_phash_threshold >= 0:
            near_match = next(
                (
                    (kept_id, (phash_int ^ kept_int).bit_count())
                    for kept_id, kept_int in kept_phashes
                    if (phash_int ^ kept_int).bit_count() <= dedup_phash_threshold
                ),
                None,
            )
            if near_match is not None:
                _log_excl(
                    row,
                    str(img_path),
                    "near_duplicate_prescreened",
                    f"pHash distance={near_match[1]} <= {dedup_phash_threshold} vs {near_match[0]}",
                )
                continue

        if sha:
            seen_sha.add(sha)
        img_id = row.get("image_id", img_path.stem).strip() or img_path.stem
        kept_phashes.append((img_id, phash_int))
        candidates.append(
            {
                "row": row,
                "path": img_path,
                "image_id": img_id,
                "width": width,
                "height": height,
                "sharpness": sharpness,
                "impulse_ratio": impulse_ratio,
                "phash": phash_hex,
            }
        )
        if max_images > 0 and len(candidates) >= max_images:
            break

    batch_dir = artifacts_dir / "annotation_batches" / batch_name
    batch_dir.mkdir(parents=True, exist_ok=True)
    schema_text = json.dumps(build_cvat_label_schema(), indent=2) + "\n"
    labelme_text = "\n".join(list(DEFECT_CLASSES) + ["ambiguous"]) + "\n"

    all_batch_rows: list[dict[str, str]] = []
    parts_meta: list[dict[str, Any]] = []

    if chunk_size > 0 and candidates:
        chunks = [candidates[i : i + chunk_size] for i in range(0, len(candidates), chunk_size)]
        for part_idx, chunk in enumerate(chunks, start=1):
            part_name = f"part_{part_idx:02d}"
            part_dir = batch_dir / part_name
            part_images = part_dir / "images"
            part_images.mkdir(parents=True, exist_ok=True)
            part_rows: list[dict[str, str]] = []
            for item in chunk:
                row = item["row"]
                src_img: Path = item["path"]
                batch_fname = f"{item['image_id']}{src_img.suffix.lower()}"
                dest_img = part_images / batch_fname
                if not dest_img.exists():
                    shutil.copy2(src_img, dest_img)
                entry = {
                    "part": part_name,
                    "batch_filename": batch_fname,
                    "image_id": item["image_id"],
                    "original_filename": row.get("original_filename", src_img.name),
                    "source_dataset": row.get("source_dataset", ""),
                    "license": row.get("license", ""),
                    "width": str(item["width"]),
                    "height": str(item["height"]),
                    "sharpness_var": str(item["sharpness"]),
                    "impulse_noise_ratio": str(item["impulse_ratio"]),
                    "sha256": row.get("sha256", ""),
                    "perceptual_hash": item["phash"],
                    "source_hint_label": row.get("freshness_label", "") or "unlabeled_rgb_pool",
                    "annotation_status": "pending_polygon_annotation",
                }
                part_rows.append(entry)
                all_batch_rows.append(entry)
            (part_dir / "cvat_labels.json").write_text(schema_text, encoding="utf-8")
            (part_dir / "labelme_labels.txt").write_text(labelme_text, encoding="utf-8")
            write_csv(part_dir / "batch_manifest.csv", part_rows, BATCH_MANIFEST_FIELDS)
            _write_checklist(part_dir / "REVIEW_CHECKLIST.md", f"{batch_name}_{part_name}", len(part_rows), part_images)
            parts_meta.append(
                {
                    "part": part_name,
                    "dir": str(part_dir),
                    "images_dir": str(part_images),
                    "image_count": len(part_rows),
                }
            )
        images_out = batch_dir / "part_01" / "images"
    else:
        images_out = batch_dir / "images"
        images_out.mkdir(parents=True, exist_ok=True)
        for item in candidates:
            row = item["row"]
            src_img = item["path"]
            batch_fname = f"{item['image_id']}{src_img.suffix.lower()}"
            dest_img = images_out / batch_fname
            if not dest_img.exists():
                shutil.copy2(src_img, dest_img)
            all_batch_rows.append(
                {
                    "part": "single",
                    "batch_filename": batch_fname,
                    "image_id": item["image_id"],
                    "original_filename": row.get("original_filename", src_img.name),
                    "source_dataset": row.get("source_dataset", ""),
                    "license": row.get("license", ""),
                    "width": str(item["width"]),
                    "height": str(item["height"]),
                    "sharpness_var": str(item["sharpness"]),
                    "impulse_noise_ratio": str(item["impulse_ratio"]),
                    "sha256": row.get("sha256", ""),
                    "perceptual_hash": item["phash"],
                    "source_hint_label": row.get("freshness_label", "") or "unlabeled_rgb_pool",
                    "annotation_status": "pending_polygon_annotation",
                }
            )

    cvat_schema_path = batch_dir / "cvat_labels.json"
    cvat_schema_path.write_text(schema_text, encoding="utf-8")

    labelme_labels_path = batch_dir / "labelme_labels.txt"
    labelme_labels_path.write_text(labelme_text, encoding="utf-8")

    batch_manifest_path = batch_dir / "batch_manifest.csv"
    write_csv(batch_manifest_path, all_batch_rows, BATCH_MANIFEST_FIELDS)

    prescreen_excl_path = batch_dir / "batch_prescreening_exclusions.csv"
    write_csv(prescreen_excl_path, exclusions, PRESCREEN_EXCLUSION_FIELDS)

    checklist_path = batch_dir / "REVIEW_CHECKLIST.md"
    _write_checklist(checklist_path, batch_name, len(all_batch_rows), images_out)

    summary = {
        "batch_name": batch_name,
        "batch_dir": str(batch_dir),
        "images_dir": str(images_out),
        "human_annotation_completed": False,
        "packaged_images": len(all_batch_rows),
        "prescreened_excluded_images": len(exclusions),
        "parts": parts_meta,
        "prescreening_config": {
            "chunk_size": chunk_size,
            "min_resolution": min_resolution,
            "min_sharpness": min_sharpness,
            "max_impulse_noise_ratio": max_impulse_noise_ratio,
            "dedup_phash_threshold": dedup_phash_threshold,
        },
        "cvat_labels_json": str(cvat_schema_path),
        "labelme_labels_txt": str(labelme_labels_path),
        "batch_manifest_csv": str(batch_manifest_path),
        "prescreening_exclusions_csv": str(prescreen_excl_path),
        "review_checklist_md": str(checklist_path),
    }
    write_json(batch_dir / "batch_summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pre-screen and package unlabeled licensed Apple RGB images into CVAT/Labelme polygon batches."
    )
    parser.add_argument("--batch-name", required=True, help="Output folder name under artifacts/annotation_batches/.")
    parser.add_argument("--max-images", type=int, default=100, help="Maximum images to package (0 = all).")
    parser.add_argument("--source", default="", help="Optional source_dataset filter.")
    parser.add_argument(
        "--include-freshness-pool",
        action="store_true",
        help="Allow packaging staged licensed freshness RGB images for manual defect polygon annotation.",
    )
    parser.add_argument("--chunk-size", type=int, default=0, help="Split into manageable parts of N images (e.g., 50).")
    parser.add_argument("--min-resolution", type=int, default=0, help="Exclude images smaller than N px on shortest side.")
    parser.add_argument("--min-sharpness", type=float, default=0.0, help="Exclude blurry images below Laplacian variance.")
    parser.add_argument(
        "--max-impulse-noise-ratio",
        type=float,
        default=1.0,
        help="Exclude synthetic salt-and-pepper augmented images above impulse spike ratio (recommended: 0.002).",
    )
    parser.add_argument(
        "--dedup-phash-threshold",
        type=int,
        default=-1,
        help="Skip near-duplicate images within pHash Hamming distance <= threshold (recommended: 6; -1 disables).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = prepare_annotation_batch(
        batch_name=args.batch_name,
        max_images=args.max_images,
        source_filter=args.source,
        include_freshness_pool=args.include_freshness_pool,
        chunk_size=args.chunk_size,
        min_resolution=args.min_resolution,
        min_sharpness=args.min_sharpness,
        max_impulse_noise_ratio=args.max_impulse_noise_ratio,
        dedup_phash_threshold=args.dedup_phash_threshold,
        data_dir=DATA_DIR,
        manifest_dir=MANIFEST_DIR,
        artifacts_dir=ARTIFACTS_DIR,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
