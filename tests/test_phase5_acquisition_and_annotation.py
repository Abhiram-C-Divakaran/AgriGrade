from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from training import (
    convert_coco_to_yolo_seg,
    convert_labelme_to_yolo_seg,
    data_utils,
    deduplicate,
    defect_acquisition_plan,
    import_dataset,
    prepare_all_data,
    prepare_annotation_batch,
    split_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_distinct_image(path: Path, seed: int, size: tuple[int, int] = (160, 160)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    grid = rng.integers(30, 225, size=(8, 8, 3), dtype=np.uint8)
    img = Image.fromarray(grid, mode="RGB").resize(size, resample=Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(img)
    draw.ellipse([20, 20, size[0] - 20, size[1] - 20], fill=(int(rng.integers(150, 240)), 50, 50))
    img.save(path, format="JPEG")
    return path


def test_verified_dataset_catalog_schema_and_exclusions() -> None:
    catalog_path = REPO_ROOT / "data" / "manifests" / "verified_dataset_catalog.json"
    assert catalog_path.is_file()
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))

    assert catalog["catalog_version"]
    assert len(catalog["sources"]) >= 5
    for src in catalog["sources"]:
        assert src["dataset_id"]
        assert src["source_url"].startswith("http")
        assert src["license"]
        assert src["annotation_type"] in data_utils.ANNOTATION_TYPES
        assert "restrictions_and_limitations" in src

    excluded_urls = {item["source_url"] for item in catalog["excluded_sources"]}
    assert "https://github.com/cidis-vision/apple-defects" in excluded_urls
    assert any("CC BY-NC-ND" in item["license"] for item in catalog["excluded_sources"])


def test_coco_and_labelme_quarantine_logs_all_exclusions_and_flags_ambiguous_review(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    artifacts_dir = tmp_path / "artifacts"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir, artifacts_dir=artifacts_dir)

    # --- 1. CVAT / COCO quarantine test (valid + bbox-only + missing-apple + exact dup + ambiguous) ---
    coco_imgs = tmp_path / "coco_imgs"
    img_ok = _make_distinct_image(coco_imgs / "ok.jpg", seed=5001)
    img_dup = coco_imgs / "ok_dup.jpg"
    img_dup.write_bytes(img_ok.read_bytes())
    _make_distinct_image(coco_imgs / "bbox_bad.jpg", seed=5002)
    _make_distinct_image(coco_imgs / "no_apple.jpg", seed=5003)
    _make_distinct_image(coco_imgs / "ambig.jpg", seed=5004)

    coco_payload = {
        "images": [
            {"id": 1, "file_name": "ok.jpg", "width": 160, "height": 160},
            {"id": 2, "file_name": "ok_dup.jpg", "width": 160, "height": 160},
            {"id": 3, "file_name": "bbox_bad.jpg", "width": 160, "height": 160},
            {"id": 4, "file_name": "no_apple.jpg", "width": 160, "height": 160},
            {"id": 5, "file_name": "ambig.jpg", "width": 160, "height": 160},
        ],
        "categories": [
            {"id": 1, "name": "apple"},
            {"id": 2, "name": "rot"},
            {"id": 3, "name": "ambiguous"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "segmentation": [[10, 10, 150, 10, 150, 150, 10, 150]]},
            {"id": 2, "image_id": 1, "category_id": 2, "segmentation": [[40, 40, 80, 40, 80, 80, 40, 80]]},
            {"id": 3, "image_id": 2, "category_id": 1, "segmentation": [[10, 10, 150, 10, 150, 150, 10, 150]]},
            {"id": 4, "image_id": 3, "category_id": 1, "bbox": [10, 10, 100, 100], "segmentation": []},
            {"id": 5, "image_id": 4, "category_id": 2, "segmentation": [[40, 40, 80, 40, 80, 80, 40, 80]]},
            {"id": 6, "image_id": 5, "category_id": 1, "segmentation": [[10, 10, 150, 10, 150, 150, 10, 150]]},
            {"id": 7, "image_id": 5, "category_id": 3, "segmentation": [[30, 30, 60, 30, 60, 60, 30, 60]]},
        ],
    }
    coco_json = tmp_path / "cvat.json"
    coco_json.write_text(json.dumps(coco_payload), encoding="utf-8")

    coco_res = convert_coco_to_yolo_seg.convert_coco_to_yolo_seg(
        coco_json=coco_json,
        images_dir=coco_imgs,
        source_name="cvat_quarantine",
        source_url="https://example.org/cvat-q",
        source_license="CC BY 4.0",
        mode="staging",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        quarantine_invalid=True,
    )
    assert coco_res["converted_images"] == 1
    assert coco_res["excluded_count"] == 4
    assert coco_res["ambiguous_flagged_count"] == 1

    excl_rows = data_utils.read_csv(Path(coco_res["exclusions_report"]))
    excl_reasons = {r["reason"] for r in excl_rows}
    assert excl_reasons == {
        "exact_duplicate",
        "bbox_or_rle_not_polygon",
        "missing_apple_polygon",
        "ambiguous_flagged_for_review",
    }

    review_rows = data_utils.read_csv(Path(coco_res["annotation_review_queue"]))
    assert len(review_rows) == 1
    assert review_rows[0]["review_status"] == "pending"

    # --- 2. Labelme quarantine test (valid + rectangle + flags.ambiguous) ---
    lm_dir = tmp_path / "labelme_q"
    _make_distinct_image(lm_dir / "lm_ok.jpg", seed=5101)
    (lm_dir / "lm_ok.json").write_text(
        json.dumps(
            {
                "imagePath": "lm_ok.jpg",
                "shapes": [
                    {"label": "apple", "shape_type": "polygon", "points": [[10, 10], [150, 10], [150, 150], [10, 150]]},
                    {"label": "bruise", "shape_type": "polygon", "points": [[30, 30], [70, 30], [70, 70], [30, 70]]},
                ],
            }
        ),
        encoding="utf-8",
    )
    _make_distinct_image(lm_dir / "lm_rect.jpg", seed=5102)
    (lm_dir / "lm_rect.json").write_text(
        json.dumps(
            {
                "imagePath": "lm_rect.jpg",
                "shapes": [
                    {"label": "apple", "shape_type": "rectangle", "points": [[10, 10], [150, 150]]},
                ],
            }
        ),
        encoding="utf-8",
    )
    _make_distinct_image(lm_dir / "lm_ambig.jpg", seed=5103)
    (lm_dir / "lm_ambig.json").write_text(
        json.dumps(
            {
                "imagePath": "lm_ambig.jpg",
                "flags": {"ambiguous": True},
                "shapes": [
                    {"label": "apple", "shape_type": "polygon", "points": [[10, 10], [150, 10], [150, 150], [10, 150]]},
                ],
            }
        ),
        encoding="utf-8",
    )

    lm_res = convert_labelme_to_yolo_seg.stage_labelme_to_manifest(
        input_dir=lm_dir,
        source_name="labelme_quarantine",
        source_url="https://example.org/lm-q",
        source_license="CC BY 4.0",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        quarantine_invalid=True,
    )
    assert lm_res["converted_images"] == 1
    assert lm_res["excluded_count"] == 2
    assert lm_res["ambiguous_flagged_count"] == 1

    # Readiness gate MUST flag the 2 pending ambiguous annotations as a blocker
    readiness = prepare_all_data.evaluate_dataset_readiness(
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        artifacts_dir=artifacts_dir,
        auto_split=False,
    )
    assert readiness["ready_for_training"] is False
    assert readiness["validation_checks"]["pending_annotation_review"] == 2
    assert readiness["validation_checks"]["excluded_annotations_logged"] == 6
    assert any("ambiguous defect annotation" in b.lower() for b in readiness["blockers"])


def test_prepare_annotation_batch_generates_cvat_labelme_and_checklist(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    artifacts_dir = tmp_path / "artifacts"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir, artifacts_dir=artifacts_dir)

    raw_pool = tmp_path / "raw_pool"
    for i in range(4):
        _make_distinct_image(raw_pool / f"apple_{i}.jpg", seed=5200 + i)

    import_dataset.import_external_dataset(
        source=raw_pool,
        name="ccby_pool",
        task="defects",
        source_url="https://example.org/ccby-pool",
        license_name="CC BY 4.0",
        annotation_type="classification_only",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    batch = prepare_annotation_batch.prepare_annotation_batch(
        batch_name="batch_001",
        max_images=3,
        source_filter="ccby_pool",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        artifacts_dir=artifacts_dir,
    )
    assert batch["packaged_images"] == 3
    cvat_schema = json.loads(Path(batch["cvat_labels_json"]).read_text(encoding="utf-8"))
    schema_names = [entry["name"] for entry in cvat_schema]
    assert schema_names == list(data_utils.DEFECT_CLASSES) + ["ambiguous"]
    assert all(entry["type"] == "polygon" for entry in cvat_schema)

    labelme_labels = Path(batch["labelme_labels_txt"]).read_text(encoding="utf-8").splitlines()
    assert labelme_labels == list(data_utils.DEFECT_CLASSES) + ["ambiguous"]
    assert len(data_utils.read_csv(Path(batch["batch_manifest_csv"]))) == 3
    assert Path(batch["review_checklist_md"]).is_file()


def test_phase5_defect_acquisition_report_separates_actual_verified_from_targets(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    artifacts_dir = tmp_path / "artifacts"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir, artifacts_dir=artifacts_dir)

    # 1. Import 2 classification-only defect RGB pool images (unlabeled)
    cls_pool = tmp_path / "cls_pool"
    for i in range(2):
        _make_distinct_image(cls_pool / f"pool_{i}.jpg", seed=5300 + i)
    import_dataset.import_external_dataset(
        source=cls_pool,
        name="raw_cls_pool",
        task="defects",
        source_url="https://example.org/raw-cls",
        license_name="CC BY 4.0",
        annotation_type="classification_only",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    # 2. Import 3 CVAT polygon-annotated defect images and split them across train/val/test
    cvat_imgs = tmp_path / "cvat_imgs"
    images = []
    annotations = []
    ann_id = 1
    for i in range(3):
        fname = f"seg_{i}.jpg"
        _make_distinct_image(cvat_imgs / fname, seed=5400 + i)
        images.append({"id": i + 1, "file_name": fname, "width": 160, "height": 160})
        annotations.append(
            {"id": ann_id, "image_id": i + 1, "category_id": 1, "segmentation": [[10, 10, 150, 10, 150, 150, 10, 150]]}
        )
        ann_id += 1
        annotations.append(
            {"id": ann_id, "image_id": i + 1, "category_id": 2, "segmentation": [[40, 40, 80, 40, 80, 80, 40, 80]]}
        )
        ann_id += 1
    coco_json = tmp_path / "cvat_ok.json"
    coco_json.write_text(
        json.dumps(
            {
                "images": images,
                "categories": [{"id": 1, "name": "apple"}, {"id": 2, "name": "rot"}],
                "annotations": annotations,
            }
        ),
        encoding="utf-8",
    )
    convert_coco_to_yolo_seg.convert_coco_to_yolo_seg(
        coco_json=coco_json,
        images_dir=cvat_imgs,
        source_name="cvat_real",
        source_url="https://example.org/cvat-real",
        source_license="CC BY 4.0",
        mode="staging",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )
    deduplicate.run_deduplication(data_dir=data_dir, manifest_dir=manifest_dir)
    split_dataset.split_staged_datasets(task="defects", seed=42, data_dir=data_dir, manifest_dir=manifest_dir)

    plan = defect_acquisition_plan.generate_defect_acquisition_plan(
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        artifacts_dir=artifacts_dir,
        include_readiness_gate=True,
    )
    assert plan["defect_dataset_ready"] is False
    assert plan["overall_dataset_ready_for_training"] is False
    assert plan["actual_verified_data"]["manifest_total_images"] == 5
    assert plan["actual_verified_data"]["unlabeled_defect_images_in_manifest"] == 2
    assert plan["actual_verified_data"]["annotated_defect_images_in_manifest"] == 3
    assert plan["actual_verified_data"]["polygon_annotated_images_per_class"]["apple"] == 3
    assert plan["actual_verified_data"]["polygon_annotated_images_per_class"]["rot"] == 3
    assert plan["actual_verified_data"]["polygon_annotated_images_per_class"]["mold"] == 0
    assert plan["split_distribution"]["processed_defect_images"] == {"train": 1, "val": 1, "test": 1}
    assert len(plan["registered_sources_provenance"]) == 2
    assert len(plan["readiness_blockers"]) > 0
    assert Path(plan["json_path"]).is_file()
    assert Path(plan["markdown_path"]).is_file()
    md_text = Path(plan["markdown_path"]).read_text(encoding="utf-8")
    assert "Actual Verified Data vs Targets" in md_text
    assert "Remaining Readiness Blockers" in md_text
