from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ml_backend import analyzer
from training import (
    annotation_audit,
    convert_coco_to_yolo_seg,
    data_utils,
    evaluate_defects,
    import_dataset,
    prepare_annotation_batch,
    preview_annotations,
    validate_annotations,
    validate_real_world,
)


def _make_clean_image(path: Path, seed: int, size: tuple[int, int] = (480, 480)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    grid = rng.integers(35, 220, size=(12, 12, 3), dtype=np.uint8)
    img = Image.fromarray(grid, mode="RGB").resize(size, resample=Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(img)
    draw.ellipse([60, 60, size[0] - 60, size[1] - 60], fill=(190, 50, 45), outline=(120, 30, 30), width=4)
    img.save(path, format="JPEG", quality=92)
    return path


def _make_impulse_noise_image(path: Path, seed: int, size: tuple[int, int] = (480, 480)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    arr = np.full((size[1], size[0], 3), (150, 75, 70), dtype=np.uint8)
    # Inject synthetic 3% Roboflow-style salt-and-pepper pixels
    mask = rng.random((size[1], size[0]))
    arr[mask < 0.015] = 0
    arr[(mask >= 0.015) & (mask < 0.03)] = 255
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")
    return path


def test_prepare_annotation_batch_prescreens_noise_lowres_phash_and_chunks(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    artifacts_dir = tmp_path / "artifacts"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir, artifacts_dir=artifacts_dir)

    raw_src = tmp_path / "raw_pool"
    clean_0 = _make_clean_image(raw_src / "clean_0.jpg", seed=6001, size=(480, 480))
    _make_clean_image(raw_src / "clean_1.jpg", seed=6002, size=(480, 480))
    _make_clean_image(raw_src / "clean_2.jpg", seed=6003, size=(480, 480))
    # Near-duplicate recompressed copy of clean_0
    with Image.open(clean_0) as opened:
        opened.save(raw_src / "clean_0_near.jpg", format="JPEG", quality=55)
    # Below min_resolution (200x200 < 400)
    _make_clean_image(raw_src / "low_res.jpg", seed=6004, size=(200, 200))
    # Synthetic salt-and-pepper noise image
    _make_impulse_noise_image(raw_src / "noisy_roboflow.png", seed=6005, size=(480, 480))

    import_dataset.import_external_dataset(
        source=raw_src,
        name="mixed_pool",
        task="defects",
        source_url="https://example.org/mixed",
        license_name="CC BY 4.0",
        annotation_type="classification_only",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    batch = prepare_annotation_batch.prepare_annotation_batch(
        batch_name="chunked_prescreen",
        max_images=0,
        source_filter="mixed_pool",
        chunk_size=2,
        min_resolution=400,
        max_impulse_noise_ratio=0.002,
        dedup_phash_threshold=6,
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        artifacts_dir=artifacts_dir,
    )

    assert batch["human_annotation_completed"] is False
    assert batch["packaged_images"] == 3
    assert batch["prescreened_excluded_images"] == 3
    assert len(batch["parts"]) == 2
    assert batch["parts"][0]["image_count"] == 2
    assert batch["parts"][1]["image_count"] == 1

    excl_reasons = {
        r["reason"] for r in data_utils.read_csv(Path(batch["prescreening_exclusions_csv"]))
    }
    assert excl_reasons == {"below_min_resolution", "synthetic_impulse_noise", "near_duplicate_prescreened"}
    assert (Path(batch["parts"][0]["dir"]) / "cvat_labels.json").is_file()
    assert (Path(batch["parts"][0]["dir"]) / "REVIEW_CHECKLIST.md").is_file()


def test_validate_annotations_detects_duplicate_conflicting_degenerate_and_bbox_like(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "apple_defects"
    artifacts_dir = tmp_path / "artifacts"

    # 1. Duplicate identical polygon + conflicting class on identical polygon + degenerate zero-area line
    _make_clean_image(dataset_root / "images" / "train" / "bad_poly.jpg", seed=6101, size=(160, 160))
    bad_lbl = dataset_root / "labels" / "train" / "bad_poly.txt"
    bad_lbl.parent.mkdir(parents=True, exist_ok=True)
    bad_lbl.write_text(
        "0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n"
        "1 0.2 0.2 0.4 0.25 0.35 0.45\n"
        "1 0.2 0.2 0.4 0.25 0.35 0.45\n"  # duplicate identical polygon
        "3 0.2 0.2 0.4 0.25 0.35 0.45\n"  # conflicting class on same polygon
        "4 0.5 0.5 0.6 0.6 0.7 0.7\n",     # collinear zero-area degenerate polygon
        encoding="utf-8",
    )

    errors, _counts, _warnings = validate_annotations.validate_label_detailed(bad_lbl)
    joined = " | ".join(errors).lower()
    assert "duplicate identical polygon" in joined
    assert "conflicting class" in joined
    assert "degenerate zero-area" in joined

    # 2. Axis-aligned 4-point rectangle defect produces a bbox-like QA warning (while valid polygon passes cleanly)
    _make_clean_image(dataset_root / "images" / "val" / "rect_warn.jpg", seed=6102, size=(160, 160))
    warn_lbl = dataset_root / "labels" / "val" / "rect_warn.txt"
    warn_lbl.parent.mkdir(parents=True, exist_ok=True)
    warn_lbl.write_text(
        "0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n"
        "3 0.25 0.25 0.45 0.25 0.45 0.45 0.25 0.45\n",
        encoding="utf-8",
    )
    val_errs, _val_cnts, val_warns = validate_annotations.validate_label_detailed(warn_lbl)
    assert val_errs == []
    assert len(val_warns) == 1
    assert "axis-aligned rectangle" in val_warns[0]

    summary = validate_annotations.validate_yolo_annotations(dataset_root=dataset_root, artifacts_dir=artifacts_dir)
    assert summary["valid"] is False
    assert summary["bbox_like_warning_count"] == 1


def test_preview_annotations_qa_checklist_and_audit_trail(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    artifacts_dir = tmp_path / "artifacts"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir, artifacts_dir=artifacts_dir)

    # Run CVAT quarantine import -> verify audit trail captures accepted, quarantined, and ambiguous_review
    imgs_dir = tmp_path / "cvat_imgs"
    _make_clean_image(imgs_dir / "ok.jpg", seed=6201, size=(160, 160))
    _make_clean_image(imgs_dir / "bbox.jpg", seed=6202, size=(160, 160))
    _make_clean_image(imgs_dir / "ambig.jpg", seed=6203, size=(160, 160))

    coco_json = tmp_path / "cvat.json"
    coco_json.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "ok.jpg", "width": 160, "height": 160},
                    {"id": 2, "file_name": "bbox.jpg", "width": 160, "height": 160},
                    {"id": 3, "file_name": "ambig.jpg", "width": 160, "height": 160},
                ],
                "categories": [
                    {"id": 1, "name": "apple"},
                    {"id": 2, "name": "rot"},
                    {"id": 3, "name": "ambiguous"},
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1, "segmentation": [[10, 10, 150, 10, 150, 150, 10, 150]]},
                    {"id": 2, "image_id": 1, "category_id": 2, "segmentation": [[30, 30, 70, 35, 65, 75, 25, 65]]},
                    {"id": 3, "image_id": 2, "category_id": 1, "bbox": [10, 10, 100, 100], "segmentation": []},
                    {"id": 4, "image_id": 3, "category_id": 3, "segmentation": [[20, 20, 50, 20, 50, 50]]},
                ],
            }
        ),
        encoding="utf-8",
    )

    res = convert_coco_to_yolo_seg.convert_coco_to_yolo_seg(
        coco_json=coco_json,
        images_dir=imgs_dir,
        source_name="audit_batch",
        source_url="https://example.org/audit",
        source_license="CC BY 4.0",
        mode="staging",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        quarantine_invalid=True,
    )
    assert Path(res["audit_trail_path"]).is_file()
    trail_counts = annotation_audit.summarize_annotation_audit_trail(manifest_dir=manifest_dir)
    assert trail_counts["accepted"] == 1
    assert trail_counts["quarantined"] == 1
    assert trail_counts["ambiguous_review"] == 1

    # Preview QA checklist creation & human sign-off preservation
    ds_root = tmp_path / "preview_ds"
    _make_clean_image(ds_root / "images" / "train" / "sample.jpg", seed=6204, size=(160, 160))
    lbl = ds_root / "labels" / "train" / "sample.txt"
    lbl.parent.mkdir(parents=True, exist_ok=True)
    lbl.write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n1 0.3 0.3 0.6 0.35 0.55 0.65\n", encoding="utf-8")

    p1 = preview_annotations.generate_annotation_previews(dataset_root=ds_root, count=5, artifacts_dir=artifacts_dir)
    assert p1["generated"] == 1
    assert p1["pending_human_qa"] == 1
    qa_csv = Path(p1["qa_checklist_csv"])
    rows = data_utils.read_csv(qa_csv)
    rows[0]["qa_status"] = "qa_approved"
    rows[0]["reviewer"] = "qa_lead"
    data_utils.write_csv(qa_csv, rows, preview_annotations.PREVIEW_QA_FIELDS)

    p2 = preview_annotations.generate_annotation_previews(dataset_root=ds_root, count=5, artifacts_dir=artifacts_dir)
    assert p2["pending_human_qa"] == 0


def test_evaluate_defects_fp_fn_and_real_world_latency_telemetry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1. Confusion matrix TP/FP/FN derivation (2 classes + background)
    names = {0: "apple", 1: "rot"}
    cm = [
        [18.0, 1.0, 2.0],  # predicted apple: 18 TP, 3 FP
        [0.0, 10.0, 1.0],  # predicted rot: 10 TP, 1 FP
        [2.0, 4.0, 0.0],   # predicted background (missed FN: 2 apple, 4 rot)
    ]
    fp_fn = evaluate_defects.summarize_confusion_matrix_fp_fn(cm, names)
    assert fp_fn["apple"]["tp"] == 18
    assert fp_fn["apple"]["fp"] == 3
    assert fp_fn["apple"]["fn"] == 2
    assert fp_fn["rot"]["tp"] == 10
    assert fp_fn["rot"]["fp"] == 1
    assert fp_fn["rot"]["fn"] == 5

    # 2. Real-world validator records latency, hardware, per-class defect/freshness metrics, and failure cases
    img1 = _make_clean_image(tmp_path / "rw_1.jpg", seed=6301, size=(160, 160))
    img2 = _make_clean_image(tmp_path / "rw_2.jpg", seed=6302, size=(160, 160))
    gt_csv = tmp_path / "ground_truth.csv"
    gt_csv.write_text(
        "image_path,expected_freshness,expected_defects,expected_grade,lighting,background,angle,notes\n"
        f"{img1.name},fresh,,A,daylight,wood,top,clean apple\n"
        f"{img2.name},decayed,rot;bruise,Reject,indoor,counter,side,rotten apple\n",
        encoding="utf-8",
    )

    calls = {"n": 0}

    def _fake_analyze(_bytes: bytes, _produce: str) -> dict:
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "success": True,
                "ripeness": {"stage": "fresh", "confidence": 0.94},
                "defects": [],
                "total_defect_area_percent": 0.0,
                "quality_score": 96,
                "grade": "A",
            }
        return {
            "success": True,
            "ripeness": {"stage": "decayed", "confidence": 0.88},
            "defects": [{"type": "rot", "confidence": 0.9, "severity": "high", "affected_area_percent": 25.0}],
            "total_defect_area_percent": 25.0,
            "quality_score": 22,
            "grade": "Reject",
        }

    monkeypatch.setattr(analyzer, "model_status", lambda: {"ready": True, "device": "cpu"})
    monkeypatch.setattr(analyzer, "analyze_image", _fake_analyze)

    out_json = tmp_path / "rw_report.json"
    summary = validate_real_world.run_real_world_validation(gt_csv, out_json)
    assert out_json.is_file()
    assert summary["evaluated"] == 2
    assert summary["hardware"]["device"] == "cpu"
    assert summary["latency_ms"]["mean_ms"] >= 0.0
    assert summary["freshness_exact_match_rate"] == 1.0
    assert summary["per_class_defect_metrics"]["rot"]["tp"] == 1
    assert summary["per_class_defect_metrics"]["bruise"]["fn"] == 1
    assert len(summary["common_failure_cases"]) == 1
