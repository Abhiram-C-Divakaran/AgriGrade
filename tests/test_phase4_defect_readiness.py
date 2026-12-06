from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ml_backend import analyzer
from training import (
    convert_coco_to_yolo_seg,
    convert_labelme_to_yolo_seg,
    data_utils,
    defect_acquisition_plan,
    import_dataset,
    split_dataset,
    train_defects,
    validate_annotations,
)


def _make_distinct_image(path: Path, seed: int, size: tuple[int, int] = (160, 160)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    grid = rng.integers(30, 225, size=(8, 8, 3), dtype=np.uint8)
    img = Image.fromarray(grid, mode="RGB").resize(size, resample=Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(img)
    draw.ellipse([20, 20, size[0] - 20, size[1] - 20], fill=(int(rng.integers(140, 240)), 50, 50))
    img.save(path, format="JPEG")
    return path


def _write_coco_fixture(
    images_dir: Path,
    coco_json: Path,
    count: int = 3,
    bbox_only: bool = False,
    omit_apple: bool = False,
) -> None:
    images = []
    annotations = []
    ann_id = 1
    for idx in range(count):
        fname = f"cvat_apple_{idx}.jpg"
        _make_distinct_image(images_dir / fname, seed=4000 + idx)
        images.append({"id": idx + 1, "file_name": fname, "width": 160, "height": 160})

        if not omit_apple:
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": idx + 1,
                    "category_id": 10,
                    "bbox": [16, 16, 128, 128],
                    "segmentation": [] if bbox_only else [[16, 16, 144, 16, 144, 144, 16, 144]],
                }
            )
            ann_id += 1

        annotations.append(
            {
                "id": ann_id,
                "image_id": idx + 1,
                "category_id": 20,  # alias "black_spot" -> dark_spot
                "bbox": [40, 40, 32, 32],
                "segmentation": [] if bbox_only else [[40, 40, 72, 40, 72, 72, 40, 72]],
            }
        )
        ann_id += 1

    payload = {
        "images": images,
        "categories": [
            {"id": 10, "name": "apple"},
            {"id": 20, "name": "black_spot"},
        ],
        "annotations": annotations,
    }
    coco_json.parent.mkdir(parents=True, exist_ok=True)
    coco_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_convert_coco_to_yolo_seg_staging_and_processed_modes(tmp_path: Path) -> None:
    images_dir = tmp_path / "cvat_images"
    coco_json = tmp_path / "cvat_export" / "instances_default.json"
    _write_coco_fixture(images_dir, coco_json, count=3)

    # 1. Staging mode integrates directly with Phase 3 master manifest + source registry + split_dataset
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    staged = convert_coco_to_yolo_seg.convert_coco_to_yolo_seg(
        coco_json=coco_json,
        images_dir=images_dir,
        source_name="cvat_apple_batch_1",
        source_url="https://example.org/cvat-batch-1",
        source_license="CC BY 4.0",
        mode="staging",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )
    assert staged["converted_images"] == 3
    assert staged["annotation_type"] == "polygon_segmentation"
    assert staged["class_polygon_counts"]["apple"] == 3
    assert staged["class_polygon_counts"]["dark_spot"] == 3
    assert "rot" in staged["missing_defect_classes"]

    registry = data_utils.load_source_registry(manifest_dir)
    assert len(registry) == 1
    assert registry[0]["annotation_type"] == "polygon_segmentation"
    assert registry[0]["license"] == "CC BY 4.0"

    split_out = split_dataset.split_staged_datasets(
        task="defects",
        seed=42,
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )
    assert split_out["defect_splits"] == {"train": 1, "val": 1, "test": 1}

    ann_check = validate_annotations.validate_yolo_annotations(
        dataset_root=data_dir / "processed" / "apple_defects",
        artifacts_dir=tmp_path / "artifacts",
    )
    assert ann_check["valid"] is True
    assert ann_check["class_instance_counts"]["apple"] == 3
    assert ann_check["class_instance_counts"]["dark_spot"] == 3

    # 2. Processed mode outputs YOLO splits + provenance JSON directly
    proc_out = tmp_path / "processed_coco" / "apple_defects"
    processed = convert_coco_to_yolo_seg.convert_coco_to_yolo_seg(
        coco_json=coco_json,
        images_dir=images_dir,
        source_name="cvat_direct",
        source_url="https://example.org/cvat-direct",
        source_license="CC BY 4.0",
        mode="processed",
        output_dir=proc_out,
    )
    assert processed["counts"] == {"train": 1, "val": 1, "test": 1}
    assert Path(processed["provenance"]).is_file()


def test_convert_coco_and_labelme_refuse_bbox_fabrication_and_missing_apple(tmp_path: Path) -> None:
    # COCO bbox-only annotations must be rejected
    images_dir = tmp_path / "imgs_bbox"
    coco_bbox = tmp_path / "bbox_only.json"
    _write_coco_fixture(images_dir, coco_bbox, count=3, bbox_only=True)
    with pytest.raises(ValueError, match="no polygon segmentation"):
        convert_coco_to_yolo_seg.convert_coco_to_yolo_seg(
            coco_json=coco_bbox,
            images_dir=images_dir,
            source_name="bbox_bad",
            source_url="https://example.org/bbox",
            source_license="CC BY 4.0",
            mode="staging",
            data_dir=tmp_path / "d1",
        )

    # COCO missing class-0 apple polygon must be rejected
    images_no_apple = tmp_path / "imgs_no_apple"
    coco_no_apple = tmp_path / "no_apple.json"
    _write_coco_fixture(images_no_apple, coco_no_apple, count=3, omit_apple=True)
    with pytest.raises(ValueError, match="missing the required foreground 'apple'"):
        convert_coco_to_yolo_seg.convert_coco_to_yolo_seg(
            coco_json=coco_no_apple,
            images_dir=images_no_apple,
            source_name="no_apple",
            source_url="https://example.org/no-apple",
            source_license="CC BY 4.0",
            mode="staging",
            data_dir=tmp_path / "d2",
        )

    # Labelme rectangle shape_type must be rejected (never convert bbox to polygon mask)
    lm_dir = tmp_path / "labelme_rect"
    _make_distinct_image(lm_dir / "a.jpg", seed=4101)
    (lm_dir / "a.json").write_text(
        json.dumps(
            {
                "imagePath": "a.jpg",
                "shapes": [
                    {
                        "label": "apple",
                        "shape_type": "rectangle",
                        "points": [[10, 10], [150, 10], [150, 150], [10, 150]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsupported Labelme shape_type 'rectangle'"):
        convert_labelme_to_yolo_seg.stage_labelme_to_manifest(
            input_dir=lm_dir,
            source_name="lm_rect",
            source_url="https://example.org/lm",
            source_license="CC BY 4.0",
            data_dir=tmp_path / "d3",
        )


def test_import_dataset_distinguishes_classification_and_bbox_from_segmentation(tmp_path: Path) -> None:
    src = tmp_path / "cls_only_defects"
    _make_distinct_image(src / "rot" / "apple_1.jpg", seed=4201)
    # Even if a stray .txt file exists beside the image, classification_only must NOT stage it as a polygon mask
    (src / "rot" / "apple_1.txt").write_text("0 0.1 0.1 0.9 0.1 0.9 0.9\n", encoding="utf-8")

    data_dir = tmp_path / "data"
    summary = import_dataset.import_external_dataset(
        source=src,
        name="mendeley_cls_pool",
        task="defects",
        source_url="https://data.mendeley.com/datasets/zwy59mxryb/1",
        license_name="CC BY 4.0",
        annotation_type="classification_only",
        data_dir=data_dir,
    )
    assert summary["annotation_type"] == "classification_only"
    assert summary["staged_polygon_labels"] == 0

    manifest = data_utils.read_manifest(data_dir / "manifests" / "apple_dataset_manifest.csv")
    assert len(manifest) == 1
    assert manifest[0]["annotation_status"] == "unlabeled"
    assert "Labelme/CVAT" in manifest[0]["notes"]

    registry = data_utils.load_source_registry(data_dir / "manifests")
    assert registry[0]["annotation_type"] == "classification_only"


def test_defect_acquisition_plan_reports_exact_deficits_and_writes_artifacts(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    data_utils.ensure_dirs(data_dir=data_dir, artifacts_dir=artifacts_dir)

    # Empty workspace -> all 9 classes missing with exact conservative deficits
    empty_plan = defect_acquisition_plan.generate_defect_acquisition_plan(
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
    )
    assert empty_plan["defect_dataset_ready"] is False
    assert empty_plan["missing_classes"] == list(data_utils.DEFECT_CLASSES)
    assert Path(empty_plan["json_path"]).is_file()
    assert Path(empty_plan["markdown_path"]).is_file()

    gaps_by_name = {g["class_name"]: g for g in empty_plan["class_gaps"]}
    assert gaps_by_name["apple"]["deficit"] == 3000
    assert gaps_by_name["apple"]["priority"] == "P0_CRITICAL"
    assert gaps_by_name["rot"]["deficit"] == 1000
    assert gaps_by_name["pest_damage"]["deficit"] == 200
    assert gaps_by_name["pest_damage"]["priority"] == "P2_MEDIUM"
    assert empty_plan["real_world_test"]["deficit"] == 200


def test_train_defects_enforces_readiness_gate_and_writes_provenance_report(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    artifacts_dir = tmp_path / "artifacts"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir, artifacts_dir=artifacts_dir)

    # Training MUST refuse to start when readiness gate fails
    with pytest.raises(RuntimeError, match="DATASET READY FOR TRAINING: NO"):
        train_defects.verify_training_readiness(
            data_dir=data_dir,
            manifest_dir=manifest_dir,
            artifacts_dir=artifacts_dir,
        )

    # Verify training provenance report records config, dataset version, and checkpoint SHA-256
    (data_dir / "VERSION").write_text("apple-dataset-v0.1\n", encoding="utf-8")
    (manifest_dir / "dataset_version.json").write_text(
        json.dumps({"version": "apple-dataset-v0.1", "split_seed": 42}),
        encoding="utf-8",
    )
    fake_ckpt = tmp_path / "models" / "apple_defects_best.pt"
    fake_ckpt.parent.mkdir(parents=True)
    fake_ckpt.write_bytes(b"deterministic-checkpoint-bytes")

    report_path = tmp_path / "runs" / "apple_defects_training_report.json"
    report = train_defects.write_training_report(
        checkpoint_path=fake_ckpt,
        split_counts={"train": 2100, "val": 450, "test": 450},
        training_config={"base_model": "yolo11n-seg.pt", "epochs": 80, "imgsz": 640, "seed": 42},
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        report_path=report_path,
    )
    assert report_path.is_file()
    assert report["dataset_version"]["version_tag"] == "apple-dataset-v0.1"
    assert len(report["checkpoint"]["sha256"]) == 64
    assert report["checkpoint"]["size_bytes"] == len(b"deterministic-checkpoint-bytes")
    assert report["training_config"]["imgsz"] == 640


def test_dual_model_pipeline_returns_segmentation_mask_polygons_and_full_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify analyzer.analyze_image returns freshness, confidence, defects, mask polygons, area, score, grade, recommendation."""

    class _FakeScalar:
        def __init__(self, value: float) -> None:
            self._v = value

        def item(self) -> float:
            return self._v

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def detach(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def tolist(self) -> list:
            return self._arr.tolist()

    class _FakeBox:
        def __init__(self, cls_id: int, conf: float, xyxy: list[float]) -> None:
            self.cls = _FakeScalar(cls_id)
            self.conf = _FakeScalar(conf)
            self.xyxy = [_FakeTensor(np.array(xyxy, dtype=np.float32))]

    class _FakeDefectModel:
        def predict(self, **_kwargs):
            # 100x100 apple mask (20..80, 20..80) + bruise mask (30..50, 30..50)
            apple_m = np.zeros((100, 100), dtype=np.float32)
            apple_m[20:80, 20:80] = 1.0
            bruise_m = np.zeros((100, 100), dtype=np.float32)
            bruise_m[30:50, 30:50] = 1.0
            masks = SimpleNamespace(
                data=_FakeTensor(np.stack([apple_m, bruise_m], axis=0)),
                xyn=[
                    np.array([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]),
                    np.array([[0.3, 0.3], [0.5, 0.3], [0.5, 0.5], [0.3, 0.5]]),
                ],
            )
            boxes = [
                _FakeBox(0, 0.97, [20, 20, 80, 80]),
                _FakeBox(3, 0.89, [30, 30, 50, 50]),
            ]
            names = {0: "apple", 3: "bruise"}
            return [SimpleNamespace(boxes=boxes, masks=masks, names=names)]

    monkeypatch.setattr(analyzer, "defect_model", _FakeDefectModel())
    monkeypatch.setattr(
        analyzer,
        "model_status",
        lambda: {"ready": True, "freshness_model_loaded": True, "defect_model_loaded": True},
    )
    monkeypatch.setattr(
        analyzer,
        "classify_freshness",
        lambda _img: {"stage": "ripe", "confidence": 0.91},
    )

    buf = io.BytesIO()
    Image.new("RGB", (100, 100), color=(200, 40, 40)).save(buf, format="JPEG")
    result = analyzer.analyze_image(buf.getvalue(), "apple")

    assert result["success"] is True
    assert result["ripeness"] == {"stage": "ripe", "confidence": 0.91}
    assert result["quality_score"] <= 100 and result["quality_score"] >= 0
    assert result["grade"] in {"A", "B", "C", "D", "Reject"}
    assert isinstance(result["recommendation"], str) and result["recommendation"]
    assert "apple_mask_polygon" in result
    assert len(result["apple_mask_polygon"]) == 4
    assert len(result["defects"]) == 1
    defect = result["defects"][0]
    assert defect["type"] == "bruise"
    assert defect["affected_area_percent"] > 0
    assert "mask_polygon" in defect
    assert defect["mask_polygon"] == [[300.0, 300.0], [500.0, 300.0], [500.0, 500.0], [300.0, 500.0]]
