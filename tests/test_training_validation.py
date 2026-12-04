from __future__ import annotations

import json
from pathlib import Path
import pytest
from PIL import Image

from training import (
    convert_labelme_to_yolo_seg,
    evaluate_defects,
    organize_downloaded_dataset,
    prepare_classifier_dataset,
    train_defects,
    validate_defects_dataset,
    validate_freshness_dataset,
    validate_real_world,
)


def test_classifier_split_preserves_separation_and_determinism() -> None:
    items = [Path(f"img_{i:03d}.jpg") for i in range(20)]
    train_a, val_a, test_a = prepare_classifier_dataset.split_items(items, seed=42)
    train_b, val_b, test_b = prepare_classifier_dataset.split_items(items, seed=42)

    assert (train_a, val_a, test_a) == (train_b, val_b, test_b)
    assert len(train_a) > 0 and len(val_a) > 0 and len(test_a) > 0
    assert len(train_a) + len(val_a) + len(test_a) == 20

    # Zero overlap across train / val / test splits.
    assert set(train_a).isdisjoint(val_a)
    assert set(train_a).isdisjoint(test_a)
    assert set(val_a).isdisjoint(test_a)


def test_classifier_split_handles_minimum_three_items() -> None:
    items = [Path("a.jpg"), Path("b.jpg"), Path("c.jpg")]
    train, val, test = prepare_classifier_dataset.split_items(items, seed=42)
    assert len(train) == 1
    assert len(val) == 1
    assert len(test) == 1


def test_classifier_source_validation_rejects_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        prepare_classifier_dataset.validate_source_classes(tmp_path / "does_not_exist")


def test_defect_yaml_class_mapping_matches_training_and_evaluation() -> None:
    parsed = evaluate_defects.load_and_validate_yaml_config()
    assert parsed == evaluate_defects.EXPECTED_NAMES
    assert parsed == train_defects.NAMES
    assert parsed[0] == "apple"


def test_defect_dataset_validation_detects_missing_or_invalid_labels(tmp_path: Path) -> None:
    # Missing splits -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        train_defects.validate_dataset_layout(tmp_path)

    # Empty image folders -> ValueError
    for split in ("train", "val"):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
    with pytest.raises(ValueError, match="empty"):
        train_defects.validate_dataset_layout(tmp_path)

    # Valid polygon label passes; out-of-range class ID fails
    label_dir = tmp_path / "labels" / "train"
    valid_label = label_dir / "sample.txt"
    valid_label.write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n", encoding="utf-8")
    assert evaluate_defects.validate_segmentation_labels(label_dir, set(train_defects.NAMES.keys())) == 1

    bad_label = label_dir / "bad.txt"
    bad_label.write_text("99 0.1 0.1 0.9 0.1 0.9 0.9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid class_id"):
        evaluate_defects.validate_segmentation_labels(label_dir, set(train_defects.NAMES.keys()))

    # Unnormalized pixel coordinates > 1.0 fail
    bad_label.write_text("0 10 10 200 10 200 200\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unnormalized"):
        evaluate_defects.validate_segmentation_labels(label_dir, set(train_defects.NAMES.keys()))


def _save_dummy_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=color).save(path, format="JPEG")


def test_validate_freshness_dataset_detects_corrupt_imbalance_and_leakage(tmp_path: Path) -> None:
    # Build a valid minimal processed dataset (distinct pixel colors so no cross-split leakage)
    color_idx = 0
    for split in ("train", "val", "test"):
        for cls in validate_freshness_dataset.EXPECTED_CLASSES:
            color_idx += 1
            _save_dummy_image(
                tmp_path / split / cls / f"{cls}_{color_idx}.jpg",
                (color_idx * 10 % 255, color_idx * 20 % 255, color_idx * 30 % 255),
            )

    ok_report = validate_freshness_dataset.validate_processed_freshness_dataset(tmp_path)
    assert ok_report["valid"] is True
    assert ok_report["cross_split_leakage"] == []
    assert ok_report["corrupted_files"] == []

    # Introduce exact duplicate across train and test -> cross-split leakage failure
    leaked_src = next((tmp_path / "train" / "fresh").glob("*.jpg"))
    (tmp_path / "test" / "fresh" / "leaked.jpg").write_bytes(leaked_src.read_bytes())
    leak_report = validate_freshness_dataset.validate_processed_freshness_dataset(tmp_path)
    assert leak_report["valid"] is False
    assert len(leak_report["cross_split_leakage"]) == 1

    # Introduce a corrupted image -> corrupted file failure
    (tmp_path / "val" / "ripe" / "corrupt.jpg").write_bytes(b"not-a-valid-image")
    corrupt_report = validate_freshness_dataset.validate_processed_freshness_dataset(tmp_path)
    assert corrupt_report["valid"] is False
    assert len(corrupt_report["corrupted_files"]) == 1


def test_validate_defects_dataset_detects_missing_labels_apple_polygon_and_coords(
    tmp_path: Path,
) -> None:
    # Build a valid train + val segmentation dataset
    for idx, split in enumerate(("train", "val")):
        img_path = tmp_path / "images" / split / f"apple_{idx}.jpg"
        lbl_path = tmp_path / "labels" / split / f"apple_{idx}.txt"
        _save_dummy_image(img_path, (200 - idx * 30, 50, 50))
        lbl_path.parent.mkdir(parents=True, exist_ok=True)
        lbl_path.write_text(
            "0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n"
            "3 0.2 0.2 0.3 0.2 0.3 0.3 0.2 0.3\n",
            encoding="utf-8",
        )

    valid_report = validate_defects_dataset.validate_defects_dataset(tmp_path)
    assert valid_report["valid"] is True
    assert valid_report["image_counts"]["train"] == 1
    assert valid_report["class_instance_counts"]["train"]["apple"] == 1
    assert valid_report["class_instance_counts"]["train"]["bruise"] == 1

    # Add an image with no label file -> missing label error
    _save_dummy_image(tmp_path / "images" / "train" / "unlabeled.jpg", (10, 120, 10))
    missing_lbl_report = validate_defects_dataset.validate_defects_dataset(tmp_path)
    assert missing_lbl_report["valid"] is False
    assert len(missing_lbl_report["missing_labels"]) == 1

    # Add label without apple polygon (only bruise) + out-of-range coord
    (tmp_path / "labels" / "train" / "unlabeled.txt").write_text(
        "3 0.2 0.2 1.5 0.2 0.3 0.3\n",
        encoding="utf-8",
    )
    bad_lbl_report = validate_defects_dataset.validate_defects_dataset(tmp_path)
    assert bad_lbl_report["valid"] is False
    assert len(bad_lbl_report["invalid_label_lines"]) == 1
    assert len(bad_lbl_report["images_missing_apple_polygon"]) == 1


def test_organize_downloaded_dataset_records_sources_and_excludes_augmented(tmp_path: Path) -> None:
    dl_dir = tmp_path / "downloaded"
    out_dir = tmp_path / "raw_out"
    _save_dummy_image(dl_dir / "Apple_Fresh" / "orig_1.jpg", (210, 40, 40))
    _save_dummy_image(dl_dir / "Apple_Fresh" / "aug_copy_1.jpg", (200, 45, 45))
    (dl_dir / "Apple_Fresh" / "corrupt.jpg").write_bytes(b"corrupt")
    _save_dummy_image(dl_dir / "Apple_Rotten" / "rot_1.jpg", (70, 50, 30))

    summary = organize_downloaded_dataset.organize_freshness_source(
        source_root=dl_dir,
        class_map={"Apple_Fresh": "fresh", "Apple_Rotten": "decayed"},
        source_name="FruitVision",
        source_license="CC BY 4.0",
        source_url="https://doi.org/10.17632/xkbjx8959c.2",
        output_root=out_dir,
        exclude_substrings=["aug"],
    )

    assert summary["copied_by_class"]["fresh"] == 1
    assert summary["copied_by_class"]["decayed"] == 1
    assert summary["skipped_excluded"] == 1
    assert summary["skipped_corrupt"] == 1

    registry = prepare_classifier_dataset.load_source_registry(out_dir)
    assert "fruitvision" in registry
    assert registry["fruitvision"]["license"] == "CC BY 4.0"

    copied_img = next((out_dir / "fresh").glob("*.jpg"))
    src_name, src_license = prepare_classifier_dataset.resolve_source_metadata(copied_img, registry)
    assert src_name == "FruitVision"
    assert src_license == "CC BY 4.0"


def test_convert_labelme_to_yolo_seg_produces_valid_splits(tmp_path: Path) -> None:
    labelme_dir = tmp_path / "labelme"
    yolo_out = tmp_path / "yolo_out"
    labelme_dir.mkdir(parents=True)

    for idx in range(4):
        img_name = f"apple_{idx}.jpg"
        _save_dummy_image(labelme_dir / img_name, (180 + idx * 10, 40, 40))
        payload = {
            "imagePath": img_name,
            "shapes": [
                {"label": "apple", "points": [[6, 6], [58, 6], [58, 58], [6, 58]]},
                {"label": "bruise", "points": [[16, 16], [28, 16], [28, 28], [16, 28]]},
            ],
        }
        (labelme_dir / f"apple_{idx}.json").write_text(json.dumps(payload), encoding="utf-8")

    result = convert_labelme_to_yolo_seg.convert_labelme_directory(
        input_dir=labelme_dir,
        output_dir=yolo_out,
        source_name="ManualTest",
        source_license="CC BY 4.0",
    )
    assert sum(result["counts"].values()) == 4
    assert Path(result["manifest"]).is_file()
    prov_path = Path(result["provenance"])
    assert prov_path.is_file()
    prov_data = json.loads(prov_path.read_text(encoding="utf-8"))
    assert prov_data["total_images"] == 4
    assert prov_data["class_polygon_counts"]["apple"] == 4
    assert prov_data["class_polygon_counts"]["bruise"] == 4
    assert "rot" in prov_data["missing_defect_classes"]
    assert len(prov_data["manifest_sha256"]) == 64

    audit = validate_defects_dataset.validate_defects_dataset(yolo_out, require_test=True)
    assert audit["valid"] is True
    assert audit["image_counts"]["test"] >= 1


def test_prepare_classifier_dataset_writes_manifest_and_provenance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    raw_dir = tmp_path / "data" / "raw" / "apple_freshness"
    out_dir = tmp_path / "data" / "processed" / "apple_freshness"
    manifest = tmp_path / "data" / "processed" / "apple_freshness_manifest.csv"
    provenance = tmp_path / "data" / "processed" / "apple_freshness_provenance.json"

    for cls_idx, cls in enumerate(prepare_classifier_dataset.CLASSES):
        for img_idx in range(4):
            img = Image.new("RGB", (64, 64), color=(30, 30, 30))
            # Draw a unique spatial block per image so perceptual hashes are genuinely distinct
            x0 = ((cls_idx * 4 + img_idx) * 7) % 48
            y0 = ((cls_idx * 13 + img_idx * 9) % 48)
            for x in range(x0, x0 + 16):
                for y in range(y0, y0 + 16):
                    img.putpixel((x, y), (220, 40 + cls_idx * 40, 40 + img_idx * 50))
            out_img = raw_dir / cls / f"srca_{cls}_{img_idx}.jpg"
            out_img.parent.mkdir(parents=True, exist_ok=True)
            img.save(out_img, format="JPEG")
    (raw_dir / "sources.json").write_text(
        json.dumps(
            {
                "sources": {
                    "srca": {
                        "name": "TestSourceA",
                        "license": "CC BY 4.0",
                        "url": "https://example.org/dataset",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(prepare_classifier_dataset, "ROOT", tmp_path)
    monkeypatch.setattr(prepare_classifier_dataset, "SOURCE", raw_dir)
    monkeypatch.setattr(prepare_classifier_dataset, "OUTPUT", out_dir)
    monkeypatch.setattr(prepare_classifier_dataset, "MANIFEST", manifest)
    monkeypatch.setattr(prepare_classifier_dataset, "PROVENANCE", provenance)

    prepare_classifier_dataset.main()

    assert manifest.is_file()
    assert provenance.is_file()
    prov = json.loads(provenance.read_text(encoding="utf-8"))
    assert prov["total_images"] == 16
    assert prov["sources"]["srca"]["license"] == "CC BY 4.0"
    assert len(prov["manifest_sha256"]) == 64
    assert set(prov["class_distribution"].keys()) == set(prepare_classifier_dataset.CLASSES)


def test_real_world_validator_refuses_to_run_without_trained_models(tmp_path: Path) -> None:
    gt_csv = tmp_path / "gt.csv"
    gt_csv.write_text(
        "image_path,expected_freshness,expected_defects,expected_grade\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="not loaded"):
        validate_real_world.run_real_world_validation(gt_csv, tmp_path / "out.json")


