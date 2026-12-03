from __future__ import annotations

from pathlib import Path
import pytest
from PIL import Image

from training import (
    evaluate_defects,
    prepare_classifier_dataset,
    train_defects,
    validate_defects_dataset,
    validate_freshness_dataset,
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

