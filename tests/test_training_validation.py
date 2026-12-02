from __future__ import annotations

from pathlib import Path
import pytest

from training import evaluate_defects, prepare_classifier_dataset, train_defects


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
