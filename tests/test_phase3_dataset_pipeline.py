from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from training import (
    data_utils,
    dataset_report,
    deduplicate,
    import_custom_images,
    import_dataset,
    normalize_labels,
    prepare_all_data,
    preview_annotations,
    split_dataset,
    validate_annotations,
    validate_images,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_distinct_image(
    path: Path,
    seed: int,
    size: tuple[int, int] = (160, 160),
    fmt: str = "JPEG",
) -> Path:
    """Create a synthetic fixture image with a unique spatial pattern so pHashes are distinct."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    # Use coarse random blocks + deterministic shape so DCT perceptual hashes are genuinely unique
    grid = rng.integers(20, 235, size=(8, 8, 3), dtype=np.uint8)
    base = Image.fromarray(grid, mode="RGB").resize(size, resample=Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(base)
    x0 = int(rng.integers(4, max(5, size[0] // 2)))
    y0 = int(rng.integers(4, max(5, size[1] // 2)))
    x1 = min(size[0] - 2, x0 + int(rng.integers(max(6, size[0] // 4), max(8, size[0] // 2))))
    y1 = min(size[1] - 2, y0 + int(rng.integers(max(6, size[1] // 4), max(8, size[1] // 2))))
    draw.ellipse([x0, y0, x1, y1], fill=(int(rng.integers(0, 255)), int(rng.integers(0, 255)), int(rng.integers(0, 255))))
    base.save(path, format=fmt)
    return path


def _distinct_defect_polygon(cid: int) -> str:
    """Return a valid, distinct 5-vertex normalized YOLO polygon for defect class ``cid`` (1..8)."""
    x0 = 0.10 + (cid - 1) * 0.10
    x1 = x0 + 0.08
    xm = (x0 + x1) / 2.0
    return (
        f"{cid} {xm:.4f} 0.2000 {x1:.4f} 0.2600 "
        f"{x1 - 0.01:.4f} 0.3600 {x0 + 0.01:.4f} 0.3600 {x0:.4f} 0.2600"
    )


def test_data_utils_phash_and_image_validation(tmp_path: Path) -> None:
    img_a = _make_distinct_image(tmp_path / "a.jpg", seed=101)
    img_b = _make_distinct_image(tmp_path / "b.jpg", seed=202)

    # Identical image -> Hamming distance 0
    h_a = data_utils.phash_file(img_a)
    h_b = data_utils.phash_file(img_b)
    assert len(h_a) == 16
    assert data_utils.hamming_hex(h_a, h_a) == 0
    assert data_utils.hamming_hex(h_a, h_b) > 6

    # Re-encoded slightly compressed copy -> near-duplicate (small Hamming distance)
    near_copy = tmp_path / "a_recompressed.jpg"
    with Image.open(img_a) as im:
        im.save(near_copy, format="JPEG", quality=60)
    assert data_utils.hamming_hex(h_a, data_utils.phash_file(near_copy)) <= 6

    # Validation checks: valid, empty, unsupported format, corrupt, too small
    assert data_utils.validate_image(img_a).valid is True

    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    assert data_utils.validate_image(empty).reason == "empty_file"

    bmp = _make_distinct_image(tmp_path / "bad.bmp", seed=3, fmt="BMP")
    assert data_utils.validate_image(bmp).reason == "invalid_format"

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not-a-valid-image-payload")
    assert data_utils.validate_image(corrupt).reason == "decode_error"

    tiny = _make_distinct_image(tmp_path / "tiny.jpg", seed=4, size=(64, 64))
    assert data_utils.validate_image(tiny, minimum_size=128).reason == "too_small"


def test_import_external_dataset_tracks_provenance_and_rejections(tmp_path: Path) -> None:
    src = tmp_path / "external_src"
    data_dir = tmp_path / "data"

    _make_distinct_image(src / "fresh" / "apple_1.jpg", seed=11)
    _make_distinct_image(src / "rotten" / "apple_2.png", seed=12, fmt="PNG")
    (src / "fresh" / "corrupt.jpg").write_bytes(b"bad-bytes")
    _make_distinct_image(src / "fresh" / "unsupported.bmp", seed=13, fmt="BMP")
    _make_distinct_image(src / "fresh" / "too_small.jpg", seed=14, size=(50, 50))

    # Missing license must raise ValueError
    with pytest.raises(ValueError, match="license"):
        import_dataset.import_external_dataset(
            source=src,
            name="bad_ds",
            task="freshness",
            source_url="https://example.org/ds",
            license_name="",
            data_dir=data_dir,
        )

    summary = import_dataset.import_external_dataset(
        source=src,
        name="ccby_apples",
        task="freshness",
        source_url="https://example.org/ccby-apples",
        license_name="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        classes="fresh,rotten",
        data_dir=data_dir,
    )

    assert summary["discovered"] == 5
    assert summary["usable"] == 2
    assert summary["rejected"] == 3

    manifest = data_utils.read_manifest(data_dir / "manifests" / "apple_dataset_manifest.csv")
    assert len(manifest) == 2
    assert all(row["license"] == "CC BY 4.0" for row in manifest)
    assert all(row["source_url"] == "https://example.org/ccby-apples" for row in manifest)
    assert len({row["image_id"] for row in manifest}) == 2
    assert data_utils.source_is_documented("ccby_apples", manifest_dir=data_dir / "manifests")

    rejections = data_utils.read_csv(Path(summary["rejections_report"]))
    reasons = {row["reason"] for row in rejections}
    assert reasons == {"decode_error", "invalid_format", "too_small"}


def test_import_custom_photos_never_auto_labels_and_separates_real_world_test(tmp_path: Path) -> None:
    phone_dir = tmp_path / "phone_batch"
    data_dir = tmp_path / "data"

    _make_distinct_image(phone_dir / "fresh_looking.jpg", seed=21)
    (phone_dir / "corrupt_phone.jpg").write_bytes(b"broken")

    summary = import_custom_images.import_custom_photos(
        source=phone_dir,
        task="real_world_test",
        variety="Honeycrisp",
        data_dir=data_dir,
    )
    assert summary["imported"] == 1
    assert summary["rejected"] == 1
    assert "real_world_test" in summary["destination"]

    manifest = data_utils.read_manifest(data_dir / "manifests" / "apple_dataset_manifest.csv")
    assert len(manifest) == 1
    row = manifest[0]
    assert row["task"] == "real_world_test"
    assert row["split"] == "real_world_test"
    assert row["freshness_label"] == ""
    assert row["defect_labels"] == ""
    assert row["annotation_status"] == "unlabeled"
    assert row["apple_variety"] == "Honeycrisp"
    assert data_utils.source_is_documented("custom", manifest_dir=data_dir / "manifests")


def test_validate_images_detects_invalid_and_moves_rejected(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    staging = data_dir / "staging" / "freshness" / "sample"
    _make_distinct_image(staging / "ok.jpg", seed=31)
    (staging / "corrupt.jpg").write_bytes(b"corrupt")
    _make_distinct_image(staging / "bad.gif", seed=32, fmt="GIF")

    summary = validate_images.validate_image_directory(
        source=data_dir / "staging",
        move_rejected=True,
        data_dir=data_dir,
    )
    assert summary["valid"] == 1
    assert summary["invalid"] == 2
    assert Path(summary["report"]).is_file()
    assert len(data_utils.read_csv(Path(summary["rejection_report"]))) == 2
    assert (data_dir / "rejected" / "corrupt.jpg").is_file()
    assert (data_dir / "rejected" / "bad.gif").is_file()
    assert not (staging / "corrupt.jpg").exists()


def test_deduplicate_exact_near_cross_split_leakage_and_preserves_review(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir)

    img1 = _make_distinct_image(tmp_path / "img1.jpg", seed=41)
    img1_exact = tmp_path / "img1_exact.jpg"
    img1_exact.write_bytes(img1.read_bytes())

    img1_near = tmp_path / "img1_near.jpg"
    with Image.open(img1) as opened:
        opened.save(img1_near, format="JPEG", quality=55)

    img2 = _make_distinct_image(tmp_path / "img2.jpg", seed=42)

    rows = [
        {
            "image_id": "id-train-1",
            "task": "freshness",
            "source_dataset": "src_a",
            "sha256": data_utils.sha256_file(img1),
            "perceptual_hash": data_utils.phash_file(img1),
            "split": "train",
        },
        {
            "image_id": "id-val-exact",
            "task": "freshness",
            "source_dataset": "src_b",
            "sha256": data_utils.sha256_file(img1_exact),
            "perceptual_hash": data_utils.phash_file(img1_exact),
            "split": "val",
        },
        {
            "image_id": "id-train-near",
            "task": "freshness",
            "source_dataset": "src_a",
            "sha256": data_utils.sha256_file(img1_near),
            "perceptual_hash": data_utils.phash_file(img1_near),
            "split": "train",
        },
        {
            "image_id": "id-test-clean",
            "task": "freshness",
            "source_dataset": "src_a",
            "sha256": data_utils.sha256_file(img2),
            "perceptual_hash": data_utils.phash_file(img2),
            "split": "test",
        },
    ]
    data_utils.append_manifest(rows, manifest_path=manifest_dir / "apple_dataset_manifest.csv")

    first = deduplicate.run_deduplication(data_dir=data_dir, manifest_dir=manifest_dir)
    assert first["exact_duplicates"] == 1
    assert first["near_duplicates"] >= 1
    assert first["pending_near_duplicates"] >= 1
    assert first["cross_split_leakage"] >= 1

    # Mark all near-duplicate pairs as resolved and re-run -> resolved status must be preserved
    near_rows = data_utils.read_csv(Path(first["near_duplicates_path"]))
    for item in near_rows:
        item["review_status"] = "resolved"
    data_utils.write_csv(Path(first["near_duplicates_path"]), near_rows, deduplicate.NEAR_FIELDS)

    second = deduplicate.run_deduplication(data_dir=data_dir, manifest_dir=manifest_dir)
    assert second["pending_near_duplicates"] == 0


def test_normalize_labels_aliases_review_queue_and_human_resolution(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir)

    rows = [
        {"image_id": "i1", "task": "freshness", "source_dataset": "s1", "freshness_label": "fresh_apple"},
        {"image_id": "i2", "task": "freshness", "source_dataset": "s1", "freshness_label": "rotten"},
        {"image_id": "i3", "task": "freshness", "source_dataset": "s1", "freshness_label": "mixed_quality"},
        {"image_id": "i4", "task": "freshness", "source_dataset": "s1", "freshness_label": ""},
    ]
    data_utils.append_manifest(rows, manifest_path=manifest_dir / "apple_dataset_manifest.csv")

    r1 = normalize_labels.normalize_freshness_labels(data_dir=data_dir, manifest_dir=manifest_dir)
    assert r1["normalized_count"] == 2
    assert r1["needs_review_count"] == 2

    # Re-run before review: original_label ("mixed_quality") must NOT be overwritten by "needs_review"
    r2 = normalize_labels.normalize_freshness_labels(data_dir=data_dir, manifest_dir=manifest_dir)
    assert r2["needs_review_count"] == 2
    queue = {row["image_id"]: row for row in data_utils.read_csv(manifest_dir / "label_review.csv")}
    assert queue["i3"]["original_label"] == "mixed_quality"
    assert queue["i4"]["original_label"] == ""

    # Simulate human resolving i3 -> "overripe"
    queue["i3"]["suggested_label"] = "overripe"
    queue["i3"]["review_status"] = "resolved"
    data_utils.write_csv(manifest_dir / "label_review.csv", list(queue.values()), normalize_labels.REVIEW_FIELDS)

    r3 = normalize_labels.normalize_freshness_labels(data_dir=data_dir, manifest_dir=manifest_dir)
    assert r3["resolved_from_queue"] == 1
    assert r3["needs_review_count"] == 1
    updated = {row["image_id"]: row for row in data_utils.read_manifest(manifest_dir / "apple_dataset_manifest.csv")}
    assert updated["i1"]["freshness_label"] == "fresh"
    assert updated["i2"]["freshness_label"] == "decayed"
    assert updated["i3"]["freshness_label"] == "overripe"
    assert updated["i3"]["annotation_status"] == "labeled"
    assert updated["i4"]["freshness_label"] == "needs_review"


def test_validate_annotations_and_preview_generation(tmp_path: Path) -> None:
    dataset_root = tmp_path / "apple_defects"
    artifacts_dir = tmp_path / "artifacts"

    img = _make_distinct_image(dataset_root / "images" / "train" / "ok_01.jpg", seed=51)
    lbl = dataset_root / "labels" / "train" / "ok_01.txt"
    lbl.parent.mkdir(parents=True, exist_ok=True)
    lbl.write_text(
        "0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n"
        "3 0.25 0.25 0.45 0.25 0.45 0.45 0.25 0.45\n",
        encoding="utf-8",
    )

    ok_summary = validate_annotations.validate_yolo_annotations(
        dataset_root=dataset_root,
        artifacts_dir=artifacts_dir,
    )
    assert ok_summary["valid"] is True
    assert ok_summary["images_checked"] == 1
    assert ok_summary["class_instance_counts"]["apple"] == 1
    assert ok_summary["class_instance_counts"]["bruise"] == 1

    # Preview generation must render readable JPEG without OpenCV
    preview_summary = preview_annotations.generate_annotation_previews(
        dataset_root=dataset_root,
        count=5,
        artifacts_dir=artifacts_dir,
    )
    assert preview_summary["generated"] == 1
    preview_img = Path(preview_summary["files"][0])
    assert preview_img.is_file()
    with Image.open(preview_img) as opened:
        assert opened.size == (160, 160)

    # Inject orphan label + missing apple polygon + out-of-range coord
    (dataset_root / "labels" / "train" / "orphan.txt").write_text(
        "0 0.1 0.1 0.8 0.1 0.8 0.8\n", encoding="utf-8"
    )
    _make_distinct_image(dataset_root / "images" / "val" / "bad_01.jpg", seed=52)
    bad_lbl = dataset_root / "labels" / "val" / "bad_01.txt"
    bad_lbl.parent.mkdir(parents=True, exist_ok=True)
    bad_lbl.write_text("99 0.1 0.1 1.4 0.1 0.4 0.4\n", encoding="utf-8")

    bad_summary = validate_annotations.validate_yolo_annotations(
        dataset_root=dataset_root,
        artifacts_dir=artifacts_dir,
    )
    assert bad_summary["valid"] is False
    assert bad_summary["orphan_label_count"] == 1
    assert bad_summary["critical_error_count"] >= 2
    assert img.is_file()


def test_prepare_all_data_readiness_gate_blocks_incomplete_and_passes_complete_fixture(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    artifacts_dir = tmp_path / "artifacts"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir, artifacts_dir=artifacts_dir)

    # 1. Empty workspace MUST be rejected
    empty_res = prepare_all_data.evaluate_dataset_readiness(
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        artifacts_dir=artifacts_dir,
        freshness_min_per_class=2,
        apple_mask_min=3,
        defect_minimums={cls: 1 for cls in data_utils.DEFECT_CLASSES[1:]},
        real_world_min=2,
    )
    assert empty_res["ready_for_training"] is False
    assert len(empty_res["blockers"]) >= 5
    assert Path(empty_res["readiness_report_path"]).is_file()

    # 2. Populate complete, leakage-free synthetic fixture
    (manifest_dir / "dataset_version.json").write_text(
        json.dumps({"version": "test-v1", "split_seed": 42}), encoding="utf-8"
    )

    seed_counter = 1000
    # Import freshness images for all 4 classes across train/val/test
    for split in ("train", "val", "test"):
        src_split = tmp_path / f"src_fresh_{split}"
        for cls in data_utils.FRESHNESS_CLASSES:
            seed_counter += 1
            img_path = _make_distinct_image(src_split / cls / f"{cls}_{split}_{seed_counter}.jpg", seed=seed_counter)
            # Also place into processed/apple_freshness/<split>/<cls>/
            proc_dest = data_dir / "processed" / "apple_freshness" / split / cls / img_path.name
            proc_dest.parent.mkdir(parents=True, exist_ok=True)
            proc_dest.write_bytes(img_path.read_bytes())

        import_dataset.import_external_dataset(
            source=src_split,
            name=f"synth_fresh_{split}",
            task="freshness",
            source_url="https://example.org/synth-fresh",
            license_name="CC BY 4.0",
            split=split,
            data_dir=data_dir,
            manifest_dir=manifest_dir,
        )

    # Populate processed/apple_defects/{train,val,test} with valid polygons covering all 9 classes
    all_defect_lines = [
        "0 0.05 0.05 0.95 0.05 0.95 0.95 0.05 0.95",
        *[_distinct_defect_polygon(cid) for cid in range(1, 9)],
    ]
    for split in ("train", "val", "test"):
        seed_counter += 1
        img_dest = data_dir / "processed" / "apple_defects" / "images" / split / f"seg_{split}.jpg"
        lbl_dest = data_dir / "processed" / "apple_defects" / "labels" / split / f"seg_{split}.txt"
        _make_distinct_image(img_dest, seed=seed_counter)
        lbl_dest.parent.mkdir(parents=True, exist_ok=True)
        lbl_dest.write_text("\n".join(all_defect_lines) + "\n", encoding="utf-8")

    # Import separate real-world phone test images (distinct seeds -> zero leakage)
    rw_src = tmp_path / "rw_phone"
    for _ in range(2):
        seed_counter += 1
        _make_distinct_image(rw_src / f"phone_{seed_counter}.jpg", seed=seed_counter)
    import_custom_images.import_custom_photos(
        source=rw_src,
        task="real_world_test",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    ready_res = prepare_all_data.evaluate_dataset_readiness(
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        artifacts_dir=artifacts_dir,
        freshness_min_per_class=3,
        apple_mask_min=3,
        defect_minimums={cls: 1 for cls in data_utils.DEFECT_CLASSES[1:]},
        real_world_min=2,
    )
    assert ready_res["ready_for_training"] is True, f"Unexpected blockers: {ready_res['blockers']}"
    assert ready_res["blockers"] == []

    # 3. Inject cross-split leakage (copy a train image into real_world_test) -> MUST fail gate!
    leaked_src = next((data_dir / "processed" / "apple_freshness" / "train" / "fresh").glob("*.jpg"))
    (data_dir / "real_world_test" / "custom" / "leaked_copy.jpg").write_bytes(leaked_src.read_bytes())

    leaked_res = prepare_all_data.evaluate_dataset_readiness(
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        artifacts_dir=artifacts_dir,
        freshness_min_per_class=3,
        apple_mask_min=3,
        defect_minimums={cls: 1 for cls in data_utils.DEFECT_CLASSES[1:]},
        real_world_min=2,
    )
    assert leaked_res["ready_for_training"] is False
    assert leaked_res["validation_checks"]["cross_split_leakage"] >= 1
    assert any("leakage" in b.lower() for b in leaked_res["blockers"])


def test_prepare_all_data_cli_refuses_incomplete_repository() -> None:
    """Verify running the real CLI readiness gate refuses readiness when mandatory data is missing."""
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "training" / "prepare_all_data.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 3
    assert "DATASET READY FOR TRAINING: NO" in proc.stdout
    assert "BLOCKERS:" in proc.stdout


def test_split_dataset_keeps_clusters_together_and_blocks_real_world_overlap(tmp_path: Path) -> None:
    """Verify cluster-atomic train/val/test splitting prevents parent/near-duplicate/real-world leakage."""
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir)

    src_fresh = tmp_path / "src_fresh"
    # Create 5 distinct fresh images + 1 near-duplicate recompressed copy + 1 ambiguous label
    base_img = _make_distinct_image(src_fresh / "fresh" / "orig_0.jpg", seed=300)
    near_img = src_fresh / "fresh" / "orig_0_recomp.jpg"
    with Image.open(base_img) as opened:
        opened.save(near_img, format="JPEG", quality=58)

    for idx in range(1, 5):
        _make_distinct_image(src_fresh / "fresh" / f"fresh_{idx}.jpg", seed=300 + idx)
    # Create an image that also appears in real_world_test -> must be excluded from train/val/test
    rw_overlap = _make_distinct_image(src_fresh / "fresh" / "rw_overlap.jpg", seed=399)
    _make_distinct_image(src_fresh / "uncertain_mix" / "ambiguous.jpg", seed=398)

    import_dataset.import_external_dataset(
        source=src_fresh,
        name="cluster_test",
        task="freshness",
        source_url="https://example.org/cluster-test",
        license_name="CC BY 4.0",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    # Import an exact byte-for-byte duplicate from a second source -> tests cross-source exact dedup
    src_dup = tmp_path / "src_fresh_b"
    (src_dup / "fresh").mkdir(parents=True)
    (src_dup / "fresh" / "orig_0_exact.jpg").write_bytes(base_img.read_bytes())
    import_dataset.import_external_dataset(
        source=src_dup,
        name="cluster_test_b",
        task="freshness",
        source_url="https://example.org/cluster-test-b",
        license_name="CC BY 4.0",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    # Import overlapping image into real_world_test
    rw_src = tmp_path / "rw_src"
    rw_src.mkdir(parents=True)
    (rw_src / "rw_overlap.jpg").write_bytes(rw_overlap.read_bytes())
    import_custom_images.import_custom_photos(
        source=rw_src,
        task="real_world_test",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    # Link one image to another via parent_image_id to test augmentation-family grouping
    manifest_path = manifest_dir / "apple_dataset_manifest.csv"
    rows = data_utils.read_manifest(manifest_path)
    fresh_rows = [r for r in rows if r["original_filename"].startswith("fresh_")]
    parent_id = fresh_rows[0]["image_id"]
    child_id = fresh_rows[1]["image_id"]
    for r in rows:
        if r["image_id"] == child_id:
            r["is_augmented"] = "true"
            r["parent_image_id"] = parent_id
    data_utils.write_manifest(rows, manifest_path=manifest_path)

    deduplicate.run_deduplication(data_dir=data_dir, manifest_dir=manifest_dir)
    normalize_labels.normalize_freshness_labels(data_dir=data_dir, manifest_dir=manifest_dir)

    split_res = split_dataset.split_staged_datasets(
        task="freshness",
        seed=42,
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )
    assert split_res["skipped_exact_duplicates"] == 1
    assert split_res["skipped_real_world_overlap"] == 1
    assert split_res["skipped_unreviewed_or_invalid"] == 1
    assert sum(split_res["freshness_splits"].values()) == 6

    # Verify parent & child landed in the exact same split, and orig_0 + orig_0_recomp landed in the exact same split!
    updated = {r["image_id"]: r for r in data_utils.read_manifest(manifest_path)}
    assert updated[parent_id]["split"] == updated[child_id]["split"]
    assert updated[parent_id]["split"] in {"train", "val", "test"}

    by_orig = {r["original_filename"]: r for r in updated.values() if r["task"] == "freshness"}
    assert by_orig["orig_0.jpg"]["split"] == by_orig["orig_0_recomp.jpg"]["split"]
    assert by_orig["rw_overlap.jpg"]["split"] == ""
    assert by_orig["ambiguous.jpg"]["split"] == ""

    # Confirm deduplicate finds 0 cross-split leakage after splitting!
    post_dedup = deduplicate.run_deduplication(data_dir=data_dir, manifest_dir=manifest_dir)
    assert post_dedup["cross_split_leakage"] == 0


def test_full_end_to_end_phase3_pipeline_from_import_to_readiness_yes(tmp_path: Path) -> None:
    """Exercise every Phase 3 step end-to-end with zero manual file copying into processed/."""
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    artifacts_dir = tmp_path / "artifacts"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir, artifacts_dir=artifacts_dir)

    # 1. Prepare external freshness source (3 distinct images per canonical class = 12 images)
    seed = 500
    src_fresh = tmp_path / "ext_fresh"
    for cls in data_utils.FRESHNESS_CLASSES:
        for i in range(3):
            seed += 1
            _make_distinct_image(src_fresh / cls / f"{cls}_{i}.jpg", seed=seed)

    import_dataset.import_external_dataset(
        source=src_fresh,
        name="ext_apple_freshness",
        task="freshness",
        source_url="https://example.org/ext-fresh",
        license_name="CC BY 4.0",
        classes="fresh,ripe,overripe,decayed",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    # 2. Prepare external defect segmentation source (3 distinct images with 9-class YOLO polygons)
    src_def = tmp_path / "ext_defects"
    all_lines = "\n".join(
        [
            "0 0.05 0.05 0.95 0.05 0.95 0.95 0.05 0.95",
            *[_distinct_defect_polygon(cid) for cid in range(1, 9)],
        ]
    ) + "\n"
    for i in range(3):
        seed += 1
        img_p = _make_distinct_image(src_def / "images" / f"apple_def_{i}.jpg", seed=seed)
        lbl_p = src_def / "labels" / f"apple_def_{i}.txt"
        lbl_p.parent.mkdir(parents=True, exist_ok=True)
        lbl_p.write_text(all_lines, encoding="utf-8")
        assert img_p.is_file()

    import_dataset.import_external_dataset(
        source=src_def / "images",
        name="ext_apple_defects",
        task="defects",
        source_url="https://example.org/ext-defects",
        license_name="CC BY 4.0",
        classes=",".join(data_utils.DEFECT_CLASSES),
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    # 3. Import separate held-out real-world phone photos
    rw_dir = tmp_path / "phone_holdout"
    for i in range(2):
        seed += 1
        _make_distinct_image(rw_dir / f"phone_{i}.jpg", seed=seed)
    import_custom_images.import_custom_photos(
        source=rw_dir,
        task="real_world_test",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    # 4. Run validation, deduplication, label normalization, cluster splitting, and annotation preview
    assert validate_images.validate_image_directory(source=data_dir / "staging", data_dir=data_dir)["invalid"] == 0
    assert deduplicate.run_deduplication(data_dir=data_dir, manifest_dir=manifest_dir)["cross_split_leakage"] == 0
    assert normalize_labels.normalize_freshness_labels(data_dir=data_dir, manifest_dir=manifest_dir)["needs_review_count"] == 0

    split_out = split_dataset.split_staged_datasets(
        task="all",
        seed=42,
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )
    assert sum(split_out["freshness_splits"].values()) == 12
    assert all(split_out["freshness_splits"][s] == 4 for s in ("train", "val", "test"))
    assert split_out["defect_splits"] == {"train": 1, "val": 1, "test": 1}

    previews = preview_annotations.generate_annotation_previews(
        dataset_root=data_dir / "processed" / "apple_defects",
        count=3,
        artifacts_dir=artifacts_dir,
    )
    assert previews["generated"] == 3

    # 5. Run readiness gate -> must pass cleanly with zero blockers!
    readiness = prepare_all_data.evaluate_dataset_readiness(
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        artifacts_dir=artifacts_dir,
        freshness_min_per_class=3,
        apple_mask_min=3,
        defect_minimums={cls: 1 for cls in data_utils.DEFECT_CLASSES[1:]},
        real_world_min=2,
    )
    assert readiness["ready_for_training"] is True, f"Unexpected blockers: {readiness['blockers']}"
    assert readiness["blockers"] == []
    assert Path(readiness["readiness_report_path"]).is_file()
    assert Path(split_out["version_path"]).is_file()


def test_dataset_discovery_flags_undocumented_and_unregistered_sources(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir)

    data_utils.upsert_source_registry(
        {
            "dataset_name": "valid_ds",
            "task": "freshness",
            "source_url": "https://example.org/valid",
            "license": "CC BY 4.0",
        },
        manifest_dir=manifest_dir,
    )
    data_utils.upsert_source_registry(
        {
            "dataset_name": "no_license_ds",
            "task": "freshness",
            "source_url": "https://example.org/missing-lic",
            "license": "",
        },
        manifest_dir=manifest_dir,
    )
    data_utils.append_manifest(
        [{"image_id": "img-unreg", "task": "freshness", "source_dataset": "ghost_ds"}],
        manifest_path=manifest_dir / "apple_dataset_manifest.csv",
    )
    (data_dir / "staging" / "freshness" / "rogue_folder").mkdir(parents=True)

    disc = prepare_all_data.discover_registered_datasets(data_dir=data_dir, manifest_dir=manifest_dir)
    assert disc["registered_sources"] == ["valid_ds"]
    assert disc["undocumented_sources"] == ["no_license_ds"]
    assert disc["unregistered_manifest_sources"] == ["ghost_ds"]
    assert disc["unregistered_staging_folders"] == ["freshness/rogue_folder"]


def test_normalize_labels_validates_defect_categories_and_inconsistent_duplicates(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    artifacts_dir = tmp_path / "artifacts"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir, artifacts_dir=artifacts_dir)

    shared_sha = "a" * 64
    rows = [
        {
            "image_id": "dup-1",
            "task": "freshness",
            "source_dataset": "src_a",
            "freshness_label": "fresh",
            "defect_labels": "bruises; dark spot",
            "sha256": shared_sha,
        },
        {
            "image_id": "dup-2",
            "task": "freshness",
            "source_dataset": "src_b",
            "freshness_label": "decayed",
            "defect_labels": "unknown_blemish",
            "sha256": shared_sha,
        },
    ]
    data_utils.append_manifest(rows, manifest_path=manifest_dir / "apple_dataset_manifest.csv")

    report = normalize_labels.normalize_freshness_labels(
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        artifacts_dir=artifacts_dir,
    )
    assert report["valid_defect_label_rows"] == 1
    assert report["invalid_defect_label_count"] == 1
    assert report["inconsistent_label_count"] == 1
    assert report["needs_review_count"] == 2
    assert Path(report["report_path"]).is_file()

    updated = {r["image_id"]: r for r in data_utils.read_manifest(manifest_dir / "apple_dataset_manifest.csv")}
    assert updated["dup-1"]["defect_labels"] == "bruise;dark_spot"
    assert updated["dup-1"]["freshness_label"] == "needs_review"
    assert updated["dup-2"]["freshness_label"] == "needs_review"


def test_prepare_all_data_8_step_orchestration_auto_splits_and_writes_full_report(tmp_path: Path) -> None:
    """Verify evaluate_dataset_readiness executes all 8 steps including automatic splitting and reporting."""
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    artifacts_dir = tmp_path / "artifacts"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir, artifacts_dir=artifacts_dir)

    seed = 800
    src_fresh = tmp_path / "ext_fresh"
    for cls in data_utils.FRESHNESS_CLASSES:
        for i in range(3):
            seed += 1
            _make_distinct_image(src_fresh / cls / f"{cls}_{i}.jpg", seed=seed)
    import_dataset.import_external_dataset(
        source=src_fresh,
        name="auto_fresh",
        task="freshness",
        source_url="https://example.org/auto-fresh",
        license_name="CC BY 4.0",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    src_def = tmp_path / "ext_def"
    all_lines = "\n".join(
        [
            "0 0.05 0.05 0.95 0.05 0.95 0.95 0.05 0.95",
            *[_distinct_defect_polygon(cid) for cid in range(1, 9)],
        ]
    ) + "\n"
    for i in range(3):
        seed += 1
        _make_distinct_image(src_def / "images" / f"def_{i}.jpg", seed=seed)
        lbl = src_def / "labels" / f"def_{i}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text(all_lines, encoding="utf-8")
    import_dataset.import_external_dataset(
        source=src_def / "images",
        name="auto_defects",
        task="defects",
        source_url="https://example.org/auto-defects",
        license_name="CC BY 4.0",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    rw_dir = tmp_path / "rw_phone"
    for i in range(2):
        seed += 1
        _make_distinct_image(rw_dir / f"rw_{i}.jpg", seed=seed)
    import_custom_images.import_custom_photos(
        source=rw_dir,
        task="real_world_test",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    # Single call executes all 8 steps (discovery -> validate -> dedup -> labels -> auto-split -> annotations -> report -> verdict)
    res = prepare_all_data.evaluate_dataset_readiness(
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        artifacts_dir=artifacts_dir,
        freshness_min_per_class=3,
        apple_mask_min=3,
        defect_minimums={cls: 1 for cls in data_utils.DEFECT_CLASSES[1:]},
        real_world_min=2,
        auto_split=True,
    )
    assert res["split_executed"] is True
    assert res["ready_for_training"] is True, f"Unexpected blockers: {res['blockers']}"
    assert res["blockers"] == []

    # Verify comprehensive dataset_report.json contains all required reporting sections
    ds_report = json.loads((artifacts_dir / "dataset_report.json").read_text(encoding="utf-8"))
    assert ds_report["total_manifest_images"] == 17
    assert ds_report["invalid_images_checked"] == 0
    assert ds_report["annotation_validation"]["valid"] is True
    assert ds_report["annotation_validation"]["images_checked"] == 3
    assert ds_report["ready_for_training"] is True
    assert ds_report["readiness_blocker_count"] == 0

    # Verify reproducible split manifests were created
    for split_name in ("train", "val", "test"):
        split_csv = manifest_dir / f"{split_name}_manifest.csv"
        assert split_csv.is_file()
        split_rows = data_utils.read_csv(split_csv)
        assert len(split_rows) > 0
        assert all(r["split"] == split_name for r in split_rows)


def test_conservative_pr3_readiness_thresholds_unchanged() -> None:
    """Guardrail ensuring conservative PR #3 dataset readiness thresholds are never weakened."""
    assert prepare_all_data.DEFAULT_FRESHNESS_MIN_PER_CLASS == 1000
    assert prepare_all_data.DEFAULT_APPLE_MASK_MIN == 3000
    assert prepare_all_data.DEFAULT_REAL_WORLD_MIN == 200
    assert prepare_all_data.DEFAULT_DEFECT_MINIMUMS == {
        "rot": 1000,
        "bruise": 700,
        "dark_spot": 700,
        "discoloration": 500,
        "mold": 300,
        "cut": 300,
        "crack": 300,
        "pest_damage": 200,
    }


def test_split_dataset_reproducible_manifests_and_blocks_near_duplicate_rw_overlap(
    tmp_path: Path,
) -> None:
    """Verify train/val/test manifests are byte-identical across runs and near-duplicate RW overlap is blocked."""
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir)

    src_fresh = tmp_path / "src_fresh"
    rw_src = tmp_path / "rw_src"
    rw_base = _make_distinct_image(rw_src / "rw_phone_0.jpg", seed=901)

    # Place a recompressed near-duplicate of the real-world test photo inside freshness staging
    near_rw = src_fresh / "fresh" / "near_rw_leak.jpg"
    near_rw.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(rw_base) as opened:
        opened.save(near_rw, format="JPEG", quality=58)

    seed = 910
    for cls in data_utils.FRESHNESS_CLASSES:
        for idx in range(3):
            seed += 1
            _make_distinct_image(src_fresh / cls / f"{cls}_{idx}.jpg", seed=seed)

    import_dataset.import_external_dataset(
        source=src_fresh,
        name="repro_ds",
        task="freshness",
        source_url="https://example.org/repro",
        license_name="CC BY 4.0",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )
    import_custom_images.import_custom_photos(
        source=rw_src,
        task="real_world_test",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    deduplicate.run_deduplication(data_dir=data_dir, manifest_dir=manifest_dir)
    normalize_labels.normalize_freshness_labels(data_dir=data_dir, manifest_dir=manifest_dir)

    run1 = split_dataset.split_staged_datasets(
        task="freshness", seed=42, data_dir=data_dir, manifest_dir=manifest_dir
    )
    assert run1["skipped_real_world_overlap"] == 1
    assert sum(run1["freshness_splits"].values()) == 12

    snap1 = {
        s: (manifest_dir / f"{s}_manifest.csv").read_text(encoding="utf-8")
        for s in ("train", "val", "test")
    }

    # Re-run splitting with identical seed -> manifests must be byte-for-byte reproducible
    run2 = split_dataset.split_staged_datasets(
        task="freshness", seed=42, data_dir=data_dir, manifest_dir=manifest_dir
    )
    snap2 = {
        s: (manifest_dir / f"{s}_manifest.csv").read_text(encoding="utf-8")
        for s in ("train", "val", "test")
    }
    assert snap1 == snap2
    assert run2["freshness_splits"] == run1["freshness_splits"]

    # Confirm near-duplicate of real_world_test never got assigned to train/val/test -> zero leakage
    post_dedup = deduplicate.run_deduplication(data_dir=data_dir, manifest_dir=manifest_dir)
    assert post_dedup["cross_split_leakage"] == 0


def test_readiness_gate_negative_cases_license_corrupt_augmented_split_annotation_and_exact_dup(
    tmp_path: Path,
) -> None:
    """Verify readiness gate rejects every mandatory failure mode on an otherwise-passing synthetic fixture."""
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    artifacts_dir = tmp_path / "artifacts"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir, artifacts_dir=artifacts_dir)

    seed = 1200
    src_fresh = tmp_path / "ext_fresh"
    for cls in data_utils.FRESHNESS_CLASSES:
        for i in range(3):
            seed += 1
            _make_distinct_image(src_fresh / cls / f"{cls}_{i}.jpg", seed=seed)
    import_dataset.import_external_dataset(
        source=src_fresh,
        name="neg_fresh",
        task="freshness",
        source_url="https://example.org/neg-fresh",
        license_name="CC BY 4.0",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    src_def = tmp_path / "ext_def"
    valid_poly = "\n".join(
        [
            "0 0.05 0.05 0.95 0.05 0.95 0.95 0.05 0.95",
            *[_distinct_defect_polygon(cid) for cid in range(1, 9)],
        ]
    ) + "\n"
    for i in range(3):
        seed += 1
        _make_distinct_image(src_def / "images" / f"def_{i}.jpg", seed=seed)
        lbl = src_def / "labels" / f"def_{i}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text(valid_poly, encoding="utf-8")
    import_dataset.import_external_dataset(
        source=src_def / "images",
        name="neg_defects",
        task="defects",
        source_url="https://example.org/neg-defects",
        license_name="CC BY 4.0",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    rw_dir = tmp_path / "rw_phone"
    for i in range(2):
        seed += 1
        _make_distinct_image(rw_dir / f"rw_{i}.jpg", seed=seed)
    import_custom_images.import_custom_photos(
        source=rw_dir,
        task="real_world_test",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    def _run_gate() -> dict:
        return prepare_all_data.evaluate_dataset_readiness(
            data_dir=data_dir,
            manifest_dir=manifest_dir,
            artifacts_dir=artifacts_dir,
            freshness_min_per_class=3,
            apple_mask_min=3,
            defect_minimums={cls: 1 for cls in data_utils.DEFECT_CLASSES[1:]},
            real_world_min=2,
            auto_split=True,
        )

    # Baseline must pass
    baseline = _run_gate()
    assert baseline["ready_for_training"] is True, f"Baseline failed: {baseline['blockers']}"

    manifest_path = manifest_dir / "apple_dataset_manifest.csv"
    clean_manifest_text = manifest_path.read_text(encoding="utf-8")

    # 1. Corrupt file in staging must fail AND remain recorded in image_rejections.csv (not clobbered by RW check)
    corrupt_staging = data_dir / "staging" / "freshness" / "neg_fresh" / "corrupt_injected.jpg"
    corrupt_staging.write_bytes(b"not-a-jpeg")
    res_corrupt = _run_gate()
    assert res_corrupt["ready_for_training"] is False
    assert res_corrupt["validation_checks"]["staging_images_invalid"] == 1
    rej_rows = data_utils.read_csv(manifest_dir / "image_rejections.csv")
    assert any("corrupt_injected.jpg" in r["path"] for r in rej_rows)
    corrupt_staging.unlink()

    # 2. Missing license metadata on a manifest row must fail gate
    rows = data_utils.read_manifest(manifest_path)
    rows[0]["license"] = ""
    data_utils.write_manifest(rows, manifest_path=manifest_path)
    res_no_lic = _run_gate()
    assert res_no_lic["ready_for_training"] is False
    assert any("license" in b.lower() for b in res_no_lic["blockers"])
    manifest_path.write_text(clean_manifest_text, encoding="utf-8")

    # 3. Marking an image is_augmented=true must prevent it from counting toward unique originals
    rows = data_utils.read_manifest(manifest_path)
    for r in rows:
        if r["task"] == "freshness" and r["freshness_label"] == "fresh":
            r["is_augmented"] = "true"
            break
    data_utils.write_manifest(rows, manifest_path=manifest_path)
    res_aug = _run_gate()
    assert res_aug["ready_for_training"] is False
    assert res_aug["freshness_counts"]["fresh"] == 2
    manifest_path.write_text(clean_manifest_text, encoding="utf-8")

    # 4. Invalid split value in manifest must fail gate
    rows = data_utils.read_manifest(manifest_path)
    rows[0]["split"] = "invalid_split_name"
    data_utils.write_manifest(rows, manifest_path=manifest_path)
    res_bad_split = _run_gate()
    assert res_bad_split["ready_for_training"] is False
    assert any("invalid split" in b.lower() for b in res_bad_split["blockers"])
    manifest_path.write_text(clean_manifest_text, encoding="utf-8")

    # 5. Missing class-0 apple polygon in processed defect label must fail gate
    any_lbl = next((data_dir / "processed" / "apple_defects" / "labels" / "train").glob("*.txt"))
    orig_lbl_text = any_lbl.read_text(encoding="utf-8")
    any_lbl.write_text("1 0.2 0.2 0.4 0.2 0.4 0.4 0.2 0.4\n", encoding="utf-8")
    res_bad_ann = _run_gate()
    assert res_bad_ann["ready_for_training"] is False
    assert res_bad_ann["validation_checks"]["annotation_critical_errors"] >= 1
    any_lbl.write_text(orig_lbl_text, encoding="utf-8")

    # 6. Unresolved exact duplicate in manifest must fail gate and preserve review_status once resolved
    rows = data_utils.read_manifest(manifest_path)
    dup_clone = dict(rows[0])
    dup_clone["image_id"] = "exact-dup-clone-001"
    dup_clone["split"] = rows[0]["split"]
    rows.append(dup_clone)
    data_utils.write_manifest(rows, manifest_path=manifest_path)
    res_exact_dup = _run_gate()
    assert res_exact_dup["ready_for_training"] is False
    assert res_exact_dup["validation_checks"]["pending_exact_duplicates"] == 1
    # Mark exact duplicate resolved -> deduplicate preserves resolved status
    dup_csv = manifest_dir / "duplicates.csv"
    dup_entries = data_utils.read_csv(dup_csv)
    assert len(dup_entries) == 1
    dup_entries[0]["review_status"] = "resolved"
    data_utils.write_csv(dup_csv, dup_entries, deduplicate.EXACT_FIELDS)
    recheck = deduplicate.run_deduplication(data_dir=data_dir, manifest_dir=manifest_dir)
    assert recheck["pending_exact_duplicates"] == 0
    manifest_path.write_text(clean_manifest_text, encoding="utf-8")

    # Confirm clean state passes again
    final_ok = _run_gate()
    assert final_ok["ready_for_training"] is True


def test_split_dataset_group_by_source_isolates_sources_across_splits(tmp_path: Path) -> None:
    """Verify --group-by-source keeps every image from a source_dataset within a single split."""
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    artifacts_dir = tmp_path / "artifacts"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir, artifacts_dir=artifacts_dir)

    seed = 1500
    for src_idx in range(3):
        src_root = tmp_path / f"source_{src_idx}"
        for i in range(2):
            seed += 1
            _make_distinct_image(src_root / "fresh" / f"img_{src_idx}_{i}.jpg", seed=seed)
        import_dataset.import_external_dataset(
            source=src_root,
            name=f"external_src_{src_idx}",
            task="freshness",
            source_url=f"https://example.org/src-{src_idx}",
            license_name="CC BY 4.0",
            data_dir=data_dir,
            manifest_dir=manifest_dir,
        )

    normalize_labels.normalize_freshness_labels(data_dir=data_dir, manifest_dir=manifest_dir)
    res = split_dataset.split_staged_datasets(
        task="freshness",
        seed=42,
        group_by_source=True,
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )
    assert res["freshness_splits"] == {"train": 2, "val": 2, "test": 2}

    report = dataset_report.generate_dataset_report(
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        artifacts_dir=artifacts_dir,
    )
    assert report["sources_spanning_multiple_splits"] == []
    assert len(report["source_split_distribution"]) == 3


def test_dataset_report_calculates_imbalance_and_writes_json_and_csv(tmp_path: Path) -> None:
    """Verify dataset_report computes imbalance ratio, split stats, defect counts, and writes JSON + CSV."""
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    artifacts_dir = tmp_path / "artifacts"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir, artifacts_dir=artifacts_dir)

    rows = [
        {"image_id": f"f{i}", "task": "freshness", "source_dataset": "s1", "freshness_label": "fresh", "split": "train"}
        for i in range(6)
    ] + [
        {"image_id": f"r{i}", "task": "freshness", "source_dataset": "s1", "freshness_label": "ripe", "split": "val"}
        for i in range(3)
    ] + [
        {"image_id": f"o{i}", "task": "freshness", "source_dataset": "s2", "freshness_label": "overripe", "split": "test"}
        for i in range(2)
    ] + [
        {"image_id": f"d{i}", "task": "freshness", "source_dataset": "s2", "freshness_label": "decayed", "split": "train"}
        for i in range(2)
    ]
    data_utils.append_manifest(rows, manifest_path=manifest_dir / "apple_dataset_manifest.csv")

    report = dataset_report.generate_dataset_report(
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        artifacts_dir=artifacts_dir,
        readiness_status=False,
        readiness_blockers=["sample blocker"],
    )
    assert report["total_manifest_images"] == 13
    assert report["freshness_imbalance_ratio"] == 3.0
    assert report["sources_spanning_multiple_splits"] == ["s1", "s2"]
    assert report["ready_for_training"] is False
    assert report["readiness_blocker_count"] == 1
    assert (artifacts_dir / "dataset_report.json").is_file()
    assert (artifacts_dir / "dataset_report.csv").is_file()


def test_readiness_gate_detects_missing_class_insufficient_defects_bad_schema_and_corrupt_version(
    tmp_path: Path,
) -> None:
    """Verify readiness gate catches missing split class, insufficient defect class, bad CSV schema, and corrupt version JSON."""
    data_dir = tmp_path / "data"
    manifest_dir = data_dir / "manifests"
    artifacts_dir = tmp_path / "artifacts"
    data_utils.ensure_dirs(data_dir=data_dir, manifest_dir=manifest_dir, artifacts_dir=artifacts_dir)

    seed = 1700
    src_fresh = tmp_path / "ext_fresh"
    for cls in data_utils.FRESHNESS_CLASSES:
        for i in range(3):
            seed += 1
            _make_distinct_image(src_fresh / cls / f"{cls}_{i}.jpg", seed=seed)
    import_dataset.import_external_dataset(
        source=src_fresh,
        name="schema_fresh",
        task="freshness",
        source_url="https://example.org/schema-fresh",
        license_name="CC BY 4.0",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    src_def = tmp_path / "ext_def"
    # Deliberately omit class 8 (pest_damage) on one of the 3 images so pest_damage count = 2 (< min 3)
    full_lines = "\n".join(
        ["0 0.05 0.05 0.95 0.05 0.95 0.95 0.05 0.95"]
        + [_distinct_defect_polygon(cid) for cid in range(1, 9)]
    ) + "\n"
    no_pest_lines = "\n".join(
        ["0 0.05 0.05 0.95 0.05 0.95 0.95 0.05 0.95"]
        + [_distinct_defect_polygon(cid) for cid in range(1, 8)]
    ) + "\n"
    for i in range(3):
        seed += 1
        _make_distinct_image(src_def / "images" / f"d_{i}.jpg", seed=seed)
        lbl = src_def / "labels" / f"d_{i}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text(no_pest_lines if i == 2 else full_lines, encoding="utf-8")
    import_dataset.import_external_dataset(
        source=src_def / "images",
        name="schema_def",
        task="defects",
        source_url="https://example.org/schema-def",
        license_name="CC BY 4.0",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    rw_dir = tmp_path / "rw"
    for i in range(2):
        seed += 1
        _make_distinct_image(rw_dir / f"p_{i}.jpg", seed=seed)
    import_custom_images.import_custom_photos(
        source=rw_dir,
        task="real_world_test",
        data_dir=data_dir,
        manifest_dir=manifest_dir,
    )

    # 1. Insufficient pest_damage instances (2 < 3) must fail gate
    res_insufficient = prepare_all_data.evaluate_dataset_readiness(
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        artifacts_dir=artifacts_dir,
        freshness_min_per_class=3,
        apple_mask_min=3,
        defect_minimums={cls: 3 for cls in data_utils.DEFECT_CLASSES[1:]},
        real_world_min=2,
        auto_split=True,
    )
    assert res_insufficient["ready_for_training"] is False
    assert any("pest_damage: 2" in b for b in res_insufficient["blockers"])

    # 2. Missing freshness class in val split must fail gate
    val_overripe = list((data_dir / "processed" / "apple_freshness" / "val" / "overripe").glob("*"))
    for p in val_overripe:
        p.unlink()
    res_missing_cls = prepare_all_data.evaluate_dataset_readiness(
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        artifacts_dir=artifacts_dir,
        freshness_min_per_class=3,
        apple_mask_min=3,
        defect_minimums={cls: 1 for cls in data_utils.DEFECT_CLASSES[1:]},
        real_world_min=2,
        auto_split=False,
    )
    assert res_missing_cls["ready_for_training"] is False
    assert any("missing class(es): overripe" in b for b in res_missing_cls["blockers"])

    # 3. Corrupted dataset_version.json and missing manifest CSV header column must fail gate
    (manifest_dir / "dataset_version.json").write_text("{not-valid-json", encoding="utf-8")
    (manifest_dir / "apple_dataset_manifest.csv").write_text("image_id,task\nx1,freshness\n", encoding="utf-8")
    res_bad_meta = prepare_all_data.evaluate_dataset_readiness(
        data_dir=data_dir,
        manifest_dir=manifest_dir,
        artifacts_dir=artifacts_dir,
        freshness_min_per_class=1,
        apple_mask_min=1,
        defect_minimums={cls: 1 for cls in data_utils.DEFECT_CLASSES[1:]},
        real_world_min=1,
        auto_split=False,
    )
    assert res_bad_meta["ready_for_training"] is False
    assert any("dataset version metadata" in b.lower() for b in res_bad_meta["blockers"])
    assert any("missing required column" in b.lower() for b in res_bad_meta["blockers"])




