from __future__ import annotations

from collections import Counter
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
    FRESHNESS_CLASSES,
    MANIFEST_DIR,
    iter_images,
    read_csv,
    read_manifest,
    write_csv,
    write_json,
)


def count_segmentation_instances(root: Path) -> Counter:
    counts: Counter = Counter()
    labels_root = root / "labels"
    if not labels_root.exists():
        return counts
    for label in labels_root.rglob("*.txt"):
        for raw in label.read_text(encoding="utf-8").splitlines():
            parts = raw.strip().split()
            if not parts:
                continue
            try:
                class_id = int(parts[0])
            except ValueError:
                continue
            if 0 <= class_id < len(DEFECT_CLASSES):
                counts[DEFECT_CLASSES[class_id]] += 1
    return counts


def count_processed_freshness_splits(root: Path) -> dict[str, dict[str, int]]:
    splits: dict[str, dict[str, int]] = {}
    for split in ("train", "val", "test"):
        splits[split] = {
            cls: sum(1 for _ in iter_images(root / split / cls))
            for cls in FRESHNESS_CLASSES
        }
    return splits


def count_processed_defect_splits(root: Path) -> dict[str, int]:
    return {
        split: sum(1 for _ in iter_images(root / "images" / split))
        for split in ("train", "val", "test")
    }


def _read_optional_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def generate_dataset_report(
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    readiness_status: bool | None = None,
    readiness_blockers: list[str] | None = None,
) -> dict[str, Any]:
    resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
    manifest = read_manifest(resolved_manifest_dir / "apple_dataset_manifest.csv")

    freshness: Counter = Counter()
    splits: Counter = Counter()
    sources: Counter = Counter()
    source_split_distribution: dict[str, dict[str, int]] = {}
    rejected = 0
    unlabeled = 0

    for row in manifest:
        src_name = row.get("source_dataset", "unknown") or "unknown"
        split_name = row.get("split", "unsplit") or "unsplit"
        sources[src_name] += 1
        splits[split_name] += 1
        src_splits = source_split_distribution.setdefault(src_name, {})
        src_splits[split_name] = src_splits.get(split_name, 0) + 1
        if row.get("task") == "freshness":
            freshness[row.get("freshness_label", "unlabeled") or "unlabeled"] += 1
        if row.get("rejection_reason"):
            rejected += 1
        if row.get("annotation_status") in {"", "unlabeled", "needs_review"}:
            unlabeled += 1

    sources_spanning_multiple_splits = sorted(
        src_name
        for src_name, dist in source_split_distribution.items()
        if sum(1 for s in ("train", "val", "test") if dist.get(s, 0) > 0) > 1
    )

    validation_rows = read_csv(resolved_manifest_dir / "image_validation_report.csv")
    valid_images_checked = sum(1 for r in validation_rows if r.get("valid", "").lower() == "true")
    invalid_images_checked = sum(1 for r in validation_rows if r.get("valid", "").lower() == "false")

    duplicates = read_csv(resolved_manifest_dir / "duplicates.csv")
    pending_exact = sum(1 for row in duplicates if row.get("review_status") != "resolved")
    near_duplicates = read_csv(resolved_manifest_dir / "near_duplicates.csv")
    pending_near = sum(1 for row in near_duplicates if row.get("review_status") != "resolved")
    leakage = read_csv(resolved_manifest_dir / "cross_split_leakage.csv")
    label_review = read_csv(resolved_manifest_dir / "label_review.csv")

    label_report = _read_optional_json(artifacts_dir / "label_validation_report.json")
    annotation_summary = _read_optional_json(artifacts_dir / "annotation_validation_summary.json")

    defect_counts = count_segmentation_instances(data_dir / "processed" / "apple_defects")
    processed_freshness_splits = count_processed_freshness_splits(data_dir / "processed" / "apple_freshness")
    processed_defect_splits = count_processed_defect_splits(data_dir / "processed" / "apple_defects")
    real_world_count = sum(1 for _ in iter_images(data_dir / "real_world_test"))

    canonical_counts = [freshness.get(cls, 0) for cls in FRESHNESS_CLASSES]
    imbalance_ratio: float | None = None
    if min(canonical_counts) > 0:
        imbalance_ratio = round(max(canonical_counts) / min(canonical_counts), 2)

    payload: dict[str, Any] = {
        "total_manifest_images": len(manifest),
        "valid_images_checked": valid_images_checked,
        "invalid_images_checked": invalid_images_checked,
        "freshness_counts": {cls: freshness.get(cls, 0) for cls in FRESHNESS_CLASSES},
        "freshness_other_labels": {
            k: v for k, v in freshness.items() if k not in FRESHNESS_CLASSES
        },
        "freshness_imbalance_ratio": imbalance_ratio,
        "split_counts": dict(splits),
        "source_counts": dict(sources),
        "source_split_distribution": source_split_distribution,
        "sources_spanning_multiple_splits": sources_spanning_multiple_splits,
        "processed_freshness_splits": processed_freshness_splits,
        "processed_defect_splits": processed_defect_splits,
        "defect_instances": {cls: defect_counts.get(cls, 0) for cls in DEFECT_CLASSES},
        "rejected": rejected,
        "unlabeled_or_needs_review": unlabeled,
        "pending_label_review": len(label_review),
        "invalid_defect_label_count": int(label_report.get("invalid_defect_label_count", 0)),
        "inconsistent_label_count": int(label_report.get("inconsistent_label_count", 0)),
        "exact_duplicate_records": len(duplicates),
        "pending_exact_duplicate_records": pending_exact,
        "near_duplicate_pairs": len(near_duplicates),
        "pending_near_duplicate_pairs": pending_near,
        "cross_split_leakage_records": len(leakage),
        "annotation_validation": {
            "images_checked": int(annotation_summary.get("images_checked", 0)),
            "orphan_label_count": int(annotation_summary.get("orphan_label_count", 0)),
            "critical_error_count": int(annotation_summary.get("critical_error_count", 0)),
            "valid": bool(annotation_summary.get("valid", False)) if annotation_summary else None,
        },
        "real_world_test_images": real_world_count,
        "ready_for_training": readiness_status,
        "readiness_blocker_count": len(readiness_blockers) if readiness_blockers is not None else None,
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    write_json(artifacts_dir / "dataset_report.json", payload)

    rows = [
        {
            "metric": key,
            "value": json.dumps(value, sort_keys=True) if isinstance(value, dict) else str(value),
        }
        for key, value in payload.items()
    ]
    write_csv(artifacts_dir / "dataset_report.csv", rows, ["metric", "value"])
    return payload


def main() -> None:
    payload = generate_dataset_report(
        data_dir=DATA_DIR,
        manifest_dir=MANIFEST_DIR,
        artifacts_dir=ARTIFACTS_DIR,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    print("\nClass warnings:")
    for defect in DEFECT_CLASSES[1:]:
        count = payload["defect_instances"].get(defect, 0)
        if count < 200:
            print(
                f"WARNING: {defect} has only {count} annotated instances; "
                "collect more examples before final training."
            )


if __name__ == "__main__":
    main()
