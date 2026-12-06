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


def generate_dataset_report(
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
    manifest = read_manifest(resolved_manifest_dir / "apple_dataset_manifest.csv")

    freshness: Counter = Counter()
    splits: Counter = Counter()
    sources: Counter = Counter()
    rejected = 0
    unlabeled = 0

    for row in manifest:
        sources[row.get("source_dataset", "unknown") or "unknown"] += 1
        splits[row.get("split", "unsplit") or "unsplit"] += 1
        if row.get("task") == "freshness":
            freshness[row.get("freshness_label", "unlabeled") or "unlabeled"] += 1
        if row.get("rejection_reason"):
            rejected += 1
        if row.get("annotation_status") in {"", "unlabeled", "needs_review"}:
            unlabeled += 1

    duplicates = read_csv(resolved_manifest_dir / "duplicates.csv")
    near_duplicates = read_csv(resolved_manifest_dir / "near_duplicates.csv")
    pending_near = sum(1 for row in near_duplicates if row.get("review_status") != "resolved")
    leakage = read_csv(resolved_manifest_dir / "cross_split_leakage.csv")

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
        "freshness_counts": {cls: freshness.get(cls, 0) for cls in FRESHNESS_CLASSES},
        "freshness_other_labels": {
            k: v for k, v in freshness.items() if k not in FRESHNESS_CLASSES
        },
        "freshness_imbalance_ratio": imbalance_ratio,
        "split_counts": dict(splits),
        "source_counts": dict(sources),
        "processed_freshness_splits": processed_freshness_splits,
        "processed_defect_splits": processed_defect_splits,
        "defect_instances": {cls: defect_counts.get(cls, 0) for cls in DEFECT_CLASSES},
        "rejected": rejected,
        "unlabeled_or_needs_review": unlabeled,
        "exact_duplicate_records": len(duplicates),
        "near_duplicate_pairs": len(near_duplicates),
        "pending_near_duplicate_pairs": pending_near,
        "cross_split_leakage_records": len(leakage),
        "real_world_test_images": real_world_count,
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
