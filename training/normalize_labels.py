from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.data_utils import (
    DATA_DIR,
    MANIFEST_DIR,
    read_csv,
    read_manifest,
    write_csv,
    write_manifest,
)

CANONICAL = {"fresh", "ripe", "overripe", "decayed"}
ALIASES = {
    "fresh_apple": "fresh",
    "apple_fresh": "fresh",
    "healthy": "fresh",
    "ripe_apple": "ripe",
    "apple_ripe": "ripe",
    "over_ripe": "overripe",
    "over-ripe": "overripe",
    "overripe_apple": "overripe",
    "apple_overripe": "overripe",
    "rotten": "decayed",
    "rotten_apple": "decayed",
    "apple_rotten": "decayed",
    "spoiled": "decayed",
    "decay": "decayed",
    "decayed_apple": "decayed",
    "apple_decayed": "decayed",
}
REVIEW_FIELDS = ["image_id", "source_dataset", "original_label", "suggested_label", "review_status"]


def normalize_freshness_labels(
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
) -> dict[str, Any]:
    resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
    manifest_path = resolved_manifest_dir / "apple_dataset_manifest.csv"
    review_path = resolved_manifest_dir / "label_review.csv"

    rows = read_manifest(manifest_path)

    # Preserve existing manual review decisions and original ambiguous labels across re-runs.
    existing_review: dict[str, dict[str, str]] = {}
    for item in read_csv(review_path):
        img_id = item.get("image_id", "").strip()
        if img_id:
            existing_review[img_id] = item

    pending_review: list[dict[str, str]] = []
    normalized_count = 0
    resolved_from_queue = 0

    for row in rows:
        if row.get("task") != "freshness":
            continue
        img_id = row.get("image_id", "").strip()
        raw = row.get("freshness_label", "").strip().lower().replace(" ", "_")
        prev = existing_review.get(img_id)

        # Apply human-approved label if reviewer resolved it in label_review.csv.
        if prev and prev.get("review_status", "").strip().lower() == "resolved":
            suggested = prev.get("suggested_label", "").strip().lower().replace(" ", "_")
            if suggested in CANONICAL:
                row["freshness_label"] = suggested
                row["annotation_status"] = "labeled"
                normalized_count += 1
                resolved_from_queue += 1
                continue

        if raw in CANONICAL:
            row["freshness_label"] = raw
            row["annotation_status"] = "labeled"
            normalized_count += 1
        elif raw in ALIASES:
            row["freshness_label"] = ALIASES[raw]
            row["annotation_status"] = "labeled"
            normalized_count += 1
        else:
            preserved_original = (
                prev.get("original_label", "").strip()
                if prev and prev.get("original_label", "").strip()
                else ("" if raw == "needs_review" else raw)
            )
            preserved_suggested = prev.get("suggested_label", "").strip() if prev else ""
            row["freshness_label"] = "needs_review"
            row["annotation_status"] = "needs_review"
            pending_review.append(
                {
                    "image_id": img_id,
                    "source_dataset": row.get("source_dataset", ""),
                    "original_label": preserved_original,
                    "suggested_label": preserved_suggested,
                    "review_status": "pending",
                }
            )

    write_manifest(rows, manifest_path=manifest_path)
    write_csv(review_path, pending_review, REVIEW_FIELDS)

    return {
        "normalized_count": normalized_count,
        "resolved_from_queue": resolved_from_queue,
        "needs_review_count": len(pending_review),
        "review_path": str(review_path),
    }


def main() -> None:
    summary = normalize_freshness_labels(data_dir=DATA_DIR, manifest_dir=MANIFEST_DIR)
    print(f"Freshness labels normalized: {summary['normalized_count']}")
    print(f"Freshness labels resolved from review queue: {summary['resolved_from_queue']}")
    print(f"Freshness labels needing manual review: {summary['needs_review_count']}")


if __name__ == "__main__":
    main()
