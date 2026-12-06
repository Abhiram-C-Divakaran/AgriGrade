from __future__ import annotations

from collections import defaultdict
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
    MANIFEST_DIR,
    read_csv,
    read_manifest,
    write_csv,
    write_json,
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

CANONICAL_DEFECTS = set(DEFECT_CLASSES[1:])
DEFECT_ALIASES = {
    "rotten": "rot",
    "decay": "rot",
    "moldy": "mold",
    "mould": "mold",
    "bruises": "bruise",
    "bruising": "bruise",
    "dark_spots": "dark_spot",
    "darkspot": "dark_spot",
    "spot": "dark_spot",
    "black_spot": "dark_spot",
    "cuts": "cut",
    "cracks": "crack",
    "cracking": "crack",
    "discolored": "discoloration",
    "pest": "pest_damage",
    "insect_damage": "pest_damage",
    "worm_damage": "pest_damage",
}

REVIEW_FIELDS = ["image_id", "source_dataset", "original_label", "suggested_label", "review_status"]


def _normalize_defect_list(raw_defects: str) -> tuple[list[str], list[str]]:
    if not raw_defects.strip():
        return [], []
    normalized: list[str] = []
    invalid: list[str] = []
    tokens = [
        tok.strip().lower().replace("-", "_").replace(" ", "_")
        for tok in raw_defects.replace(",", ";").split(";")
        if tok.strip()
    ]
    for tok in tokens:
        if tok in CANONICAL_DEFECTS:
            if tok not in normalized:
                normalized.append(tok)
        elif tok in DEFECT_ALIASES:
            mapped = DEFECT_ALIASES[tok]
            if mapped not in normalized:
                normalized.append(mapped)
        else:
            invalid.append(tok)
    return normalized, invalid


def normalize_freshness_labels(
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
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
    invalid_defect_labels: list[dict[str, str]] = []
    normalized_count = 0
    resolved_from_queue = 0
    valid_defect_rows = 0

    for row in rows:
        task = row.get("task", "").strip().lower()
        img_id = row.get("image_id", "").strip()

        # Validate & normalize optional defect_labels across any row that carries them
        raw_defects = row.get("defect_labels", "").strip()
        if raw_defects:
            norm_defects, bad_defects = _normalize_defect_list(raw_defects)
            if bad_defects:
                invalid_defect_labels.append(
                    {
                        "image_id": img_id,
                        "source_dataset": row.get("source_dataset", ""),
                        "invalid_labels": ";".join(bad_defects),
                        "raw_defect_labels": raw_defects,
                    }
                )
            else:
                row["defect_labels"] = ";".join(norm_defects)
                valid_defect_rows += 1

        if task != "freshness":
            continue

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

    # Detect inconsistent freshness labels across exact-duplicate SHA-256 records
    freshness_by_sha: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row.get("task", "").strip().lower() != "freshness":
            continue
        sha = row.get("sha256", "").strip()
        lbl = row.get("freshness_label", "").strip().lower()
        if sha and lbl in CANONICAL:
            freshness_by_sha[sha].append(row)

    inconsistent_labels: list[dict[str, Any]] = []
    queued_ids = {item["image_id"] for item in pending_review}
    for sha, sha_rows in sorted(freshness_by_sha.items()):
        distinct = sorted({r["freshness_label"] for r in sha_rows})
        if len(distinct) > 1:
            inconsistent_labels.append(
                {
                    "sha256": sha,
                    "conflicting_labels": distinct,
                    "image_ids": [r.get("image_id", "") for r in sha_rows],
                    "sources": sorted({r.get("source_dataset", "") for r in sha_rows}),
                }
            )
            for r in sha_rows:
                rid = r.get("image_id", "")
                prev = existing_review.get(rid)
                # Only hold conflicting rows if not already explicitly resolved by a human
                if prev and prev.get("review_status", "").strip().lower() == "resolved":
                    continue
                if rid and rid not in queued_ids:
                    queued_ids.add(rid)
                    orig_lbl = r["freshness_label"]
                    r["freshness_label"] = "needs_review"
                    r["annotation_status"] = "needs_review"
                    pending_review.append(
                        {
                            "image_id": rid,
                            "source_dataset": r.get("source_dataset", ""),
                            "original_label": f"conflict:{orig_lbl}",
                            "suggested_label": "",
                            "review_status": "pending",
                        }
                    )

    write_manifest(rows, manifest_path=manifest_path)
    write_csv(review_path, pending_review, REVIEW_FIELDS)

    report = {
        "normalized_count": normalized_count,
        "resolved_from_queue": resolved_from_queue,
        "needs_review_count": len(pending_review),
        "valid_defect_label_rows": valid_defect_rows,
        "invalid_defect_label_count": len(invalid_defect_labels),
        "invalid_defect_labels": invalid_defect_labels,
        "inconsistent_label_count": len(inconsistent_labels),
        "inconsistent_labels": inconsistent_labels,
        "review_path": str(review_path),
    }
    write_json(artifacts_dir / "label_validation_report.json", report)
    report["report_path"] = str(artifacts_dir / "label_validation_report.json")
    return report


def main() -> None:
    summary = normalize_freshness_labels(
        data_dir=DATA_DIR,
        manifest_dir=MANIFEST_DIR,
        artifacts_dir=ARTIFACTS_DIR,
    )
    print(f"Freshness labels normalized: {summary['normalized_count']}")
    print(f"Freshness labels resolved from review queue: {summary['resolved_from_queue']}")
    print(f"Freshness labels needing manual review: {summary['needs_review_count']}")
    print(f"Invalid defect labels: {summary['invalid_defect_label_count']}")
    print(f"Inconsistent duplicate freshness labels: {summary['inconsistent_label_count']}")


if __name__ == "__main__":
    main()
