from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.data_utils import (
    DATA_DIR,
    MANIFEST_DIR,
    iter_images,
    read_csv,
    read_manifest,
    sha256_file,
    write_csv,
)

EXACT_FIELDS = ["duplicate_image_id", "canonical_image_id", "sha256", "cross_split", "review_status"]
NEAR_FIELDS = [
    "image_a",
    "image_b",
    "hash_distance",
    "same_source",
    "cross_split",
    "recommended_action",
    "review_status",
]
LEAKAGE_FIELDS = [
    "leakage_scope",
    "leakage_type",
    "split_a",
    "item_a",
    "split_b",
    "item_b",
    "detail",
]


def _scan_directory_split_leakage(
    scope: str,
    split_dirs: dict[str, Path],
) -> list[dict[str, str]]:
    """Detect exact SHA-256 duplicates shared across train/val/test/real_world_test folders."""
    hashes_by_split: dict[str, dict[str, str]] = {}
    for split_name, folder in split_dirs.items():
        if not folder.exists():
            continue
        split_hashes: dict[str, str] = {}
        for img_path in iter_images(folder):
            try:
                digest = sha256_file(img_path)
            except OSError:
                continue
            split_hashes.setdefault(digest, str(img_path))
        if split_hashes:
            hashes_by_split[split_name] = split_hashes

    leakage: list[dict[str, str]] = []
    split_names = sorted(hashes_by_split.keys())
    for idx, split_a in enumerate(split_names):
        for split_b in split_names[idx + 1 :]:
            shared = set(hashes_by_split[split_a].keys()) & set(hashes_by_split[split_b].keys())
            for digest in sorted(shared):
                leakage.append(
                    {
                        "leakage_scope": scope,
                        "leakage_type": "exact_sha256",
                        "split_a": split_a,
                        "item_a": hashes_by_split[split_a][digest],
                        "split_b": split_b,
                        "item_b": hashes_by_split[split_b][digest],
                        "detail": f"sha256={digest}",
                    }
                )
    return leakage


def run_deduplication(
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
    phash_threshold: int = 6,
) -> dict[str, Any]:
    resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
    manifest_path = resolved_manifest_dir / "apple_dataset_manifest.csv"
    rows = read_manifest(manifest_path)

    # Preserve previously reviewed exact and near-duplicate decisions across re-runs.
    existing_exact_path = resolved_manifest_dir / "duplicates.csv"
    existing_exact_statuses: dict[tuple[str, str], str] = {}
    for prev in read_csv(existing_exact_path):
        pair = tuple(sorted((prev.get("duplicate_image_id", ""), prev.get("canonical_image_id", ""))))
        status = prev.get("review_status", "").strip().lower()
        if pair[0] and pair[1] and status:
            existing_exact_statuses[pair] = status

    existing_near_path = resolved_manifest_dir / "near_duplicates.csv"
    existing_statuses: dict[tuple[str, str], str] = {}
    for prev in read_csv(existing_near_path):
        pair = tuple(sorted((prev.get("image_a", ""), prev.get("image_b", ""))))
        status = prev.get("review_status", "").strip().lower()
        if pair[0] and pair[1] and status:
            existing_statuses[pair] = status

    by_sha: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        sha = row.get("sha256", "").strip()
        if sha:
            by_sha[sha].append(row)

    exact: list[dict[str, str]] = []
    leakage: list[dict[str, str]] = []

    for sha, group in by_sha.items():
        if len(group) < 2:
            continue
        canonical = group[0]
        canonical_id = canonical.get("image_id", "")
        canonical_split = canonical.get("split", "").strip().lower()
        for duplicate in group[1:]:
            dup_id = duplicate.get("image_id", "")
            dup_split = duplicate.get("split", "").strip().lower()
            is_cross_split = bool(canonical_split and dup_split and canonical_split != dup_split)
            exact_pair_key = tuple(sorted((dup_id, canonical_id)))
            exact_status = existing_exact_statuses.get(exact_pair_key, "pending")
            exact.append(
                {
                    "duplicate_image_id": dup_id,
                    "canonical_image_id": canonical_id,
                    "sha256": sha,
                    "cross_split": str(is_cross_split).lower(),
                    "review_status": exact_status,
                }
            )
            if is_cross_split:
                leakage.append(
                    {
                        "leakage_scope": "manifest",
                        "leakage_type": "exact_sha256",
                        "split_a": canonical_split,
                        "item_a": canonical_id,
                        "split_b": dup_split,
                        "item_b": dup_id,
                        "detail": f"sha256={sha}",
                    }
                )

    # Near duplicate search is intentionally conservative. A 64-bit pHash distance
    # <= 6 is flagged for manual review and never deleted automatically.
    parsed_candidates: list[tuple[dict[str, str], int]] = []
    for row in rows:
        phash_hex = row.get("perceptual_hash", "").strip()
        if not phash_hex:
            continue
        try:
            parsed_candidates.append((row, int(phash_hex, 16)))
        except ValueError:
            continue

    near: list[dict[str, str]] = []
    for i, (left, left_int) in enumerate(parsed_candidates):
        left_sha = left.get("sha256", "").strip()
        left_id = left.get("image_id", "")
        left_split = left.get("split", "").strip().lower()
        left_src = left.get("source_dataset", "")

        for right, right_int in parsed_candidates[i + 1 :]:
            if left_sha and left_sha == right.get("sha256", "").strip():
                continue
            distance = (left_int ^ right_int).bit_count()
            if distance <= phash_threshold:
                right_id = right.get("image_id", "")
                right_split = right.get("split", "").strip().lower()
                is_cross_split = bool(left_split and right_split and left_split != right_split)
                pair_key = tuple(sorted((left_id, right_id)))
                review_status = existing_statuses.get(pair_key, "pending")
                near.append(
                    {
                        "image_a": left_id,
                        "image_b": right_id,
                        "hash_distance": str(distance),
                        "same_source": str(left_src == right.get("source_dataset", "")).lower(),
                        "cross_split": str(is_cross_split).lower(),
                        "recommended_action": "keep_in_same_split_or_remove" if is_cross_split else "manual_review",
                        "review_status": review_status,
                    }
                )
                if is_cross_split:
                    leakage.append(
                        {
                            "leakage_scope": "manifest",
                            "leakage_type": "near_phash",
                            "split_a": left_split,
                            "item_a": left_id,
                            "split_b": right_split,
                            "item_b": right_id,
                            "detail": f"hamming_distance={distance}",
                        }
                    )

    # Also verify physical split directories on disk (including real_world_test isolation).
    real_world_dir = data_dir / "real_world_test"
    freshness_dirs = {
        "train": data_dir / "processed" / "apple_freshness" / "train",
        "val": data_dir / "processed" / "apple_freshness" / "val",
        "test": data_dir / "processed" / "apple_freshness" / "test",
        "real_world_test": real_world_dir,
    }
    defects_dirs = {
        "train": data_dir / "processed" / "apple_defects" / "images" / "train",
        "val": data_dir / "processed" / "apple_defects" / "images" / "val",
        "test": data_dir / "processed" / "apple_defects" / "images" / "test",
        "real_world_test": real_world_dir,
    }
    leakage.extend(_scan_directory_split_leakage("processed_freshness", freshness_dirs))
    leakage.extend(_scan_directory_split_leakage("processed_defects", defects_dirs))

    duplicates_path = resolved_manifest_dir / "duplicates.csv"
    leakage_path = resolved_manifest_dir / "cross_split_leakage.csv"
    write_csv(duplicates_path, exact, EXACT_FIELDS)
    write_csv(existing_near_path, near, NEAR_FIELDS)
    write_csv(leakage_path, leakage, LEAKAGE_FIELDS)

    pending_exact = sum(1 for item in exact if item.get("review_status") != "resolved")
    pending_near = sum(1 for item in near if item.get("review_status") != "resolved")
    return {
        "exact_duplicates": len(exact),
        "pending_exact_duplicates": pending_exact,
        "near_duplicates": len(near),
        "pending_near_duplicates": pending_near,
        "cross_split_leakage": len(leakage),
        "duplicates_path": str(duplicates_path),
        "near_duplicates_path": str(existing_near_path),
        "leakage_path": str(leakage_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect exact SHA-256 duplicates, near-duplicate pHash pairs, and cross-split leakage."
    )
    parser.add_argument("--threshold", type=int, default=6, help="Maximum 64-bit pHash Hamming distance.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_deduplication(data_dir=DATA_DIR, manifest_dir=MANIFEST_DIR, phash_threshold=args.threshold)
    print(
        f"Exact duplicate records: {summary['exact_duplicates']} "
        f"(pending review: {summary['pending_exact_duplicates']})"
    )
    print(f"Near-duplicate pairs detected: {summary['near_duplicates']} (pending review: {summary['pending_near_duplicates']})")
    print(f"Cross-split leakage records: {summary['cross_split_leakage']}")
    print("No near duplicates were deleted automatically.")
    if summary["cross_split_leakage"] > 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
