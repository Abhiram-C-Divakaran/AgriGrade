from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shutil
import sys
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.data_utils import (
    DATA_DIR,
    DEFECT_CLASSES,
    FRESHNESS_CLASSES,
    MANIFEST_DIR,
    MASTER_FIELDS,
    ROOT,
    ensure_dirs,
    iter_images,
    load_source_registry,
    read_csv,
    read_manifest,
    sha256_file,
    write_csv,
    write_json,
    write_manifest,
)
from training.validate_annotations import validate_label

DEFAULT_SEED = 42
DEFAULT_TRAIN_RATIO = 0.70
DEFAULT_VAL_RATIO = 0.15


class _UnionFind:
    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        root = self._parent.setdefault(item, item)
        if root != item:
            root = self.find(root)
            self._parent[item] = root
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Deterministic canonical root (lexicographically smaller)
            if ra < rb:
                self._parent[rb] = ra
            else:
                self._parent[ra] = rb


def _resolve_image_path(row: dict[str, str], data_dir: Path) -> Path | None:
    raw_path = row.get("current_path", "").strip()
    if not raw_path:
        return None
    candidate = Path(raw_path)
    if candidate.is_file():
        return candidate
    rel_to_parent = data_dir.parent / raw_path
    if rel_to_parent.is_file():
        return rel_to_parent
    rel_to_root = ROOT / raw_path
    if rel_to_root.is_file():
        return rel_to_root
    return None


def _resolve_defect_label(
    row: dict[str, str],
    image_path: Path,
    extra_labels_dir: Path | None = None,
) -> Path | None:
    image_id = row.get("image_id", "").strip()
    original_stem = Path(row.get("original_filename", "")).stem
    candidates: list[Path] = []
    if extra_labels_dir is not None:
        if image_id:
            candidates.append(extra_labels_dir / f"{image_id}.txt")
        if original_stem:
            candidates.append(extra_labels_dir / f"{original_stem}.txt")
    candidates.extend(
        [
            image_path.parent / "labels" / f"{image_path.stem}.txt",
            image_path.with_suffix(".txt"),
            image_path.parent.parent / "labels" / f"{image_path.stem}.txt",
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _partition_clusters(
    clusters: list[list[dict[str, str]]],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple[list[list[dict[str, str]]], list[list[dict[str, str]]], list[list[dict[str, str]]]]:
    ordered = sorted(clusters, key=lambda grp: min(r.get("image_id", "") for r in grp))
    rng = random.Random(seed)
    rng.shuffle(ordered)
    count = len(ordered)
    if count == 0:
        return [], [], []
    if count == 1:
        return ordered, [], []
    if count == 2:
        return ordered[:1], ordered[1:], []

    val_count = max(1, int(round(count * val_ratio)))
    test_count = max(1, int(round(count * max(0.0, 1.0 - train_ratio - val_ratio))))
    train_count = count - val_count - test_count
    if train_count < 1:
        train_count = 1
        remaining = count - train_count
        val_count = max(1, remaining // 2)
        test_count = remaining - val_count
    return (
        ordered[:train_count],
        ordered[train_count : train_count + val_count],
        ordered[train_count + val_count :],
    )


def _clear_directory(path: Path) -> None:
    if not path.exists():
        return
    for child in list(path.iterdir()):
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink(missing_ok=True)


def split_staged_datasets(
    task: str = "all",
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    seed: int = DEFAULT_SEED,
    defect_labels_dir: Path | None = None,
    group_by_source: bool = False,
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
) -> dict[str, Any]:
    """Create leakage-free train/val/test splits for EfficientNet freshness & YOLO11-seg defects."""
    if train_ratio <= 0.0 or val_ratio < 0.0 or (train_ratio + val_ratio) >= 1.0:
        raise ValueError(
            f"Invalid split ratios (train={train_ratio}, val={val_ratio}); require train > 0 and train + val < 1."
        )

    resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
    ensure_dirs(data_dir=data_dir, manifest_dir=resolved_manifest_dir)

    manifest_path = resolved_manifest_dir / "apple_dataset_manifest.csv"
    rows = read_manifest(manifest_path)
    if not rows:
        return {
            "seed": seed,
            "freshness_splits": {"train": 0, "val": 0, "test": 0},
            "defect_splits": {"train": 0, "val": 0, "test": 0},
            "skipped_exact_duplicates": 0,
            "skipped_real_world_overlap": 0,
            "skipped_unreviewed_or_invalid": 0,
        }

    # Protect held-out real-world test hashes (both manifest rows and physical files on disk)
    # so zero exact or near-duplicate overlap can ever enter train/val/test.
    real_world_hashes = {
        row.get("sha256", "").strip()
        for row in rows
        if row.get("sha256", "").strip()
        and (row.get("task") == "real_world_test" or row.get("split") == "real_world_test")
    }
    for rw_file in iter_images(data_dir / "real_world_test"):
        try:
            real_world_hashes.add(sha256_file(rw_file))
        except OSError:
            continue

    # Build atomic leakage-prevention clusters:
    # 1) parent_image_id augmentation families
    # 2) near-duplicate pHash pairs from near_duplicates.csv
    # 3) optional source_dataset grouping (--group-by-source) to keep each source within one split
    uf = _UnionFind()
    source_anchor: dict[tuple[str, str, str], str] = {}
    for row in rows:
        img_id = row.get("image_id", "").strip()
        if not img_id:
            continue
        uf.find(img_id)
        parent_id = row.get("parent_image_id", "").strip()
        if parent_id:
            uf.union(img_id, parent_id)
        if group_by_source:
            row_task = row.get("task", "").strip().lower()
            src_name = row.get("source_dataset", "").strip()
            row_cls = row.get("freshness_label", "").strip().lower() if row_task == "freshness" else ""
            if row_task in {"freshness", "defects"} and src_name:
                key = (row_task, row_cls, src_name)
                if key in source_anchor:
                    uf.union(img_id, source_anchor[key])
                else:
                    source_anchor[key] = img_id

    for pair in read_csv(resolved_manifest_dir / "near_duplicates.csv"):
        img_a = pair.get("image_a", "").strip()
        img_b = pair.get("image_b", "").strip()
        if img_a and img_b:
            uf.union(img_a, img_b)

    real_world_cluster_roots = {
        uf.find(row.get("image_id", "").strip())
        for row in rows
        if row.get("image_id", "").strip()
        and (row.get("task") == "real_world_test" or row.get("split") == "real_world_test")
    }

    skipped_exact = 0
    skipped_rw = 0
    skipped_invalid = 0

    freshness_summary: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    freshness_by_class: dict[str, dict[str, int]] = {
        split: {cls: 0 for cls in FRESHNESS_CLASSES} for split in ("train", "val", "test")
    }
    defect_summary: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    # --- 1. Freshness classification splitting (EfficientNet-B0 ImageFolder) ---
    if task in ("all", "freshness"):
        seen_sha: set[str] = set()
        clusters_by_root: dict[str, list[tuple[dict[str, str], Path]]] = defaultdict(list)

        for row in rows:
            if row.get("task") != "freshness":
                continue
            if row.get("rejection_reason", "").strip():
                skipped_invalid += 1
                continue
            label = row.get("freshness_label", "").strip().lower()
            status = row.get("annotation_status", "").strip().lower()
            if label not in FRESHNESS_CLASSES or status in {"needs_review", "unlabeled"}:
                skipped_invalid += 1
                continue
            sha = row.get("sha256", "").strip()
            cluster_key = uf.find(row.get("image_id", "").strip())
            if (sha and sha in real_world_hashes) or cluster_key in real_world_cluster_roots:
                skipped_rw += 1
                continue
            if sha and sha in seen_sha:
                skipped_exact += 1
                continue
            img_path = _resolve_image_path(row, data_dir)
            if img_path is None:
                skipped_invalid += 1
                continue
            if sha:
                seen_sha.add(sha)
            clusters_by_root[cluster_key].append((row, img_path))

        if clusters_by_root:
            # Group clusters by their primary class (sorted deterministically) for class-stratified splitting.
            clusters_per_class: dict[str, list[list[tuple[dict[str, str], Path]]]] = defaultdict(list)
            for cluster_key in sorted(clusters_by_root.keys()):
                members = clusters_by_root[cluster_key]
                primary_cls = members[0][0]["freshness_label"].strip().lower()
                clusters_per_class[primary_cls].append(members)

            out_root = data_dir / "processed" / "apple_freshness"
            _clear_directory(out_root)
            for split_name in ("train", "val", "test"):
                for cls in FRESHNESS_CLASSES:
                    (out_root / split_name / cls).mkdir(parents=True, exist_ok=True)

            freshness_manifest_rows: list[dict[str, str]] = []
            for cls_idx, cls in enumerate(FRESHNESS_CLASSES):
                cls_clusters = clusters_per_class.get(cls, [])
                if not cls_clusters:
                    continue
                # Extract row lists for partitioning while retaining paths via image_id lookup
                path_by_id = {r["image_id"]: p for grp in cls_clusters for r, p in grp}
                row_clusters = [[r for r, _p in grp] for grp in cls_clusters]
                train_c, val_c, test_c = _partition_clusters(
                    row_clusters,
                    train_ratio=train_ratio,
                    val_ratio=val_ratio,
                    seed=seed + cls_idx,
                )
                for split_name, split_clusters in (("train", train_c), ("val", val_c), ("test", test_c)):
                    for grp in split_clusters:
                        for row in grp:
                            row_cls = row["freshness_label"].strip().lower()
                            src_path = path_by_id[row["image_id"]]
                            dest = out_root / split_name / row_cls / f"{row['image_id']}{src_path.suffix.lower()}"
                            shutil.copy2(src_path, dest)
                            row["split"] = split_name
                            freshness_summary[split_name] += 1
                            freshness_by_class[split_name][row_cls] += 1
                            try:
                                rel_dest = str(dest.relative_to(data_dir.parent))
                            except ValueError:
                                rel_dest = str(dest)
                            freshness_manifest_rows.append(
                                {
                                    "image_path": rel_dest,
                                    "class": row_cls,
                                    "split": split_name,
                                    "image_id": row.get("image_id", ""),
                                    "source_path": row.get("current_path", ""),
                                    "original_filename": row.get("original_filename", ""),
                                    "dataset_source": row.get("source_dataset", ""),
                                    "source_url": row.get("source_url", ""),
                                    "license": row.get("license", ""),
                                    "sha256": row.get("sha256", ""),
                                    "perceptual_hash": row.get("perceptual_hash", ""),
                                    "parent_image_id": row.get("parent_image_id", ""),
                                }
                            )

            # Synchronize processed freshness manifest & provenance JSON so evaluation reports
            # never embed stale provenance from earlier legacy splits.
            proc_manifest_path = data_dir / "processed" / "apple_freshness_manifest.csv"
            freshness_manifest_rows.sort(key=lambda item: (item["split"], item["class"], item["image_id"]))
            write_csv(
                proc_manifest_path,
                freshness_manifest_rows,
                [
                    "image_path",
                    "class",
                    "split",
                    "image_id",
                    "source_path",
                    "original_filename",
                    "dataset_source",
                    "source_url",
                    "license",
                    "sha256",
                    "perceptual_hash",
                    "parent_image_id",
                ],
            )
            used_sources = sorted({r["dataset_source"] for r in freshness_manifest_rows if r["dataset_source"]})
            registry_by_name = {
                src.get("dataset_name", "").strip(): src for src in load_source_registry(resolved_manifest_dir)
            }
            sources_meta = {
                name: {
                    "source_url": registry_by_name.get(name, {}).get("source_url", ""),
                    "license": registry_by_name.get(name, {}).get("license", ""),
                    "license_url": registry_by_name.get(name, {}).get("license_url", ""),
                    "annotation_type": registry_by_name.get(name, {}).get("annotation_type", "classification_only"),
                    "classes_available": registry_by_name.get(name, {}).get("classes_available", ""),
                    "notes": registry_by_name.get(name, {}).get("notes", ""),
                }
                for name in used_sources
            }
            class_totals = {
                cls: sum(freshness_by_class[s][cls] for s in ("train", "val", "test"))
                for cls in FRESHNESS_CLASSES
            }
            try:
                rel_manifest = str(proc_manifest_path.relative_to(data_dir.parent))
            except ValueError:
                rel_manifest = str(proc_manifest_path)
            write_json(
                data_dir / "processed" / "apple_freshness_provenance.json",
                {
                    "dataset_name": "AgriGrade Apple Freshness Classification",
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "sources": sources_meta,
                    "total_images": sum(freshness_summary.values()),
                    "class_distribution": class_totals,
                    "split_distribution": freshness_by_class,
                    "manifest_path": rel_manifest,
                    "manifest_sha256": sha256_file(proc_manifest_path),
                    "annotation_availability": "image-level 4-class freshness labels (fresh, ripe, overripe, decayed)",
                    "leakage_prevention": "cluster-atomic Union-Find over parent_image_id session groups, sha256, and pHash <= 6 near-duplicates",
                    "seed": seed,
                },
            )

    # --- 2. Defect segmentation splitting (YOLO11-seg images/ + labels/) ---
    if task in ("all", "defects"):
        seen_sha_def: set[str] = set()
        defect_clusters_by_root: dict[str, list[tuple[dict[str, str], Path, Path]]] = defaultdict(list)

        for row in rows:
            if row.get("task") != "defects":
                continue
            if row.get("rejection_reason", "").strip():
                skipped_invalid += 1
                continue
            sha = row.get("sha256", "").strip()
            cluster_key = uf.find(row.get("image_id", "").strip())
            if (sha and sha in real_world_hashes) or cluster_key in real_world_cluster_roots:
                skipped_rw += 1
                continue
            if sha and sha in seen_sha_def:
                skipped_exact += 1
                continue
            img_path = _resolve_image_path(row, data_dir)
            if img_path is None:
                skipped_invalid += 1
                continue
            lbl_path = _resolve_defect_label(row, img_path, extra_labels_dir=defect_labels_dir)
            if lbl_path is None:
                skipped_invalid += 1
                continue
            lbl_errors, lbl_counts = validate_label(lbl_path)
            if lbl_errors:
                skipped_invalid += 1
                continue
            if sha:
                seen_sha_def.add(sha)
            present_defects = [cls for cls in DEFECT_CLASSES[1:] if lbl_counts.get(cls, 0) > 0]
            row["defect_labels"] = ";".join(present_defects)
            row["annotation_status"] = "annotated"
            defect_clusters_by_root[cluster_key].append((row, img_path, lbl_path))

        if defect_clusters_by_root:
            assets_by_id = {
                r["image_id"]: (img_p, lbl_p)
                for grp in defect_clusters_by_root.values()
                for r, img_p, lbl_p in grp
            }
            row_clusters = [
                [r for r, _ip, _lp in defect_clusters_by_root[k]]
                for k in sorted(defect_clusters_by_root.keys())
            ]
            train_c, val_c, test_c = _partition_clusters(
                row_clusters,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                seed=seed + 100,
            )

            out_root = data_dir / "processed" / "apple_defects"
            _clear_directory(out_root)
            for split_name in ("train", "val", "test"):
                (out_root / "images" / split_name).mkdir(parents=True, exist_ok=True)
                (out_root / "labels" / split_name).mkdir(parents=True, exist_ok=True)

            for split_name, split_clusters in (("train", train_c), ("val", val_c), ("test", test_c)):
                for grp in split_clusters:
                    for row in grp:
                        src_img, src_lbl = assets_by_id[row["image_id"]]
                        dest_img = out_root / "images" / split_name / f"{row['image_id']}{src_img.suffix.lower()}"
                        dest_lbl = out_root / "labels" / split_name / f"{row['image_id']}.txt"
                        shutil.copy2(src_img, dest_img)
                        shutil.copy2(src_lbl, dest_lbl)
                        row["split"] = split_name
                        defect_summary[split_name] += 1

    # Persist updated split assignments back to master manifest, emit deterministic per-split
    # manifests (train/val/test), and refresh dataset_version.json.
    write_manifest(rows, manifest_path=manifest_path)

    split_manifest_paths: dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        split_rows = sorted(
            [row for row in rows if row.get("split", "").strip().lower() == split_name],
            key=lambda item: item.get("image_id", ""),
        )
        split_manifest = resolved_manifest_dir / f"{split_name}_manifest.csv"
        write_csv(split_manifest, split_rows, MASTER_FIELDS)
        split_manifest_paths[split_name] = str(split_manifest)

    version_path = resolved_manifest_dir / "dataset_version.json"
    existing_version: dict[str, Any] = {}
    if version_path.is_file():
        try:
            existing_version = json.loads(version_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_version = {}
    sources_list = sorted(
        {row.get("dataset_name", "").strip() for row in load_source_registry(resolved_manifest_dir) if row.get("dataset_name", "").strip()}
    )
    version_payload = {
        "version": existing_version.get("version", "apple-dataset-v0.1"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split_seed": seed,
        "total_images": len(rows),
        "freshness_images": sum(freshness_summary.values()),
        "segmentation_images": sum(defect_summary.values()),
        "sources": sources_list,
        "notes": "Updated by training/split_dataset.py using leakage-free cluster splitting.",
    }
    write_json(version_path, version_payload)

    return {
        "seed": seed,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "freshness_splits": freshness_summary,
        "freshness_by_class": freshness_by_class,
        "defect_splits": defect_summary,
        "skipped_exact_duplicates": skipped_exact,
        "skipped_real_world_overlap": skipped_rw,
        "skipped_unreviewed_or_invalid": skipped_invalid,
        "split_manifests": split_manifest_paths,
        "version_path": str(version_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split validated, deduplicated Apple manifest records into leakage-free train/val/test folders."
    )
    parser.add_argument("--task", default="all", choices=["all", "freshness", "defects"])
    parser.add_argument("--train-ratio", type=float, default=DEFAULT_TRAIN_RATIO)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--defect-labels-dir",
        type=Path,
        default=None,
        help="Optional directory containing YOLO .txt segmentation labels matched by image_id or original stem.",
    )
    parser.add_argument(
        "--group-by-source",
        action="store_true",
        help="Keep all images from the same source_dataset within a single split (requires >=3 sources per class).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = split_staged_datasets(
        task=args.task,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        defect_labels_dir=args.defect_labels_dir,
        group_by_source=args.group_by_source,
        data_dir=DATA_DIR,
        manifest_dir=MANIFEST_DIR,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
