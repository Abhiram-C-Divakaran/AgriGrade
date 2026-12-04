from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
from pathlib import Path
from typing import Any, Dict

from PIL import Image

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
MIN_SAMPLES_PER_CLASS = 3
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
CLASSES = ["fresh", "ripe", "overripe", "decayed"]

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "apple_freshness"
OUTPUT = ROOT / "data" / "processed" / "apple_freshness"
MANIFEST = ROOT / "data" / "processed" / "apple_freshness_manifest.csv"
PROVENANCE = ROOT / "data" / "processed" / "apple_freshness_provenance.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def perceptual_hash(path: Path) -> str:
    # Lightweight average-hash used to remove visually identical copies.
    # Split originals before any augmentation; training augmentation happens later in-memory.
    with Image.open(path) as image:
        gray = image.convert("L").resize((16, 16))
        pixels = list(gray.tobytes())
    mean = sum(pixels) / len(pixels)
    bits = "".join("1" if pixel >= mean else "0" for pixel in pixels)
    return f"{int(bits, 2):064x}"


def split_items(items: list[Path], seed: int = SEED) -> tuple[list[Path], list[Path], list[Path]]:
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    count = len(shuffled)
    if count == 0:
        return [], [], []
    if count < 3:
        return shuffled, [], []

    val_count = max(1, int(count * VAL_RATIO))
    test_count = max(1, int(count * (1.0 - TRAIN_RATIO - VAL_RATIO)))
    train_count = count - val_count - test_count
    if train_count < 1:
        train_count = 1
        remaining = count - train_count
        val_count = max(1, remaining // 2)
        test_count = remaining - val_count

    train = shuffled[:train_count]
    val = shuffled[train_count : train_count + val_count]
    test = shuffled[train_count + val_count :]
    return train, val, test


def validate_source_classes(source_dir: Path = SOURCE) -> None:
    if not source_dir.exists():
        raise FileNotFoundError(
            f"Raw freshness dataset folder not found: {source_dir}. "
            f"Create subfolders {CLASSES} with original apple images first."
        )

    missing_classes = [name for name in CLASSES if not (source_dir / name).is_dir()]
    if missing_classes:
        raise FileNotFoundError(
            f"Missing required freshness class folder(s) under {source_dir}: "
            + ", ".join(missing_classes)
        )


def load_source_registry(source_dir: Path = SOURCE) -> Dict[str, Dict[str, Any]]:
    sources_file = source_dir / "sources.json"
    if not sources_file.is_file():
        return {}
    try:
        data = json.loads(sources_file.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("sources"), dict):
            return data["sources"]
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def load_group_splits(source_dir: Path = SOURCE) -> Dict[str, Dict[str, str]]:
    """Optional per-file session-group split overrides (prevents multi-crop/session leakage)."""
    splits_file = source_dir / "group_splits.json"
    if not splits_file.is_file():
        return {}
    try:
        data = json.loads(splits_file.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): v for k, v in data.items() if isinstance(v, dict)}
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def resolve_source_metadata(
    source_path: Path,
    registry: Dict[str, Dict[str, Any]],
) -> tuple[str, str]:
    stem = source_path.stem.lower()
    for slug, meta in registry.items():
        if stem.startswith(f"{slug.lower()}_"):
            return str(meta.get("name", slug)), str(meta.get("license", "unspecified"))
    if len(registry) == 1:
        only_slug, meta = next(iter(registry.items()))
        return str(meta.get("name", only_slug)), str(meta.get("license", "unspecified"))
    return "local_raw_folder", "unspecified"


def main() -> None:
    validate_source_classes(SOURCE)
    source_registry = load_source_registry(SOURCE)
    group_splits = load_group_splits(SOURCE)

    seen_sha: set[str] = set()
    seen_phash: set[str] = set()
    per_class_items: dict[str, tuple[list[tuple[Path, str]], int]] = {}

    for class_name in CLASSES:
        class_dir = SOURCE / class_name
        unique: list[tuple[Path, str]] = []
        skipped = 0

        for path in sorted(class_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue

            try:
                exact = sha256(path)
                visual = perceptual_hash(path)
            except Exception as exc:
                print(f"Skipping unreadable image {path}: {exc}")
                continue

            if exact in seen_sha or visual in seen_phash:
                skipped += 1
                continue

            seen_sha.add(exact)
            seen_phash.add(visual)
            unique.append((path, exact))

        if len(unique) < MIN_SAMPLES_PER_CLASS:
            raise ValueError(
                f"Insufficient unique images for class '{class_name}': found {len(unique)}, "
                f"need at least {MIN_SAMPLES_PER_CLASS} to populate train, val, and test splits."
            )

        per_class_items[class_name] = (unique, skipped)

    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []

    for class_name in CLASSES:
        unique, skipped = per_class_items[class_name]
        sha_by_path = {path: digest for path, digest in unique}
        paths_only = [path for path, _ in unique]

        assigned_train: list[Path] = []
        assigned_val: list[Path] = []
        assigned_test: list[Path] = []
        unassigned: list[Path] = []
        for path in paths_only:
            rel_key = f"{class_name}/{path.name}"
            meta = group_splits.get(rel_key) or group_splits.get(path.name)
            split_override = str(meta.get("split", "")).lower() if isinstance(meta, dict) else ""
            if split_override == "valid":
                split_override = "val"
            if split_override == "train":
                assigned_train.append(path)
            elif split_override == "val":
                assigned_val.append(path)
            elif split_override == "test":
                assigned_test.append(path)
            else:
                unassigned.append(path)

        u_train, u_val, u_test = split_items(unassigned, seed=SEED)
        train = assigned_train + u_train
        val = assigned_val + u_val
        test = assigned_test + u_test

        for split_name, paths in (("train", train), ("val", val), ("test", test)):
            destination_dir = OUTPUT / split_name / class_name
            destination_dir.mkdir(parents=True, exist_ok=True)

            for index, source_path in enumerate(paths):
                filename = f"{class_name}_{index:06d}{source_path.suffix.lower()}"
                destination = destination_dir / filename
                shutil.copy2(source_path, destination)
                dataset_source, dataset_license = resolve_source_metadata(
                    source_path, source_registry
                )
                rows.append(
                    {
                        "image_path": str(destination.relative_to(ROOT)),
                        "class": class_name,
                        "split": split_name,
                        "source_path": str(source_path.relative_to(ROOT)),
                        "dataset_source": dataset_source,
                        "license": dataset_license,
                        "sha256": sha_by_path[source_path],
                    }
                )

        print(
            f"{class_name}: unique={len(unique)} duplicates_skipped={skipped} "
            f"train={len(train)} val={len(val)} test={len(test)}"
        )

    with MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_path",
                "class",
                "split",
                "source_path",
                "dataset_source",
                "license",
                "sha256",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    split_dist: Dict[str, Dict[str, int]] = {
        s: {cls: 0 for cls in CLASSES} for s in ("train", "val", "test")
    }
    for r in rows:
        split_dist[r["split"]][r["class"]] += 1

    provenance_payload = {
        "dataset_name": "AgriGrade Apple Freshness Classification",
        "sources": source_registry,
        "total_images": len(rows),
        "class_distribution": {
            cls: sum(split_dist[s][cls] for s in ("train", "val", "test")) for cls in CLASSES
        },
        "split_distribution": split_dist,
        "manifest_path": str(MANIFEST.relative_to(ROOT)),
        "manifest_sha256": sha256(MANIFEST),
        "annotation_availability": "image-level 4-class freshness labels (fresh, ripe, overripe, decayed)",
        "seed": SEED,
    }
    PROVENANCE.write_text(json.dumps(provenance_payload, indent=2), encoding="utf-8")

    print(f"Wrote manifest: {MANIFEST} ({len(rows)} samples)")
    print(f"Wrote provenance: {PROVENANCE}")


if __name__ == "__main__":
    main()
