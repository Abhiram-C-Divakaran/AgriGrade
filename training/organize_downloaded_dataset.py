from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, UnidentifiedImageError

VALID_CLASSES = ("fresh", "ripe", "overripe", "decayed")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_ROOT = ROOT / "data" / "raw" / "apple_freshness"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            w, h = img.convert("RGB").size
            return w > 0 and h > 0
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        return False


def parse_class_mappings(mappings: List[str]) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    for entry in mappings:
        if ":" not in entry:
            raise ValueError(
                f"Invalid mapping '{entry}'. Expected format '<source_folder>:<target_class>'."
            )
        src, dst = entry.split(":", 1)
        src_clean = src.strip()
        dst_clean = dst.strip().lower()
        if not src_clean:
            raise ValueError(f"Empty source folder name in mapping '{entry}'.")
        if dst_clean not in VALID_CLASSES:
            raise ValueError(
                f"Invalid target class '{dst_clean}' in mapping '{entry}'. "
                f"Must be one of: {', '.join(VALID_CLASSES)}."
            )
        parsed[src_clean] = dst_clean
    if not parsed:
        raise ValueError("Provide at least one --map <source_folder>:<target_class> mapping.")
    return parsed


def organize_freshness_source(
    source_root: Path,
    class_map: Dict[str, str],
    source_name: str,
    source_license: str,
    source_url: str = "",
    output_root: Path = DEFAULT_RAW_ROOT,
    exclude_substrings: List[str] | None = None,
) -> Dict[str, Any]:
    if not source_root.is_dir():
        raise FileNotFoundError(f"Downloaded dataset directory not found: {source_root}")

    excludes = [s.lower() for s in (exclude_substrings or []) if s.strip()]
    output_root.mkdir(parents=True, exist_ok=True)
    for cls in VALID_CLASSES:
        (output_root / cls).mkdir(parents=True, exist_ok=True)

    # Track hashes already present in output_root to prevent cross-import duplicates.
    existing_hashes: set[str] = set()
    for cls in VALID_CLASSES:
        for existing_path in (output_root / cls).glob("*"):
            if existing_path.is_file() and existing_path.suffix.lower() in IMAGE_EXTENSIONS:
                try:
                    existing_hashes.add(_sha256(existing_path))
                except OSError:
                    continue

    copied_by_class: Dict[str, int] = {cls: 0 for cls in VALID_CLASSES}
    skipped_corrupt = 0
    skipped_duplicate = 0
    skipped_excluded = 0
    slug = "".join(ch if ch.isalnum() else "_" for ch in source_name.lower()).strip("_") or "source"

    for src_folder_name, target_class in class_map.items():
        src_dir = source_root / src_folder_name
        if not src_dir.is_dir():
            raise FileNotFoundError(
                f"Mapped source folder '{src_folder_name}' was not found inside {source_root}."
            )

        target_dir = output_root / target_class
        for img_path in sorted(src_dir.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            lower_rel = str(img_path.relative_to(source_root)).lower()
            if any(token in lower_rel for token in excludes):
                skipped_excluded += 1
                continue

            if not _is_valid_image(img_path):
                skipped_corrupt += 1
                continue

            digest = _sha256(img_path)
            if digest in existing_hashes:
                skipped_duplicate += 1
                continue

            existing_hashes.add(digest)
            dest_name = f"{slug}_{digest[:12]}{img_path.suffix.lower()}"
            shutil.copy2(img_path, target_dir / dest_name)
            copied_by_class[target_class] += 1

    # Record source & license provenance in sources.json alongside raw folders.
    sources_path = output_root / "sources.json"
    registry: Dict[str, Any] = {"sources": {}}
    if sources_path.exists():
        try:
            loaded = json.loads(sources_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("sources"), dict):
                registry = loaded
        except (OSError, json.JSONDecodeError):
            pass

    registry["sources"][slug] = {
        "name": source_name,
        "license": source_license,
        "url": source_url,
        "imported_at": datetime.now(timezone.utc).isoformat(),
        "copied_counts": copied_by_class,
        "class_map": class_map,
    }
    sources_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    return {
        "source_slug": slug,
        "output_root": str(output_root),
        "copied_by_class": copied_by_class,
        "skipped_corrupt": skipped_corrupt,
        "skipped_duplicate": skipped_duplicate,
        "skipped_excluded": skipped_excluded,
        "sources_file": str(sources_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Organize a downloaded Apple freshness dataset into data/raw/apple_freshness/ "
            "while deduplicating, verifying images, and recording source/license metadata."
        )
    )
    parser.add_argument("--source-dir", type=Path, required=True, help="Extracted dataset folder.")
    parser.add_argument(
        "--map",
        dest="mappings",
        action="append",
        required=True,
        help="Folder mapping '<source_subfolder>:<fresh|ripe|overripe|decayed>'. Repeat for multiple folders.",
    )
    parser.add_argument("--source-name", required=True, help="Dataset name (e.g. 'FruitVision').")
    parser.add_argument("--license", dest="source_license", required=True, help="Dataset license (e.g. 'CC BY 4.0').")
    parser.add_argument("--url", default="", help="Source URL or DOI (e.g. 'https://doi.org/10.17632/xkbjx8959c.2').")
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Optional case-insensitive path substring to skip (e.g. --exclude aug to skip pre-augmented images).",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RAW_ROOT)
    args = parser.parse_args()

    class_map = parse_class_mappings(args.mappings)
    summary = organize_freshness_source(
        source_root=args.source_dir,
        class_map=class_map,
        source_name=args.source_name,
        source_license=args.source_license,
        source_url=args.url,
        output_root=args.output_dir,
        exclude_substrings=args.exclude,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
