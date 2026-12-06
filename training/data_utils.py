from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator
import csv
import hashlib
import json
import math
import uuid

import numpy as np
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MANIFEST_DIR = DATA_DIR / "manifests"
ARTIFACTS_DIR = ROOT / "artifacts"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
IGNORED_NON_IMAGE_EXTENSIONS = {
    ".csv",
    ".json",
    ".txt",
    ".md",
    ".yaml",
    ".yml",
    ".xml",
    ".py",
    ".gitkeep",
    ".gitignore",
    ".log",
    ".ds_store",
}
FRESHNESS_CLASSES = ["fresh", "ripe", "overripe", "decayed"]
DEFECT_CLASSES = [
    "apple",
    "rot",
    "mold",
    "bruise",
    "dark_spot",
    "cut",
    "crack",
    "discoloration",
    "pest_damage",
]

MASTER_MANIFEST = MANIFEST_DIR / "apple_dataset_manifest.csv"
MASTER_FIELDS = [
    "image_id",
    "original_filename",
    "current_path",
    "task",
    "source_dataset",
    "source_url",
    "license",
    "apple_variety",
    "freshness_label",
    "defect_labels",
    "annotation_status",
    "width",
    "height",
    "file_size",
    "sha256",
    "perceptual_hash",
    "split",
    "is_augmented",
    "parent_image_id",
    "rejection_reason",
    "notes",
]

ANNOTATION_TYPES = (
    "classification_only",
    "bbox_only",
    "polygon_segmentation",
    "unlabeled_raw",
)

SOURCE_FIELDS = [
    "dataset_name",
    "task",
    "source_url",
    "license",
    "license_url",
    "download_date",
    "original_image_count",
    "usable_image_count",
    "classes_available",
    "annotation_type",
    "notes",
]


def _build_dct_matrix(n: int = 32) -> np.ndarray:
    """Build an orthonormal Type-II DCT basis matrix (mathematically equivalent to cv2.dct)."""
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    basis = np.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    basis[0, :] *= math.sqrt(1.0 / n)
    basis[1:, :] *= math.sqrt(2.0 / n)
    return basis


_DCT32 = _build_dct_matrix(32)


def ensure_dirs(
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> None:
    resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
    for path in [
        data_dir / "raw" / "freshness",
        data_dir / "raw" / "defects",
        data_dir / "staging",
        data_dir / "processed",
        data_dir / "real_world_test",
        data_dir / "rejected",
        resolved_manifest_dir,
        artifacts_dir,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def iter_images(root: Path) -> Iterator[Path]:
    """Yield files matching supported image extensions under root."""
    if not root.exists():
        return
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path


def iter_candidate_files(root: Path) -> Iterator[Path]:
    """Yield image candidates including unsupported image formats (excluding metadata/dotfiles)."""
    if not root.exists():
        return
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.name.startswith("."):
            continue
        if path.suffix.lower() in IGNORED_NON_IMAGE_EXTENSIONS:
            continue
        yield path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def phash_file(path: Path) -> str:
    """64-bit DCT perceptual hash computed with pure NumPy (no OpenCV/imagehash dependency)."""
    with Image.open(path) as image:
        gray = np.asarray(
            image.convert("L").resize((32, 32), resample=Image.Resampling.BILINEAR),
            dtype=np.float64,
        )
    dct = _DCT32 @ gray @ _DCT32.T
    block = dct[:8, :8]
    values = block.flatten()
    median = float(np.median(values[1:]))
    bits = values > median
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return f"{value:016x}"


def hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


@dataclass
class ImageValidation:
    valid: bool
    reason: str = ""
    width: int = 0
    height: int = 0
    file_size: int = 0


def validate_image(path: Path, minimum_size: int = 128) -> ImageValidation:
    if not path.exists():
        return ImageValidation(False, "missing_file")
    size = path.stat().st_size
    if size <= 0:
        return ImageValidation(False, "empty_file")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return ImageValidation(False, "invalid_format", 0, 0, size)
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            width, height = rgb.size
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        return ImageValidation(False, "decode_error", 0, 0, size)
    if width < minimum_size or height < minimum_size:
        return ImageValidation(False, "too_small", width, height, size)
    return ImageValidation(True, "", width, height, size)


def stable_image_id(source_dataset: str, sha256: str) -> str:
    namespace = uuid.UUID("f69c8c8c-65b4-48c2-b6c6-b5e4b57dc971")
    return str(uuid.uuid5(namespace, f"{source_dataset}:{sha256}"))


def safe_relative_path(path: Path, base: Path = ROOT) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except ValueError:
        return str(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(manifest_path: Path = MASTER_MANIFEST) -> list[dict[str, str]]:
    return read_csv(manifest_path)


def write_manifest(rows: list[dict[str, str]], manifest_path: Path = MASTER_MANIFEST) -> None:
    write_csv(manifest_path, rows, MASTER_FIELDS)


def append_manifest(rows: list[dict[str, str]], manifest_path: Path = MASTER_MANIFEST) -> None:
    existing = read_manifest(manifest_path)
    by_id = {row.get("image_id", ""): row for row in existing if row.get("image_id")}
    for row in rows:
        normalized = {field: str(row.get(field, "")) for field in MASTER_FIELDS}
        by_id[normalized["image_id"]] = normalized
    write_manifest(list(by_id.values()), manifest_path)


def load_source_registry(manifest_dir: Path = MANIFEST_DIR) -> list[dict[str, str]]:
    return read_csv(manifest_dir / "dataset_sources.csv")


def upsert_source_registry(entry: dict[str, str], manifest_dir: Path = MANIFEST_DIR) -> None:
    registry = load_source_registry(manifest_dir)
    dataset_name = entry.get("dataset_name", "").strip()
    registry = [row for row in registry if row.get("dataset_name", "").strip() != dataset_name]
    registry.append({field: str(entry.get(field, "")) for field in SOURCE_FIELDS})
    write_csv(manifest_dir / "dataset_sources.csv", registry, SOURCE_FIELDS)


def source_is_documented(dataset_name: str, manifest_dir: Path = MANIFEST_DIR) -> bool:
    for row in load_source_registry(manifest_dir):
        if row.get("dataset_name", "").strip() == dataset_name:
            return bool(row.get("license", "").strip()) and bool(row.get("source_url", "").strip())
    return False


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
