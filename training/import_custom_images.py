from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import shutil
import sys
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.data_utils import (
    DATA_DIR,
    MANIFEST_DIR,
    append_manifest,
    ensure_dirs,
    iter_candidate_files,
    phash_file,
    safe_relative_path,
    sha256_file,
    stable_image_id,
    upsert_source_registry,
    validate_image,
    write_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import custom Apple phone photos without auto-labeling them.")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--task", required=True, choices=["freshness", "defects", "real_world_test"])
    parser.add_argument("--variety", default="", help="Optional apple variety metadata.")
    parser.add_argument("--notes", default="", help="Optional capture notes.")
    parser.add_argument("--minimum-size", type=int, default=128)
    return parser.parse_args()


def import_custom_photos(
    source: Path,
    task: str,
    variety: str = "",
    notes: str = "",
    minimum_size: int = 128,
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
) -> dict[str, Any]:
    resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
    ensure_dirs(data_dir=data_dir, manifest_dir=resolved_manifest_dir)

    if not source.exists():
        raise FileNotFoundError(source)

    if task == "real_world_test":
        destination_root = data_dir / "real_world_test" / "custom"
    else:
        destination_root = data_dir / "staging" / task / "custom"
    destination_root.mkdir(parents=True, exist_ok=True)

    rejected_root = data_dir / "rejected" / "custom"
    rejected_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    rejection_rows: list[dict[str, str]] = []
    discovered = 0

    for path in iter_candidate_files(source):
        discovered += 1
        validation = validate_image(path, minimum_size=minimum_size)
        if not validation.valid:
            rejection_rows.append(
                {
                    "path": str(path),
                    "reason": validation.reason,
                    "source_dataset": "custom",
                }
            )
            try:
                target_rej = rejected_root / path.name
                if target_rej.exists():
                    target_rej = rejected_root / f"{discovered:06d}_{path.name}"
                shutil.copy2(path, target_rej)
            except Exception:
                pass
            print(f"SKIP {path}: {validation.reason}")
            continue

        exact = sha256_file(path)
        image_id = stable_image_id("custom", exact)
        destination = destination_root / f"{image_id}{path.suffix.lower()}"
        if not destination.exists():
            shutil.copy2(path, destination)

        rows.append(
            {
                "image_id": image_id,
                "original_filename": path.name,
                "current_path": safe_relative_path(destination, data_dir.parent),
                "task": task,
                "source_dataset": "custom",
                "source_url": "local_capture",
                "license": "user-owned",
                "apple_variety": variety.strip(),
                "freshness_label": "",
                "defect_labels": "",
                "annotation_status": "unlabeled",
                "width": str(validation.width),
                "height": str(validation.height),
                "file_size": str(validation.file_size),
                "sha256": exact,
                "perceptual_hash": phash_file(path),
                "split": "real_world_test" if task == "real_world_test" else "",
                "is_augmented": "false",
                "parent_image_id": "",
                "rejection_reason": "",
                "notes": notes.strip() or "Custom phone photo; label manually before training.",
            }
        )

    manifest_path = resolved_manifest_dir / "apple_dataset_manifest.csv"
    append_manifest(rows, manifest_path=manifest_path)

    rejections_report = resolved_manifest_dir / "rejections_custom.csv"
    write_csv(rejections_report, rejection_rows, ["path", "reason", "source_dataset"])

    upsert_source_registry(
        {
            "dataset_name": "custom",
            "task": task,
            "source_url": "local_capture",
            "license": "user-owned",
            "license_url": "local_capture",
            "download_date": date.today().isoformat(),
            "original_image_count": str(discovered),
            "usable_image_count": str(len(rows)),
            "classes_available": "manual_labeling_required",
            "notes": notes.strip() or "Custom smartphone Apple photographs captured locally.",
        },
        manifest_dir=resolved_manifest_dir,
    )

    return {
        "task": task,
        "discovered": discovered,
        "imported": len(rows),
        "rejected": len(rejection_rows),
        "destination": str(destination_root),
        "rejections_report": str(rejections_report),
    }


def main() -> None:
    args = parse_args()
    summary = import_custom_photos(
        source=args.source,
        task=args.task,
        variety=args.variety,
        notes=args.notes,
        minimum_size=args.minimum_size,
        data_dir=DATA_DIR,
        manifest_dir=MANIFEST_DIR,
    )
    print(f"Imported {summary['imported']} custom images to {summary['destination']}")
    print(f"Rejected custom images: {summary['rejected']}")
    print("No labels were assigned automatically.")


if __name__ == "__main__":
    main()
