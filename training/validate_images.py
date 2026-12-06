from __future__ import annotations

import argparse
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
    iter_candidate_files,
    validate_image,
    write_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Apple dataset images before training.")
    parser.add_argument("--source", type=Path, default=DATA_DIR / "staging")
    parser.add_argument("--minimum-size", type=int, default=128)
    parser.add_argument("--move-rejected", action="store_true")
    return parser.parse_args()


def validate_image_directory(
    source: Path = DATA_DIR / "staging",
    minimum_size: int = 128,
    move_rejected: bool = False,
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
    write_reports: bool = True,
) -> dict[str, Any]:
    resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
    rows: list[dict[str, str]] = []
    rejected_rows: list[dict[str, str]] = []
    valid = 0
    invalid = 0

    for idx, path in enumerate(iter_candidate_files(source), start=1):
        result = validate_image(path, minimum_size)
        entry = {
            "path": str(path),
            "valid": str(result.valid).lower(),
            "reason": result.reason,
            "width": str(result.width),
            "height": str(result.height),
            "file_size": str(result.file_size),
        }
        rows.append(entry)
        if result.valid:
            valid += 1
        else:
            invalid += 1
            rejected_rows.append(entry)
            if move_rejected:
                destination = data_dir / "rejected" / path.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    destination = data_dir / "rejected" / f"{idx:06d}_{path.name}"
                try:
                    shutil.move(str(path), destination)
                except Exception as exc:
                    print(f"WARNING: could not move {path}: {exc}")

    report = resolved_manifest_dir / "image_validation_report.csv"
    rejection_report = resolved_manifest_dir / "image_rejections.csv"
    fieldnames = ["path", "valid", "reason", "width", "height", "file_size"]
    if write_reports:
        write_csv(report, rows, fieldnames)
        write_csv(rejection_report, rejected_rows, fieldnames)

    return {
        "source": str(source),
        "valid": valid,
        "invalid": invalid,
        "rows": rows,
        "rejected_rows": rejected_rows,
        "report": str(report),
        "rejection_report": str(rejection_report),
    }


def validate_image_directories(
    sources: list[Path],
    minimum_size: int = 128,
    move_rejected: bool = False,
    data_dir: Path = DATA_DIR,
    manifest_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate multiple directories and write one combined validation & rejection report."""
    resolved_manifest_dir = manifest_dir or (data_dir / "manifests")
    all_rows: list[dict[str, str]] = []
    all_rejected: list[dict[str, str]] = []
    per_source: dict[str, dict[str, int]] = {}
    total_valid = 0
    total_invalid = 0

    for src in sources:
        res = validate_image_directory(
            source=src,
            minimum_size=minimum_size,
            move_rejected=move_rejected,
            data_dir=data_dir,
            manifest_dir=resolved_manifest_dir,
            write_reports=False,
        )
        per_source[str(src)] = {"valid": res["valid"], "invalid": res["invalid"]}
        total_valid += res["valid"]
        total_invalid += res["invalid"]
        all_rows.extend(res["rows"])
        all_rejected.extend(res["rejected_rows"])

    report = resolved_manifest_dir / "image_validation_report.csv"
    rejection_report = resolved_manifest_dir / "image_rejections.csv"
    fieldnames = ["path", "valid", "reason", "width", "height", "file_size"]
    write_csv(report, all_rows, fieldnames)
    write_csv(rejection_report, all_rejected, fieldnames)

    return {
        "valid": total_valid,
        "invalid": total_invalid,
        "per_source": per_source,
        "report": str(report),
        "rejection_report": str(rejection_report),
    }


def main() -> None:
    args = parse_args()
    summary = validate_image_directory(
        source=args.source,
        minimum_size=args.minimum_size,
        move_rejected=args.move_rejected,
        data_dir=DATA_DIR,
        manifest_dir=MANIFEST_DIR,
    )
    print(f"Valid images: {summary['valid']}")
    print(f"Invalid images: {summary['invalid']}")
    print(f"Report: {summary['report']}")
    if summary["invalid"]:
        print(f"Rejection report: {summary['rejection_report']}")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
