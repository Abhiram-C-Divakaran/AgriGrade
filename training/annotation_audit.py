from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from training.data_utils import MANIFEST_DIR, read_csv, write_csv

AUDIT_TRAIL_FIELDS = [
    "timestamp",
    "image_id",
    "source_dataset",
    "status",
    "reason",
    "artifact_path",
    "reviewer",
]

VALID_AUDIT_STATUSES = {
    "accepted",
    "rejected",
    "quarantined",
    "corrected",
    "ambiguous_review",
    "qa_approved",
}


def append_annotation_audit_events(
    events: Iterable[dict[str, str]],
    manifest_dir: Path = MANIFEST_DIR,
) -> Path:
    """Append lifecycle events for accepted, rejected, quarantined, corrected, and QA-approved annotations."""
    audit_path = manifest_dir / "annotation_audit_trail.csv"
    existing = read_csv(audit_path)
    now_iso = datetime.now(timezone.utc).isoformat()

    for event in events:
        status = str(event.get("status", "")).strip().lower()
        if status not in VALID_AUDIT_STATUSES:
            raise ValueError(f"Unsupported annotation audit status '{status}'. Expected one of {sorted(VALID_AUDIT_STATUSES)}.")
        existing.append(
            {
                "timestamp": str(event.get("timestamp") or now_iso),
                "image_id": str(event.get("image_id", "")),
                "source_dataset": str(event.get("source_dataset", "")),
                "status": status,
                "reason": str(event.get("reason", "")),
                "artifact_path": str(event.get("artifact_path", "")),
                "reviewer": str(event.get("reviewer", "automated_pipeline")),
            }
        )

    write_csv(audit_path, existing, AUDIT_TRAIL_FIELDS)
    return audit_path


def summarize_annotation_audit_trail(manifest_dir: Path = MANIFEST_DIR) -> dict[str, int]:
    """Return event counts grouped by lifecycle status from annotation_audit_trail.csv."""
    audit_path = manifest_dir / "annotation_audit_trail.csv"
    counts = {status: 0 for status in sorted(VALID_AUDIT_STATUSES)}
    for row in read_csv(audit_path):
        status = row.get("status", "").strip().lower()
        if status in counts:
            counts[status] += 1
    counts["total_events"] = sum(counts.values())
    return counts
