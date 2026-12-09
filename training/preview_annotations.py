from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
from typing import Any

from PIL import Image, ImageDraw

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.data_utils import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DEFECT_CLASSES,
    SUPPORTED_EXTENSIONS,
    read_csv,
    write_csv,
)

PREVIEW_QA_FIELDS = [
    "preview_file",
    "split",
    "image_stem",
    "classes_present",
    "polygon_count",
    "qa_status",
    "reviewer",
    "notes",
]

CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    0: (34, 197, 94),   # apple: emerald green
    1: (239, 68, 68),   # rot: red
    2: (6, 182, 212),   # mold: cyan
    3: (168, 85, 247),  # bruise: purple
    4: (249, 115, 22),  # dark_spot: orange
    5: (234, 179, 8),   # cut: yellow
    6: (236, 72, 153),  # crack: pink
    7: (245, 158, 11),  # discoloration: amber
    8: (59, 130, 246),  # pest_damage: blue
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render YOLO segmentation annotations for manual QA.")
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "processed" / "apple_defects")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def generate_annotation_previews(
    dataset_root: Path = DATA_DIR / "processed" / "apple_defects",
    count: int = 50,
    seed: int = 42,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    candidates: list[tuple[str, Path, Path]] = []
    for split in ("train", "val", "test"):
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        if not image_dir.is_dir():
            continue
        for image in sorted(image_dir.iterdir()):
            if image.is_file() and image.suffix.lower() in SUPPORTED_EXTENSIONS:
                label = label_dir / f"{image.stem}.txt"
                if label.is_file():
                    candidates.append((split, image, label))

    random.Random(seed).shuffle(candidates)
    selected = candidates[: max(0, count)]
    output_dir = artifacts_dir / "annotation_previews"
    output_dir.mkdir(parents=True, exist_ok=True)
    qa_csv = output_dir / "preview_qa_checklist.csv"
    existing_qa = {
        row.get("preview_file", ""): row
        for row in read_csv(qa_csv)
        if row.get("preview_file")
    }

    rendered: list[str] = []
    qa_rows: list[dict[str, str]] = []
    for split, image_path, label_path in selected:
        try:
            with Image.open(image_path) as opened:
                overlay = opened.convert("RGB")
        except Exception:
            continue

        width, height = overlay.size
        draw = ImageDraw.Draw(overlay)
        classes_seen: list[str] = []
        poly_count = 0

        for raw in label_path.read_text(encoding="utf-8").splitlines():
            parts = raw.strip().split()
            if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
                continue
            try:
                class_id = int(parts[0])
                coords = [float(v) for v in parts[1:]]
            except ValueError:
                continue

            points = [
                (
                    max(0, min(width - 1, int(round(coords[i] * width)))),
                    max(0, min(height - 1, int(round(coords[i + 1] * height)))),
                )
                for i in range(0, len(coords), 2)
            ]
            if len(points) < 3:
                continue

            color = CLASS_COLORS.get(class_id, (255, 255, 255))
            draw.polygon(points, outline=color)
            # Draw slightly thicker boundary by connecting vertices with width=2
            draw.line(points + [points[0]], fill=color, width=2)

            label = DEFECT_CLASSES[class_id] if 0 <= class_id < len(DEFECT_CLASSES) else str(class_id)
            if label not in classes_seen:
                classes_seen.append(label)
            poly_count += 1
            anchor_x, anchor_y = points[0]
            text_y = max(2, anchor_y - 12)
            draw.rectangle(
                [anchor_x, text_y, min(width - 1, anchor_x + len(label) * 7 + 6), min(height - 1, text_y + 13)],
                fill=(15, 23, 42),
            )
            draw.text((anchor_x + 3, text_y + 1), label, fill=color)

        preview_name = f"{split}_{image_path.stem}.jpg"
        destination = output_dir / preview_name
        overlay.save(destination, format="JPEG", quality=90)
        rendered.append(str(destination))

        prev = existing_qa.get(preview_name)
        qa_rows.append(
            {
                "preview_file": preview_name,
                "split": split,
                "image_stem": image_path.stem,
                "classes_present": ";".join(classes_seen),
                "polygon_count": str(poly_count),
                "qa_status": prev.get("qa_status", "pending") if prev else "pending",
                "reviewer": prev.get("reviewer", "") if prev else "",
                "notes": prev.get("notes", "") if prev else "",
            }
        )

    write_csv(qa_csv, qa_rows, PREVIEW_QA_FIELDS)
    pending_qa = sum(1 for r in qa_rows if r.get("qa_status", "").strip().lower() != "qa_approved")

    return {
        "candidates": len(candidates),
        "generated": len(rendered),
        "output_dir": str(output_dir),
        "qa_checklist_csv": str(qa_csv),
        "pending_human_qa": pending_qa,
        "files": rendered,
    }


def main() -> None:
    args = parse_args()
    summary = generate_annotation_previews(
        dataset_root=args.dataset,
        count=args.count,
        seed=args.seed,
        artifacts_dir=ARTIFACTS_DIR,
    )
    print(f"Generated {summary['generated']} annotation previews in {summary['output_dir']}")


if __name__ == "__main__":
    main()
