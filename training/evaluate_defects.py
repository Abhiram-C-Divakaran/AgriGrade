from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_YAML = ROOT / "training" / "apple_defects.yaml"
DATA_ROOT = ROOT / "data" / "processed" / "apple_defects"
MANIFEST = ROOT / "data" / "processed" / "apple_defects_manifest.csv"
PROVENANCE = ROOT / "data" / "processed" / "apple_defects_provenance.json"
RUNS_DIR = ROOT / "runs"
GENERATED_YAML = RUNS_DIR / "apple_defects.generated.yaml"
REPORT_OUTPUT = RUNS_DIR / "apple_defects_eval.json"
MODEL_WEIGHTS = ROOT / "models" / "apple_defects_best.pt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

EXPECTED_NAMES: Dict[int, str] = {
    0: "apple",
    1: "rot",
    2: "mold",
    3: "bruise",
    4: "dark_spot",
    5: "cut",
    6: "crack",
    7: "discoloration",
    8: "pest_damage",
}


def load_and_validate_yaml_config(config_path: Path = CONFIG_YAML) -> Dict[int, str]:
    if not config_path.exists():
        raise FileNotFoundError(f"Defect dataset config not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("names"), dict):
        raise ValueError(f"Invalid YOLO dataset YAML at {config_path}: missing 'names' mapping.")

    parsed_names = {int(k): str(v).strip() for k, v in raw["names"].items()}
    if parsed_names != EXPECTED_NAMES:
        raise ValueError(
            f"Class mapping mismatch in {config_path}. "
            f"Expected {EXPECTED_NAMES}, found {parsed_names}."
        )
    return parsed_names


def list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def validate_segmentation_labels(label_dir: Path, valid_class_ids: set[int]) -> int:
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Label directory not found: {label_dir}")

    label_files = sorted(label_dir.glob("*.txt"))
    if not label_files:
        raise ValueError(f"No YOLO segmentation label files found in {label_dir}.")

    for label_file in label_files:
        for line_num, raw_line in enumerate(
            label_file.read_text(encoding="utf-8").splitlines(), start=1
        ):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            try:
                class_id = int(parts[0])
                coords = [float(v) for v in parts[1:]]
            except ValueError as exc:
                raise ValueError(
                    f"Malformed label at {label_file}:{line_num}: expected integer class_id and float polygon coords."
                ) from exc

            if class_id not in valid_class_ids:
                raise ValueError(
                    f"Invalid class_id {class_id} at {label_file}:{line_num}. "
                    f"Valid IDs: {sorted(valid_class_ids)}."
                )
            if len(coords) < 6 or len(coords) % 2 != 0:
                raise ValueError(
                    f"Invalid segmentation polygon at {label_file}:{line_num}: "
                    f"expected >= 6 even coordinate values, got {len(coords)}."
                )
            if any(c < 0.0 or c > 1.0 for c in coords):
                raise ValueError(
                    f"Unnormalized segmentation coordinates at {label_file}:{line_num}: "
                    "expected all polygon coordinates in [0.0, 1.0]."
                )

    return len(label_files)


def validate_split_directory(data_root: Path, split: str, valid_class_ids: set[int]) -> int:
    images_dir = data_root / "images" / split
    labels_dir = data_root / "labels" / split
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(
            f"YOLO segmentation '{split}' split is missing. Expected {images_dir} and {labels_dir}."
        )

    images = list_images(images_dir)
    if not images:
        raise ValueError(f"YOLO segmentation '{split}' image folder is empty: {images_dir}")

    validate_segmentation_labels(labels_dir, valid_class_ids)
    return len(images)


def write_dataset_yaml(data_root: Path = DATA_ROOT, names: Dict[int, str] | None = None) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "path": str(data_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": names or EXPECTED_NAMES,
    }
    GENERATED_YAML.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return GENERATED_YAML


def _safe_metric(obj: Any, attr: str) -> float | None:
    value = getattr(obj, attr, None)
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return round(numeric, 4)


def _extract_per_class_metrics(metric_group: Any, names: Dict[int, str]) -> Dict[str, Dict[str, float | None]]:
    per_class: Dict[str, Dict[str, float | None]] = {}
    class_indices = getattr(metric_group, "ap_class_index", None)
    ap50_values = getattr(metric_group, "ap50", None)
    ap_values = getattr(metric_group, "ap", None)

    if class_indices is None:
        return per_class

    for pos, raw_cls_idx in enumerate(class_indices):
        cls_idx = int(raw_cls_idx)
        cls_name = names.get(cls_idx, str(cls_idx))
        ap50 = round(float(ap50_values[pos]), 4) if ap50_values is not None and pos < len(ap50_values) else None
        ap50_95 = round(float(ap_values[pos]), 4) if ap_values is not None and pos < len(ap_values) else None
        per_class[cls_name] = {
            "mAP50": ap50,
            "mAP50-95": ap50_95,
        }
    return per_class


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_dataset_version() -> Dict[str, Any]:
    version_file = ROOT / "data" / "VERSION"
    version_json = ROOT / "data" / "manifests" / "dataset_version.json"
    version_tag = version_file.read_text(encoding="utf-8").strip() if version_file.is_file() else None
    meta: Dict[str, Any] = {}
    if version_json.is_file():
        try:
            loaded = json.loads(version_json.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except (OSError, json.JSONDecodeError):
            meta = {}
    return {
        "version_tag": version_tag or meta.get("version"),
        "dataset_version_json": meta,
    }


def _collect_visualization_artifacts(save_dir: Path) -> list[str]:
    if not save_dir.is_dir():
        return []
    artifacts = sorted(
        str(p)
        for p in save_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    return artifacts


def _count_split_ground_truth_instances(data_root: Path, split: str, names: Dict[int, str]) -> Dict[str, int]:
    counts: Dict[str, int] = {name: 0 for name in names.values()}
    labels_dir = data_root / "labels" / split
    if not labels_dir.is_dir():
        return counts
    for label_file in sorted(labels_dir.glob("*.txt")):
        for raw_line in label_file.read_text(encoding="utf-8").splitlines():
            parts = raw_line.strip().split()
            if not parts:
                continue
            try:
                cls_id = int(parts[0])
            except ValueError:
                continue
            if cls_id in names:
                counts[names[cls_id]] += 1
    return counts


def summarize_confusion_matrix_fp_fn(
    cm_matrix: list[list[float]] | None,
    names: Dict[int, str],
) -> Dict[str, Dict[str, int | float | None]]:
    """Derive per-class TP, FP, FN, precision, and recall from an Ultralytics (N+1)x(N+1) confusion matrix."""
    if not cm_matrix:
        return {}
    num_classes = len(names)
    summary: Dict[str, Dict[str, int | float | None]] = {}
    for cls_id in range(num_classes):
        if cls_id >= len(cm_matrix) or cls_id >= len(cm_matrix[cls_id]):
            continue
        tp = int(round(float(cm_matrix[cls_id][cls_id])))
        row_total = int(round(sum(float(v) for v in cm_matrix[cls_id])))
        col_total = int(round(sum(float(row[cls_id]) for row in cm_matrix if cls_id < len(row))))
        fp = max(0, row_total - tp)
        fn = max(0, col_total - tp)
        precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
        recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
        summary[names[cls_id]] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
        }
    return summary


def _load_provenance(data_root: Path) -> Dict[str, Any]:
    if PROVENANCE.is_file():
        try:
            return json.loads(PROVENANCE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "data_root": str(data_root),
        "manifest_present": MANIFEST.is_file(),
        "manifest_path": str(MANIFEST) if MANIFEST.is_file() else None,
        "manifest_sha256": _file_sha256(MANIFEST) if MANIFEST.is_file() else None,
    }


def evaluate_model(
    weights_path: Path = MODEL_WEIGHTS,
    data_root: Path = DATA_ROOT,
    split: str = "test",
) -> Dict[str, Any]:
    names = load_and_validate_yaml_config()
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Defect segmentation weights not found at {weights_path}. Run training/train_defects.py first."
        )

    image_count = validate_split_directory(data_root, split, set(names.keys()))
    data_yaml = write_dataset_yaml(data_root=data_root, names=names)

    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    model_names = {int(k): str(v).strip() for k, v in model.names.items()}
    if model_names != names:
        raise RuntimeError(
            f"Model class mapping mismatch. Checkpoint={model_names}, config={names}"
        )

    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=640,
        project=str(RUNS_DIR),
        name="apple_defects_eval",
        plots=True,
    )

    box_group = getattr(metrics, "box", None)
    seg_group = getattr(metrics, "seg", None)
    cm_obj = getattr(metrics, "confusion_matrix", None)
    cm_matrix = getattr(cm_obj, "matrix", None)
    confusion_matrix_list = cm_matrix.tolist() if cm_matrix is not None and hasattr(cm_matrix, "tolist") else None

    split_image_counts = {
        "train": len(list_images(data_root / "images" / "train")),
        "val": len(list_images(data_root / "images" / "val")),
        "test": len(list_images(data_root / "images" / "test")),
    }

    save_dir = Path(getattr(metrics, "save_dir", RUNS_DIR / "apple_defects_eval"))
    save_dir.mkdir(parents=True, exist_ok=True)
    visualization_artifacts = _collect_visualization_artifacts(save_dir)
    test_instance_counts = _count_split_ground_truth_instances(data_root, split, names)
    fp_fn_by_class = summarize_confusion_matrix_fp_fn(confusion_matrix_list, names)

    non_zero_counts = [cnt for cnt in test_instance_counts.values() if cnt > 0]
    class_imbalance_ratio = (
        round(max(non_zero_counts) / min(non_zero_counts), 2)
        if len(non_zero_counts) >= 2 and min(non_zero_counts) > 0
        else None
    )
    insufficient_test_classes = [
        cls_name for cls_name, cnt in test_instance_counts.items() if cnt < 20
    ]

    limitations = [
        "Evaluates held-out apple defect segmentation split only; validate separately on unseen phone photos.",
        "Defect area accuracy depends on foreground 'apple' polygon recall under varied lighting and occlusion.",
    ]
    if insufficient_test_classes:
        limitations.append(
            "Class(es) with fewer than 20 held-out test instances (metrics have high variance): "
            + ", ".join(f"{c} ({test_instance_counts[c]})" for c in insufficient_test_classes)
        )
    if class_imbalance_ratio is not None and class_imbalance_ratio > 5.0:
        limitations.append(
            f"Test split class imbalance ratio is {class_imbalance_ratio}x; inspect per-class metrics carefully."
        )

    summary: Dict[str, Any] = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model": {
            "weights_path": str(weights_path),
            "weights_sha256": _file_sha256(weights_path),
            "weights_size_bytes": weights_path.stat().st_size,
            "architecture": "yolo11-seg",
            "classes": names,
        },
        "dataset_version": _load_dataset_version(),
        "dataset_provenance": _load_provenance(data_root),
        "evaluation_configuration": {
            "split": split,
            "imgsz": 640,
            "config_yaml": str(CONFIG_YAML),
        },
        "images_evaluated": image_count,
        "split_image_counts": split_image_counts,
        "test_instance_counts": test_instance_counts,
        "class_imbalance_ratio": class_imbalance_ratio,
        "insufficient_test_classes": insufficient_test_classes,
        "box": {
            "precision": _safe_metric(box_group, "mp"),
            "recall": _safe_metric(box_group, "mr"),
            "mAP50": _safe_metric(box_group, "map50"),
            "mAP50-95": _safe_metric(box_group, "map"),
            "per_class": _extract_per_class_metrics(box_group, names),
        },
        "segmentation": {
            "precision": _safe_metric(seg_group, "mp"),
            "recall": _safe_metric(seg_group, "mr"),
            "mAP50": _safe_metric(seg_group, "map50"),
            "mAP50-95": _safe_metric(seg_group, "map"),
            "per_class": _extract_per_class_metrics(seg_group, names),
        },
        "confusion_matrix": confusion_matrix_list,
        "false_positives_and_negatives": fp_fn_by_class,
        "visualization_artifacts": visualization_artifacts,
        "known_limitations": limitations,
    }

    print(f"\n--- Apple Defect Segmentation Evaluation ({split} split, {image_count} images) ---")
    print("Dataset split image counts:", split_image_counts)
    print("Box metrics:", {k: v for k, v in summary["box"].items() if k != "per_class"})
    print(
        "Segmentation metrics:",
        {k: v for k, v in summary["segmentation"].items() if k != "per_class"},
    )
    if summary["segmentation"]["per_class"]:
        print("\nPer-class segmentation performance:")
        for cls_name, vals in summary["segmentation"]["per_class"].items():
            print(f"  {cls_name:<15} mAP50={vals['mAP50']}  mAP50-95={vals['mAP50-95']}")
    if confusion_matrix_list is not None:
        print(f"\nConfusion matrix captured ({len(confusion_matrix_list)}x{len(confusion_matrix_list[0])}; see {REPORT_OUTPUT}).")

    serialized = json.dumps(summary, indent=2)
    REPORT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUTPUT.write_text(serialized, encoding="utf-8")

    (save_dir / "metrics.json").write_text(serialized, encoding="utf-8")
    print(f"Saved evaluation report to: {REPORT_OUTPUT}")
    return summary


def main() -> None:
    evaluate_model()


if __name__ == "__main__":
    main()
