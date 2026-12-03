from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ml_backend import analyzer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT / "runs" / "real_world_validation_report.json"


def _parse_defect_set(raw: str) -> set[str]:
    if not raw or not raw.strip():
        return set()
    return {
        item.strip().lower().replace(" ", "_").replace("-", "_")
        for item in raw.split(";")
        if item.strip()
    }


def run_real_world_validation(
    ground_truth_csv: Path,
    report_path: Path = DEFAULT_REPORT,
) -> Dict[str, Any]:
    """Run unseen apple images through the real loaded ML models and compare to manual labels.

    Expected CSV columns:
      image_path, expected_freshness, expected_defects, expected_grade, lighting, background, angle, notes
    where expected_defects is a semicolon-separated list (e.g. 'bruise;dark_spot' or empty for healthy).
    """
    if not ground_truth_csv.is_file():
        raise FileNotFoundError(f"Ground-truth validation CSV not found: {ground_truth_csv}")

    status = analyzer.model_status()
    if not status["ready"]:
        raise RuntimeError(
            "Cannot run real-world ML validation because trained model checkpoints are not loaded. "
            f"Missing files: {status['missing_files']}; missing deps: {status['missing_dependencies']}."
        )

    results: List[Dict[str, Any]] = []
    freshness_matches = 0
    grade_matches = 0
    false_positives = 0
    false_negatives = 0
    true_positives = 0
    failures = 0

    with ground_truth_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_path = (row.get("image_path") or "").strip()
            if not raw_path:
                continue
            img_path = Path(raw_path)
            if not img_path.is_absolute():
                img_path = (ground_truth_csv.parent / img_path).resolve()
            if not img_path.is_file():
                failures += 1
                results.append({"image_path": str(img_path), "error": "Image file not found"})
                continue

            expected_freshness = (row.get("expected_freshness") or "").strip().lower()
            expected_defects = _parse_defect_set(row.get("expected_defects") or "")
            expected_grade = (row.get("expected_grade") or "").strip()

            try:
                prediction = analyzer.analyze_image(img_path.read_bytes(), "apple")
            except Exception as exc:
                failures += 1
                results.append({"image_path": str(img_path), "error": f"{type(exc).__name__}: {exc}"})
                continue

            if not prediction.get("success"):
                failures += 1
                results.append({"image_path": str(img_path), "error": prediction.get("message")})
                continue

            pred_freshness = str(prediction["ripeness"]["stage"]).strip().lower()
            pred_defects = {
                str(d["type"]).strip().lower().replace(" ", "_").replace("-", "_")
                for d in prediction.get("defects", [])
            }
            pred_grade = str(prediction["grade"]).strip()

            freshness_ok = bool(expected_freshness) and pred_freshness == expected_freshness
            grade_ok = bool(expected_grade) and pred_grade == expected_grade
            if freshness_ok:
                freshness_matches += 1
            if grade_ok:
                grade_matches += 1

            fp_set = sorted(pred_defects - expected_defects)
            fn_set = sorted(expected_defects - pred_defects)
            tp_set = sorted(pred_defects & expected_defects)
            false_positives += len(fp_set)
            false_negatives += len(fn_set)
            true_positives += len(tp_set)

            results.append(
                {
                    "image_path": str(img_path),
                    "conditions": {
                        "lighting": (row.get("lighting") or "").strip(),
                        "background": (row.get("background") or "").strip(),
                        "angle": (row.get("angle") or "").strip(),
                    },
                    "expected": {
                        "freshness": expected_freshness,
                        "defects": sorted(expected_defects),
                        "grade": expected_grade,
                    },
                    "predicted": {
                        "freshness": pred_freshness,
                        "freshness_confidence": prediction["ripeness"]["confidence"],
                        "defects": sorted(pred_defects),
                        "total_defect_area_percent": prediction["total_defect_area_percent"],
                        "quality_score": prediction["quality_score"],
                        "grade": pred_grade,
                    },
                    "checks": {
                        "freshness_match": freshness_ok,
                        "grade_match": grade_ok,
                        "false_positive_defects": fp_set,
                        "false_negative_defects": fn_set,
                    },
                    "notes": (row.get("notes") or "").strip(),
                }
            )

    evaluated = len(results) - failures
    summary = {
        "ground_truth_csv": str(ground_truth_csv),
        "total_rows": len(results),
        "evaluated": evaluated,
        "inference_failures": failures,
        "freshness_exact_match_rate": round(freshness_matches / evaluated, 4) if evaluated > 0 else None,
        "grade_exact_match_rate": round(grade_matches / evaluated, 4) if evaluated > 0 else None,
        "defect_label_counts": {
            "true_positives": true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
        },
        "cases": results,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate trained Apple ML models against manually labelled unseen real-world images."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="Path to ground-truth CSV (image_path,expected_freshness,expected_defects,expected_grade,lighting,background,angle,notes).",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    summary = run_real_world_validation(args.csv, args.output)
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))
    print(f"Saved detailed real-world validation report to: {args.output}")


if __name__ == "__main__":
    main()
