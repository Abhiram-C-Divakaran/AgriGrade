from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List

# Explainable per-defect penalty multipliers applied to affected_area_percent * max(confidence, 0.5).
DEFECT_WEIGHTS: Dict[str, float] = {
    "bruise": 0.55,
    "dark_spot": 0.35,
    "cut": 0.70,
    "crack": 0.75,
    "discoloration": 0.40,
    "pest_damage": 0.85,
    "rot": 1.60,
    "mold": 2.00,
}

# Documented grade thresholds (kept consistent with server.ts and Grade.tsx):
#   A      = 90..100 (Premium retail)
#   B      = 75..89  (Normal retail)
#   C      = 55..74  (Processing or quick sale)
#   D      = 30..54  (Poor quality; avoid normal retail)
#   Reject = 0..29   (Reject for normal retail)
GRADE_THRESHOLDS = (
    (90, "A"),
    (75, "B"),
    (55, "C"),
    (30, "D"),
)

RECOMMENDATIONS_BY_GRADE: Dict[str, str] = {
    "A": "Premium retail",
    "B": "Normal retail",
    "C": "Processing or quick sale",
    "D": "Poor quality; avoid normal retail",
    "Reject": "Reject for normal retail",
}


def _safe_float(
    value: Any,
    default: float = 0.0,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(numeric):
        return default
    if min_value is not None:
        numeric = max(min_value, numeric)
    if max_value is not None:
        numeric = min(max_value, numeric)
    return numeric


def severity_from_area(area_percent: float) -> str:
    safe_area = _safe_float(area_percent, default=0.0, min_value=0.0, max_value=100.0)
    if safe_area < 3.0:
        return "low"
    if safe_area < 10.0:
        return "medium"
    return "high"


def grade_from_score(score: int | float) -> str:
    clamped = max(0, min(100, round(_safe_float(score, default=0.0, min_value=0.0, max_value=100.0))))
    for threshold, grade in GRADE_THRESHOLDS:
        if clamped >= threshold:
            return grade
    return "Reject"


def recommendation_from_grade(grade: str) -> str:
    return RECOMMENDATIONS_BY_GRADE.get(
        str(grade).strip(),
        "Manual inspection recommended before sale",
    )


def _normalize_defect_type(raw_type: Any) -> str:
    if not isinstance(raw_type, str):
        return ""
    return (
        raw_type.strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def calculate_quality_score(
    defects: Iterable[Dict[str, Any]] | None,
    freshness_state: str | None = None,
) -> int:
    score = 100.0
    mold_area = 0.0
    rot_area = 0.0
    severe_area = 0.0

    defect_items: List[Dict[str, Any]] = []
    if isinstance(defects, Iterable) and not isinstance(defects, (str, bytes, dict)):
        defect_items = [item for item in defects if isinstance(item, dict)]

    for defect in defect_items:
        defect_type = _normalize_defect_type(defect.get("type"))
        area = _safe_float(
            defect.get("affected_area_percent"),
            default=0.0,
            min_value=0.0,
            max_value=100.0,
        )
        confidence = _safe_float(
            defect.get("confidence"),
            default=0.5,
            min_value=0.0,
            max_value=1.0,
        )
        weight = DEFECT_WEIGHTS.get(defect_type, 0.4)

        score -= area * weight * max(confidence, 0.5)

        if defect_type == "mold":
            mold_area += area
        elif defect_type == "rot":
            rot_area += area

        raw_severity = defect.get("severity")
        severity = (
            raw_severity.strip().lower()
            if isinstance(raw_severity, str) and raw_severity.strip()
            else severity_from_area(area)
        )
        if severity == "high":
            severe_area += area

    # Hard business rules keep severe decay from receiving a retail-grade score.
    if mold_area >= 5.0 or rot_area >= 10.0:
        score = min(score, 54.0)
    if mold_area >= 15.0 or rot_area >= 30.0 or severe_area >= 40.0:
        score = min(score, 29.0)

    normalized_freshness = (
        freshness_state.strip().lower() if isinstance(freshness_state, str) else ""
    )
    if normalized_freshness in {"decayed", "rotten"}:
        score = min(score, 29.0)
    elif normalized_freshness == "overripe":
        score = min(score, 74.0)

    return max(0, min(100, round(score)))
