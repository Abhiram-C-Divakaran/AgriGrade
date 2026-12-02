from __future__ import annotations

import math
import pytest

from ml_backend.scoring import (
    calculate_quality_score,
    grade_from_score,
    recommendation_from_grade,
    severity_from_area,
)


@pytest.mark.parametrize(
    ("score", "expected_grade"),
    [
        (100, "A"),
        (90, "A"),
        (89, "B"),
        (75, "B"),
        (74, "C"),
        (55, "C"),
        (54, "D"),
        (30, "D"),
        (29, "Reject"),
        (0, "Reject"),
        (-10, "Reject"),
        (150, "A"),
    ],
)
def test_grade_boundaries(score: int, expected_grade: str) -> None:
    assert grade_from_score(score) == expected_grade


@pytest.mark.parametrize(
    ("area", "expected"),
    [
        (-5.0, "low"),
        (0.0, "low"),
        (2.99, "low"),
        (3.0, "medium"),
        (9.99, "medium"),
        (10.0, "high"),
        (50.0, "high"),
        (float("nan"), "low"),
    ],
)
def test_severity_from_area_bounds(area: float, expected: str) -> None:
    assert severity_from_area(area) == expected


@pytest.mark.parametrize(
    ("grade", "expected_fragment"),
    [
        ("A", "Premium"),
        ("B", "Normal"),
        ("C", "Processing"),
        ("D", "Poor quality"),
        ("Reject", "Reject"),
        ("UnknownGrade", "Manual inspection"),
    ],
)
def test_recommendation_matches_grade(grade: str, expected_fragment: str) -> None:
    assert expected_fragment.lower() in recommendation_from_grade(grade).lower()


def test_clean_apple_scores_100() -> None:
    score = calculate_quality_score([], freshness_state="fresh")
    assert score == 100
    assert grade_from_score(score) == "A"


def test_quality_score_stays_bounded_between_0_and_100() -> None:
    extreme_defects = [
        {"type": "mold", "affected_area_percent": 95.0, "confidence": 1.0, "severity": "high"},
        {"type": "rot", "affected_area_percent": 90.0, "confidence": 1.0, "severity": "high"},
    ]
    low_score = calculate_quality_score(extreme_defects, freshness_state="decayed")
    assert 0 <= low_score <= 100
    assert low_score == 0

    negative_defects = [
        {"type": "bruise", "affected_area_percent": -25.0, "confidence": 1.5, "severity": "low"},
    ]
    high_score = calculate_quality_score(negative_defects, freshness_state="fresh")
    assert 0 <= high_score <= 100
    assert high_score == 100


def test_mold_and_rot_hard_cap_rules() -> None:
    moderate_mold = [
        {"type": "mold", "affected_area_percent": 5.5, "confidence": 0.9, "severity": "medium"}
    ]
    assert calculate_quality_score(moderate_mold, freshness_state="ripe") <= 54
    assert grade_from_score(calculate_quality_score(moderate_mold, freshness_state="ripe")) in {"D", "Reject"}

    severe_mold = [
        {"type": "mold", "affected_area_percent": 16.0, "confidence": 0.8, "severity": "high"}
    ]
    assert calculate_quality_score(severe_mold, freshness_state="ripe") <= 29
    assert grade_from_score(calculate_quality_score(severe_mold, freshness_state="ripe")) == "Reject"

    moderate_rot = [
        {"type": "rot", "affected_area_percent": 11.0, "confidence": 0.85, "severity": "high"}
    ]
    assert calculate_quality_score(moderate_rot, freshness_state="ripe") <= 54

    severe_rot = [
        {"type": "rot", "affected_area_percent": 32.0, "confidence": 0.85, "severity": "high"}
    ]
    assert calculate_quality_score(severe_rot, freshness_state="ripe") <= 29
    assert grade_from_score(calculate_quality_score(severe_rot, freshness_state="ripe")) == "Reject"


def test_freshness_state_caps_are_case_insensitive() -> None:
    assert calculate_quality_score([], freshness_state="Decayed") <= 29
    assert calculate_quality_score([], freshness_state="decayed") <= 29
    assert calculate_quality_score([], freshness_state="Overripe") <= 74
    assert calculate_quality_score([], freshness_state="OVERRIPE") <= 74
    assert calculate_quality_score([], freshness_state="Ripe") == 100


def test_malformed_and_missing_defect_fields_handled_safely() -> None:
    assert calculate_quality_score(None, freshness_state=None) == 100

    weird_defects = [
        None,
        "bad-entry",
        123,
        {"type": "dark spot", "affected_area_percent": math.nan, "confidence": math.inf},
        {"type": None, "affected_area_percent": "not-a-number", "confidence": None},
        {"type": "pest-damage", "affected_area_percent": 4.0},  # missing confidence and severity
    ]
    score = calculate_quality_score(weird_defects, freshness_state="ripe")  # type: ignore[arg-type]
    assert 0 <= score <= 100
    assert score < 100
