"""Tests for the paper graph equations and recorded input parsing."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from generate_paper_graphs import (
    context_score,
    load_round_metrics,
    maximum_peer_contribution,
    relevance_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_completed_zone_a_score_is_point_76() -> None:
    score, contributions = context_score(
        {
            "location": 1.0,
            "environment": 0.2,
            "time": 1.0,
            "freshness": 1.0,
            "destination": 1.0,
        },
        {
            "location": 0.30,
            "environment": 0.30,
            "time": 0.10,
            "freshness": 0.15,
            "destination": 0.15,
        },
    )

    assert score == pytest.approx(0.76)
    assert contributions["environment"] == pytest.approx(0.06)


def test_relevance_decreases_with_age() -> None:
    values = [relevance_score(age, 0.76, delta=0.9, kappa=0.2) for age in range(5)]
    assert all(left > right for left, right in zip(values, values[1:]))


def test_beta_is_zero_below_threshold_and_bounded_by_cap() -> None:
    assert maximum_peer_contribution(0.50, 0.70, 0.55) == 0.0
    assert maximum_peer_contribution(1.00, 0.70, 0.55) == pytest.approx(0.70)
    assert maximum_peer_contribution(0.80, 0.70, 0.55) <= 0.70


def test_round_metrics_are_ordered_and_finite() -> None:
    rows = load_round_metrics(PROJECT_ROOT / "outputs" / "reports" / "round_metrics.csv")
    rounds = [row["round"] for row in rows]
    assert rounds == sorted(rounds)
    assert len(rows) == 8
    assert all(math.isfinite(row["avg_local_loss"]) for row in rows)
