"""Unit tests for context similarity scoring."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.context.context_similarity import ContextSimilarityCalculator


def test_score_between_zero_and_one():
    calc = ContextSimilarityCalculator()
    result = calc.score(
        receiver_city="Hyderabad",
        receiver_environment="normal_traffic",
        receiver_lat=17.38,
        receiver_lon=78.48,
        receiver_destination="Chennai",
        sender_city="Delhi",
        sender_environment="fog",
        sender_lat=28.6,
        sender_lon=77.2,
        model_age_rounds=3,
    )
    assert 0.0 <= result.total <= 1.0


def test_same_city_same_context_scores_higher():
    calc = ContextSimilarityCalculator()
    same = calc.score(
        receiver_city="Hyderabad",
        receiver_environment="rain",
        receiver_lat=17.38,
        receiver_lon=78.48,
        receiver_destination="Hyderabad",
        sender_city="Hyderabad",
        sender_environment="rain",
        sender_lat=17.39,
        sender_lon=78.49,
        model_age_rounds=0,
    )
    different = calc.score(
        receiver_city="Hyderabad",
        receiver_environment="rain",
        receiver_lat=17.38,
        receiver_lon=78.48,
        receiver_destination="Hyderabad",
        sender_city="Delhi",
        sender_environment="fog",
        sender_lat=28.6,
        sender_lon=77.2,
        model_age_rounds=5,
    )
    assert same.total > different.total


def test_chennai_destination_relevance_when_approaching():
    calc = ContextSimilarityCalculator()
    chennai_model = calc.score(
        receiver_city="Hyderabad",
        receiver_environment="normal_traffic",
        receiver_lat=13.25,
        receiver_lon=80.15,
        receiver_destination="Chennai",
        sender_city="Chennai",
        sender_environment="monsoon",
        sender_lat=13.08,
        sender_lon=80.27,
        model_age_rounds=0,
    )
    delhi_model = calc.score(
        receiver_city="Hyderabad",
        receiver_environment="normal_traffic",
        receiver_lat=13.25,
        receiver_lon=80.15,
        receiver_destination="Chennai",
        sender_city="Delhi",
        sender_environment="fog",
        sender_lat=28.6,
        sender_lon=77.2,
        model_age_rounds=0,
    )
    assert chennai_model.destination_similarity > delhi_model.destination_similarity
    assert chennai_model.total > delhi_model.total
