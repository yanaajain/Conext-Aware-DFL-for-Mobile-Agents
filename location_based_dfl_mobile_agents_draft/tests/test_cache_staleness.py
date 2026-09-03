"""Unit tests for cache staleness and eviction."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.entities.model_cache import CachedModelEntry, ModelCache, ModelContextKey
from src.models.mnist_cnn import SmallMNISTCNN


def _entry(
    city: str,
    env: str,
    round_received: int,
    sim: float,
    acc: float,
    dest: float = 0.5,
    pinned: bool = False,
) -> CachedModelEntry:
    model = SmallMNISTCNN()
    return CachedModelEntry(
        context_key=ModelContextKey(city=city, environment=env),
        state_dict={k: v.detach().clone() for k, v in model.state_dict().items()},
        source_id="test",
        source_type="v2v",
        model_version=1,
        received_round=round_received,
        last_used_round=round_received,
        training_sample_count=100,
        validation_accuracy=acc,
        context_similarity=sim,
        staleness_score=0.0,
        destination_relevance=dest,
        is_pinned=pinned,
    )


def test_fresh_models_remain():
    cache = ModelCache(maximum_cache_size=4, maximum_staleness_rounds=4)
    cache.insert(_entry("Hyderabad", "rain", 5, 0.9, 0.8), current_round=5)
    removed = cache.purge_stale_and_irrelevant(current_round=6)
    assert removed == []
    assert len(cache) == 1


def test_stale_models_discarded():
    cache = ModelCache(maximum_cache_size=4, maximum_staleness_rounds=4)
    cache.insert(_entry("Hyderabad", "old_city_narrow_roads", 0, 0.9, 0.8), current_round=0)
    removed = cache.purge_stale_and_irrelevant(current_round=5)
    assert len(removed) == 1
    assert len(cache) == 0


def test_low_utility_evicted_when_full():
    cache = ModelCache(maximum_cache_size=2, maximum_staleness_rounds=4)
    cache.insert(_entry("Hyderabad", "a", 3, 0.9, 0.9, 0.9), current_round=3)
    cache.insert(_entry("Hyderabad", "b", 3, 0.2, 0.2, 0.1), current_round=3)
    accepted, reason = cache.insert(
        _entry("Chennai", "monsoon", 3, 0.95, 0.95, 1.0), current_round=3
    )
    assert accepted
    assert len(cache) == 2
    labels = cache.list_labels()
    assert "Hyderabad-b" not in labels
    assert "Chennai-monsoon" in labels


def test_pinned_source_models_survive_staleness_and_eviction():
    cache = ModelCache(maximum_cache_size=2, maximum_staleness_rounds=4)
    cache.insert(
        _entry(
            "Hyderabad",
            "normal_traffic",
            0,
            0.2,
            0.2,
            pinned=True,
        ),
        current_round=0,
    )
    cache.insert(
        _entry("Hyderabad", "temporary", 5, 0.1, 0.1),
        current_round=5,
    )

    removed = cache.purge_stale_and_irrelevant(current_round=6)
    assert "Hyderabad-normal_traffic" in cache.list_labels()
    assert all("normal_traffic" not in message for message in removed)

    accepted, _ = cache.insert(
        _entry("Chennai", "monsoon", 6, 0.95, 0.95, 1.0),
        current_round=6,
    )
    assert accepted
    assert "Hyderabad-normal_traffic" in cache.list_labels()
    assert "Chennai-monsoon" in cache.list_labels()


def test_exact_environment_from_source_city_beats_unrelated_destination_model():
    cache = ModelCache(maximum_cache_size=4, maximum_staleness_rounds=4)
    cache.insert(
        _entry(
            "Hyderabad",
            "office_hour_congestion",
            3,
            0.8,
            0.8,
            pinned=True,
        ),
        current_round=3,
    )
    cache.insert(
        _entry("Chennai", "monsoon", 3, 0.95, 0.95, 1.0),
        current_round=3,
    )

    selected = cache.best_for_context(
        "Chennai",
        "office_hour_congestion",
        current_round=4,
    )
    assert selected is not None
    assert selected.context_key == ModelContextKey(
        city="Hyderabad",
        environment="office_hour_congestion",
    )
