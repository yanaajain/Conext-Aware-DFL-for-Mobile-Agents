"""Unit tests for weighted model aggregation."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.entities.city_aggregation_point import CityAggregationPoint
from src.entities.model_cache import ModelContextKey
from src.models.mnist_cnn import SmallMNISTCNN


def test_weighted_averaging_shapes_and_values():
    model_a = SmallMNISTCNN()
    model_b = SmallMNISTCNN()
    # Force known values for one parameter.
    with torch.no_grad():
        for p in model_a.parameters():
            p.fill_(0.0)
        for p in model_b.parameters():
            p.fill_(2.0)

    agg = CityAggregationPoint(
        city="Hyderabad",
        name="Test Junction",
        lat=17.38,
        lon=78.48,
    )
    key = ModelContextKey(city="Hyderabad", environment="normal_traffic")
    record = agg.aggregate(
        [
            {
                "vehicle_id": "A",
                "state_dict": model_a.state_dict(),
                "sample_count": 100,
                "accuracy": 0.5,
            },
            {
                "vehicle_id": "B",
                "state_dict": model_b.state_dict(),
                "sample_count": 100,
                "accuracy": 0.6,
            },
        ],
        key,
        round_idx=1,
    )
    assert record is not None
    assert set(record.state_dict.keys()) == set(model_a.state_dict().keys())
    for name, tensor in record.state_dict.items():
        assert tensor.shape == model_a.state_dict()[name].shape
        assert torch.allclose(tensor, torch.ones_like(tensor), atol=1e-5)
