"""Unit tests for non-IID MNIST partitioning."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mnist_partition import MNISTPartitionManager
from src.data.weather_condition_tracker import (
    WEATHER_CONDITIONS,
    WeatherConditionTracker,
    weather_condition_for,
)


@pytest.fixture(scope="module")
def partitions():
    # Reuse the project dataset when present so routine tests do not force a
    # second MNIST network download into a temporary directory.
    data_dir = PROJECT_ROOT / "data"
    routes = json.loads(
        (PROJECT_ROOT / "config" / "vehicle_routes.json").read_text(encoding="utf-8")
    )
    manager = MNISTPartitionManager(
        data_dir=data_dir,
        samples_per_vehicle=200,
        minority_class_fraction=0.15,
        seed=42,
    )
    datasets = manager.create_partitions(routes["vehicles"])
    return manager, datasets, routes["vehicles"]


def test_all_ten_vehicles_receive_data(partitions):
    manager, datasets, specs = partitions
    assert len(datasets) == 10
    for spec in specs:
        vid = spec["vehicle_id"]
        assert vid in datasets
        assert len(datasets[vid]) > 0


def test_distributions_differ(partitions):
    manager, datasets, specs = partitions
    label_sets = []
    for vid, ds in datasets.items():
        labels = [ds.base_dataset.targets[i].item() for i in ds.indices]
        label_sets.append(tuple(sorted(labels[:50])))
    assert len(set(label_sets)) > 1


def test_dominant_digits_assigned(partitions):
    manager, datasets, specs = partitions
    for spec in specs:
        vid = spec["vehicle_id"]
        dominant = set(spec["dominant_digits"])
        ds = datasets[vid]
        labels = [int(ds.base_dataset.targets[i].item()) for i in ds.indices]
        from collections import Counter

        counts = Counter(labels)
        top2 = {d for d, _ in counts.most_common(2)}
        assert dominant == top2 or dominant.issubset(set(counts.keys()))
        # Dominant digits should be the majority.
        dominant_count = sum(counts[d] for d in dominant)
        assert dominant_count > len(labels) * 0.5


def test_all_configured_contexts_map_to_slide_13_conditions(partitions):
    _, _, specs = partitions
    mapped = set()
    for spec in specs:
        mapped.add(weather_condition_for(spec["initial_context"]))
        for stage in spec.get("route_stages") or []:
            mapped.add(weather_condition_for(stage["context"]))
    assert mapped == set(WEATHER_CONDITIONS)


def test_weather_tracker_counts_unique_images_and_round_exposures(partitions):
    manager, _, specs = partitions
    tracker = WeatherConditionTracker(
        partitions=manager.partitions,
        vehicle_specs=specs,
        labels=manager.train_dataset.targets,
        number_of_rounds=8,
    )
    manifest = tracker.build_image_manifest()
    counts = tracker.build_condition_counts().set_index("weather_condition")

    assert len(manifest) == 2_000
    assert manifest["mnist_image_index"].is_unique
    assert int(counts["unique_image_count"].sum()) == 2_000
    assert int(counts["simulation_image_exposures"].sum()) == 16_000
    assert counts["unique_image_count"].to_dict() == {
        "normal_dry": 200,
        "rain_waterlogging": 600,
        "fog_pollution": 200,
        "congestion": 600,
        "narrow_roads": 200,
        "diversions_construction": 200,
    }
    assert counts["simulation_image_exposures"].to_dict() == {
        "normal_dry": 2_200,
        "rain_waterlogging": 5_400,
        "fog_pollution": 1_800,
        "congestion": 4_000,
        "narrow_roads": 1_000,
        "diversions_construction": 1_600,
    }
