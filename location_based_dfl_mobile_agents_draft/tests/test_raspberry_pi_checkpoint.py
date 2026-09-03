"""Tests for Raspberry Pi checkpoint compatibility helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.mnist_cnn import MODEL_ARCHITECTURE_ID, SmallMNISTCNN
from src.utils.serialization import (
    CheckpointCompatibilityError,
    load_checkpoint,
    load_model_state,
)
from raspberry_pi.train_vehicle import (
    append_rare_digit_indices,
    select_non_iid_indices,
)
from raspberry_pi.vehicle_model_store import inspect_store, stage_checkpoint


def test_model_is_small_and_has_expected_output_shape() -> None:
    model = SmallMNISTCNN()
    assert model.parameter_count() == 105_866
    assert model(torch.zeros(2, 1, 28, 28)).shape == (2, 10)


def test_legacy_simulation_checkpoint_loads_strictly(tmp_path: Path) -> None:
    original = SmallMNISTCNN()
    path = tmp_path / "legacy.pt"
    torch.save({"model_state_dict": original.state_dict(), "source_id": "HYD_V1"}, path)

    checkpoint = load_checkpoint(path)
    restored = SmallMNISTCNN()
    load_model_state(restored, checkpoint, expected_architecture=MODEL_ARCHITECTURE_ID)
    for expected, actual in zip(original.parameters(), restored.parameters()):
        assert torch.equal(expected, actual)


def test_wrong_architecture_is_rejected() -> None:
    checkpoint = {
        "architecture": "different_cnn_v2",
        "model_state_dict": SmallMNISTCNN().state_dict(),
    }
    with pytest.raises(CheckpointCompatibilityError, match="does not match"):
        load_model_state(
            SmallMNISTCNN(), checkpoint, expected_architecture=MODEL_ARCHITECTURE_ID
        )


def test_rare_observation_adds_unique_samples() -> None:
    labels = torch.arange(10).repeat_interleave(100)
    baseline = select_non_iid_indices(
        labels=labels,
        dominant_digits=(0, 1),
        sample_count=100,
        dominant_fraction=0.85,
        seed=42,
    )
    augmented = append_rare_digit_indices(
        labels=labels,
        selected_indices=baseline,
        rare_digit=9,
        rare_sample_count=20,
        seed=43,
    )

    assert len(augmented) == 120
    assert len(set(augmented)) == 120
    baseline_nines = sum(int(labels[index]) == 9 for index in baseline)
    augmented_nines = sum(int(labels[index]) == 9 for index in augmented)
    assert augmented_nines == baseline_nines + 20


def test_checkpoint_can_be_activated_and_cached(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "normal_road_model.pt"
    torch.save(
        {
            "checkpoint_format_version": 1,
            "architecture": MODEL_ARCHITECTURE_ID,
            "model_state_dict": SmallMNISTCNN().state_dict(),
            "source_id": "NORMAL_V1",
            "city": "Hyderabad",
            "context": "normal_traffic",
            "model_version": 2,
            "sample_count": 600,
        },
        checkpoint_path,
    )

    runtime_dir = tmp_path / "runtime"
    staged = stage_checkpoint(checkpoint_path, runtime_dir)

    assert (runtime_dir / staged["active"]["checkpoint"]).is_file()
    assert (runtime_dir / staged["cache"]["checkpoint"]).is_file()
    assert staged["cache"]["shareable"] is True
    report, valid = inspect_store(runtime_dir)
    assert valid is True
    assert len(report["checks"]) == 2


def test_cache_checksum_failure_is_reported(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "model.pt"
    torch.save(
        {
            "architecture": MODEL_ARCHITECTURE_ID,
            "model_state_dict": SmallMNISTCNN().state_dict(),
            "source_id": "NORMAL_V1",
        },
        checkpoint_path,
    )
    runtime_dir = tmp_path / "runtime"
    staged = stage_checkpoint(checkpoint_path, runtime_dir)
    cached_path = runtime_dir / staged["cache"]["checkpoint"]
    cached_path.write_bytes(b"corrupted")

    report, valid = inspect_store(runtime_dir)
    assert valid is False
    assert any(
        check["location"] == "cache" and not check["checksum_valid"]
        for check in report["checks"]
    )
