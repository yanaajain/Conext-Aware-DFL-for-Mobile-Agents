"""Serialization helpers for model weights and checkpoints."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Mapping

import torch
import torch.nn as nn


CHECKPOINT_FORMAT_VERSION = 1


class CheckpointCompatibilityError(ValueError):
    """Raised when a checkpoint cannot be used with the requested model."""


def clone_state_dict_to_cpu(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Return a CPU clone of a model state_dict."""
    return {key: tensor.detach().cpu().clone() for key, tensor in state_dict.items()}


def save_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    """Save a lightweight checkpoint dictionary to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: Path) -> Dict[str, Any]:
    """Load a tensor-only checkpoint on CPU and validate its outer structure."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        # Compatibility with older PyTorch releases that predate weights_only.
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise CheckpointCompatibilityError(
            f"Expected a checkpoint dictionary, received {type(payload).__name__}."
        )
    return payload


def load_model_state(
    model: nn.Module,
    checkpoint: Mapping[str, Any],
    expected_architecture: str | None = None,
) -> None:
    """Strictly load model weights after checking optional architecture metadata."""
    architecture = checkpoint.get("architecture")
    if expected_architecture and architecture and architecture != expected_architecture:
        raise CheckpointCompatibilityError(
            "Checkpoint architecture "
            f"{architecture!r} does not match {expected_architecture!r}."
        )
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, Mapping):
        raise CheckpointCompatibilityError(
            "Checkpoint is missing a valid 'model_state_dict' mapping."
        )
    try:
        model.load_state_dict(dict(state_dict), strict=True)
    except RuntimeError as exc:
        raise CheckpointCompatibilityError(
            f"Checkpoint tensors do not match the model architecture: {exc}"
        ) from exc


def checkpoint_sha256(path: Path) -> str:
    """Return a SHA-256 digest for transfer-integrity checks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
