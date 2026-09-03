"""Compact MNIST CNN shared by Car 2 training and Raspberry Pi inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


ARCHITECTURE_ID = "small_mnist_cnn_v1"
CHECKPOINT_VERSION = 1


class MonsoonCNN(nn.Module):
    """Small CPU-friendly classifier for 1x28x28 grayscale inputs."""

    architecture_id = ARCHITECTURE_ID
    input_shape = (1, 28, 28)
    number_of_classes = 10

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, self.number_of_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = self.pool(F.relu(self.conv1(inputs)))
        inputs = self.pool(F.relu(self.conv2(inputs)))
        inputs = torch.flatten(inputs, 1)
        inputs = F.relu(self.fc1(inputs))
        return self.fc2(inputs)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def load_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[MonsoonCNN, dict[str, Any]]:
    """Strictly load and validate a Car 2 checkpoint."""

    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # Compatibility with older PyTorch versions.
        checkpoint = torch.load(path, map_location=device)

    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a dictionary")
    if checkpoint.get("architecture") != ARCHITECTURE_ID:
        raise ValueError(
            "Incompatible architecture: "
            f"expected {ARCHITECTURE_ID!r}, got {checkpoint.get('architecture')!r}"
        )
    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint is missing model_state_dict")

    model = MonsoonCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint
