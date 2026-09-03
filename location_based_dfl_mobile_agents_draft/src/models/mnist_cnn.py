"""Small CNN suitable for MNIST and later Raspberry Pi deployment."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_ARCHITECTURE_ID = "small_mnist_cnn_v1"


class SmallMNISTCNN(nn.Module):
    """Compact convolutional network for 28x28 grayscale digit classification.

    Architecture:
        Conv2d -> ReLU -> MaxPool -> Conv2d -> ReLU -> MaxPool
        -> Flatten -> Linear -> ReLU -> Linear(10)
    """

    architecture_id = MODEL_ARCHITECTURE_ID
    input_shape = (1, 28, 28)
    number_of_classes = 10

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning logits of shape [batch_size, 10]."""
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

    def parameter_count(self) -> int:
        """Return the total number of model parameters."""
        return sum(parameter.numel() for parameter in self.parameters())
