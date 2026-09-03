#!/usr/bin/env python3
"""Train the standalone Car 2 monsoon-context model on a laptop.

MNIST is an experimental analogy here. Monsoon samples receive rain streaks,
blur, reduced contrast, and a dark lower band representing waterlogging.
Digits 2 and 3 are deliberately over-represented to simulate private,
non-IID observations made by Car 2 in Chennai.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF

from model import ARCHITECTURE_ID, CHECKPOINT_VERSION, MonsoonCNN


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config" / "car2_monsoon.json"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def monsoon_transform(image: torch.Tensor, seed: int) -> torch.Tensor:
    """Apply a deterministic monsoon analogy to one MNIST tensor."""

    generator = torch.Generator().manual_seed(seed)
    blurred = TF.gaussian_blur(image, kernel_size=3, sigma=0.8)
    low_contrast = torch.clamp(0.18 + 0.68 * blurred, 0.0, 1.0)

    # Column-correlated noise reads as rain streaks on a 28x28 input.
    columns = torch.randn(
        (1, 1, image.shape[-1]), generator=generator, dtype=image.dtype
    )
    streaks = columns.expand_as(image) * 0.13
    pixel_noise = torch.randn(image.shape, generator=generator, dtype=image.dtype) * 0.025
    transformed = torch.clamp(low_contrast + streaks + pixel_noise, 0.0, 1.0)

    # Darken the lower portion as a simple waterlogging/occlusion analogy.
    band_height = max(2, int(image.shape[-2] * 0.22))
    transformed = transformed.clone()
    transformed[:, -band_height:, :] *= 0.30
    return transformed


class Car2Dataset(Dataset):
    """A deterministic mix of monsoon and normal samples."""

    def __init__(
        self,
        base_dataset: Dataset,
        indices: Sequence[int],
        monsoon_fraction: float,
        seed: int,
    ) -> None:
        self.base_dataset = base_dataset
        self.indices = [int(index) for index in indices]
        monsoon_count = round(len(self.indices) * monsoon_fraction)
        generator = torch.Generator().manual_seed(seed)
        monsoon_positions = set(
            torch.randperm(len(self.indices), generator=generator)[:monsoon_count].tolist()
        )
        self.is_monsoon = [position in monsoon_positions for position in range(len(self.indices))]
        self.seed = seed

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, int]:
        image, label = self.base_dataset[self.indices[position]]
        if self.is_monsoon[position]:
            image = monsoon_transform(image, self.seed * 100_000 + position)
        return image, int(label)

    def context_counts(self) -> dict[str, int]:
        monsoon_count = sum(self.is_monsoon)
        return {
            "monsoon": monsoon_count,
            "normal_abnormality": len(self) - monsoon_count,
        }


def select_non_iid_indices(
    labels: torch.Tensor,
    sample_count: int,
    dominant_digits: Sequence[int],
    dominant_fraction: float,
    seed: int,
) -> list[int]:
    """Select a reproducible partition dominated equally by chosen digits."""

    if sample_count > len(labels):
        raise ValueError(f"samples cannot exceed dataset size ({len(labels)})")
    generator = torch.Generator().manual_seed(seed)
    dominant_set = {int(digit) for digit in dominant_digits}
    dominant_pool = torch.tensor(
        [index for index, label in enumerate(labels) if int(label) in dominant_set]
    )
    minority_pool = torch.tensor(
        [index for index, label in enumerate(labels) if int(label) not in dominant_set]
    )
    dominant_count = round(sample_count * dominant_fraction)
    minority_count = sample_count - dominant_count
    if dominant_count > len(dominant_pool) or minority_count > len(minority_pool):
        raise ValueError("Requested non-IID split exceeds the available samples")
    selected = torch.cat(
        (
            dominant_pool[torch.randperm(len(dominant_pool), generator=generator)[:dominant_count]],
            minority_pool[torch.randperm(len(minority_pool), generator=generator)[:minority_count]],
        )
    )
    order = torch.randperm(len(selected), generator=generator)
    return selected[order].tolist()


def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, dict[str, float]]:
    correct = 0
    total = 0
    per_digit_correct = Counter()
    per_digit_total = Counter()
    model.eval()
    with torch.inference_mode():
        for inputs, labels in loader:
            predictions = model(inputs).argmax(dim=1)
            matches = predictions.eq(labels)
            correct += int(matches.sum())
            total += labels.numel()
            for label, match in zip(labels.tolist(), matches.tolist()):
                per_digit_total[label] += 1
                per_digit_correct[label] += int(match)
    per_digit = {
        str(digit): per_digit_correct[digit] / max(1, per_digit_total[digit])
        for digit in range(10)
    }
    return correct / max(1, total), per_digit


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "monsoon_model.pth")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(args.config)
    training = config["training"]
    epochs = args.epochs if args.epochs is not None else int(training["epochs"])
    sample_count = args.samples if args.samples is not None else int(training["samples"])
    batch_size = int(training["batch_size"])
    learning_rate = float(training["learning_rate"])
    seed = int(training["seed"])
    threads = int(training.get("threads", min(4, os.cpu_count() or 1)))
    monsoon_fraction = float(config["context"]["monsoon_fraction"])
    dominant_fraction = float(config["data_partition"]["dominant_fraction"])
    dominant_digits = [int(value) for value in config["data_partition"]["dominant_digits"]]

    if epochs <= 0 or sample_count <= 0 or batch_size <= 0 or threads <= 0:
        raise SystemExit("epochs, samples, batch_size, and threads must be positive")
    if not 0.0 <= monsoon_fraction <= 1.0 or not 0.0 < dominant_fraction < 1.0:
        raise SystemExit("Invalid context or partition fraction in the config")

    torch.set_num_threads(threads)
    set_seed(seed)
    to_tensor = transforms.ToTensor()
    train_base = datasets.MNIST(
        root=str(args.data_dir), train=True, download=args.download, transform=to_tensor
    )
    test_base = datasets.MNIST(
        root=str(args.data_dir), train=False, download=args.download, transform=to_tensor
    )
    train_indices = select_non_iid_indices(
        train_base.targets, sample_count, dominant_digits, dominant_fraction, seed
    )
    train_dataset = Car2Dataset(train_base, train_indices, monsoon_fraction, seed + 1)
    monsoon_test = Car2Dataset(
        test_base, list(range(len(test_base))), monsoon_fraction=1.0, seed=seed + 2
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(monsoon_test, batch_size=256, shuffle=False)

    model = MonsoonCNN().cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.CrossEntropyLoss()
    started = time.perf_counter()
    final_loss = 0.0
    final_accuracy = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        seen = 0
        for inputs, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            batch_size_actual = labels.numel()
            total_loss += loss.detach().item() * batch_size_actual
            correct += int(logits.argmax(dim=1).eq(labels).sum())
            seen += batch_size_actual
        final_loss = total_loss / seen
        final_accuracy = correct / seen
        print(
            f"Epoch {epoch}/{epochs}: loss={final_loss:.4f}, "
            f"train_accuracy={final_accuracy:.4f}"
        )

    elapsed = time.perf_counter() - started
    test_accuracy, per_digit_accuracy = evaluate(model, test_loader)
    digit_counts = Counter(int(train_base.targets[index]) for index in train_indices)

    checkpoint = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "architecture": ARCHITECTURE_ID,
        "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "source_id": config["vehicle_id"],
        "city": config["city"],
        "context": config["context"]["name"],
        "weather_condition": config["context"]["weather_condition"],
        "shareable": True,
        "sample_count": len(train_dataset),
        "context_sample_counts": train_dataset.context_counts(),
        "digit_sample_counts": {str(digit): digit_counts[digit] for digit in range(10)},
        "epochs": epochs,
        "training_loss": final_loss,
        "training_accuracy": final_accuracy,
        "monsoon_test_accuracy": test_accuracy,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save(checkpoint, temporary_output)
    temporary_output.replace(args.output)

    metrics_path = args.output.with_name(f"{args.output.stem}_metrics.json")
    metrics = {key: value for key, value in checkpoint.items() if key != "model_state_dict"}
    metrics.update(
        {
            "per_digit_monsoon_accuracy": per_digit_accuracy,
            "elapsed_seconds": elapsed,
            "checkpoint_sha256": checkpoint_sha256(args.output),
            "checkpoint": str(args.output.resolve()),
        }
    )
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Monsoon test accuracy: {test_accuracy:.4f}")
    print(f"Saved checkpoint: {args.output.resolve()}")
    print(f"Saved metrics: {metrics_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
