#!/usr/bin/env python3
"""Train one local vehicle model for rain/waterlogging with abnormalities.

The private partition is non-IID: digits 2 and 3 dominate, while 15% of the
samples are other digits. Most images use the monsoon/waterlogging transform;
a configurable minority uses normal, fog, and construction transforms so the
local model also learns from abnormal observations.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from raspberry_pi.train_vehicle import evaluate, select_non_iid_indices, train_one_vehicle
from src.data.context_transforms import get_context_transform
from src.models.mnist_cnn import MODEL_ARCHITECTURE_ID, SmallMNISTCNN
from src.utils.seed import set_global_seed
from src.utils.serialization import (
    CHECKPOINT_FORMAT_VERSION,
    clone_state_dict_to_cpu,
    save_checkpoint,
)


PROJECT_ROOT = Path(__file__).resolve().parent
VEHICLE_ID = "RAIN_V1"
CITY = "Chennai"
PRIMARY_CONTEXT = "monsoon"
PRIMARY_CONDITION = "rain_waterlogging"
DOMINANT_DIGITS = (2, 3)
ABNORMAL_CONTEXTS = ("normal_traffic", "fog", "urban_road_construction")


class MixedConditionMNIST(Dataset):
    """Apply a primary transform plus a deterministic minority of abnormalities."""

    def __init__(
        self,
        base_dataset: Dataset,
        indices: Sequence[int],
        primary_context: str,
        abnormal_contexts: Sequence[str],
        abnormal_fraction: float,
        seed: int,
    ) -> None:
        if not 0.0 <= abnormal_fraction < 1.0:
            raise ValueError("abnormal_fraction must be in [0, 1)")
        if abnormal_fraction > 0 and not abnormal_contexts:
            raise ValueError("abnormal_contexts cannot be empty when abnormalities are enabled")

        self.base_dataset = base_dataset
        self.indices = [int(index) for index in indices]
        self.primary_context = primary_context
        self.transforms = {primary_context: get_context_transform(primary_context)}
        self.transforms.update(
            {context: get_context_transform(context) for context in abnormal_contexts}
        )

        abnormal_count = int(round(len(self.indices) * abnormal_fraction))
        generator = torch.Generator().manual_seed(seed)
        abnormal_positions = torch.randperm(len(self.indices), generator=generator)[
            :abnormal_count
        ].tolist()
        self.context_by_position = [primary_context] * len(self.indices)
        for offset, position in enumerate(abnormal_positions):
            self.context_by_position[position] = abnormal_contexts[
                offset % len(abnormal_contexts)
            ]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, int]:
        image, label = self.base_dataset[self.indices[position]]
        context = self.context_by_position[position]
        return self.transforms[context](image), int(label)

    def context_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(self.context_by_position).items()))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--samples", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--abnormal-fraction", type=float, default=0.15)
    parser.add_argument("--minority-digit-fraction", type=float, default=0.15)
    parser.add_argument("--max-test-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=84)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "local_condition_models",
    )
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow torchvision to download MNIST when it is not present.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.epochs <= 0 or args.samples <= 0 or args.batch_size <= 0 or args.threads <= 0:
        raise SystemExit("epochs, samples, batch-size, and threads must be positive")
    if not 0.0 <= args.abnormal_fraction < 1.0:
        raise SystemExit("abnormal-fraction must be in [0, 1)")
    if not 0.0 < args.minority_digit_fraction < 1.0:
        raise SystemExit("minority-digit-fraction must be in (0, 1)")

    torch.set_num_threads(args.threads)
    set_global_seed(args.seed)
    tensor_transform = transforms.ToTensor()
    train_base = datasets.MNIST(
        root=str(args.data_dir), train=True, download=args.download, transform=tensor_transform
    )
    test_base = datasets.MNIST(
        root=str(args.data_dir), train=False, download=args.download, transform=tensor_transform
    )

    train_indices = select_non_iid_indices(
        labels=train_base.targets,
        dominant_digits=DOMINANT_DIGITS,
        sample_count=args.samples,
        dominant_fraction=1.0 - args.minority_digit_fraction,
        seed=args.seed,
    )
    train_dataset = MixedConditionMNIST(
        train_base,
        train_indices,
        PRIMARY_CONTEXT,
        ABNORMAL_CONTEXTS,
        args.abnormal_fraction,
        args.seed + 1,
    )
    test_indices = list(range(min(args.max_test_samples, len(test_base))))
    primary_test = MixedConditionMNIST(
        test_base, test_indices, PRIMARY_CONTEXT, (), 0.0, args.seed + 2
    )
    mixed_test = MixedConditionMNIST(
        test_base,
        test_indices,
        PRIMARY_CONTEXT,
        ABNORMAL_CONTEXTS,
        args.abnormal_fraction,
        args.seed + 3,
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    primary_loader = DataLoader(primary_test, batch_size=256, shuffle=False)
    mixed_loader = DataLoader(mixed_test, batch_size=256, shuffle=False)

    model = SmallMNISTCNN().cpu()
    started_at = time.perf_counter()
    training_loss, training_accuracy, samples_seen = train_one_vehicle(
        model, train_loader, args.epochs, args.learning_rate
    )
    elapsed_seconds = time.perf_counter() - started_at
    set_global_seed(args.seed + 1000)
    primary_accuracy, primary_per_digit = evaluate(model, primary_loader)
    set_global_seed(args.seed + 1000)
    mixed_accuracy, mixed_per_digit = evaluate(model, mixed_loader)

    digit_counts = Counter(int(train_base.targets[index]) for index in train_indices)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "rain_waterlogging_vehicle_model.pt"
    metrics_path = args.output_dir / "rain_waterlogging_vehicle_metrics.json"
    payload = {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "architecture": MODEL_ARCHITECTURE_ID,
        "model_state_dict": clone_state_dict_to_cpu(model.state_dict()),
        "source_id": VEHICLE_ID,
        "city": CITY,
        "context": PRIMARY_CONTEXT,
        "weather_condition": PRIMARY_CONDITION,
        "abnormal_contexts": list(ABNORMAL_CONTEXTS),
        "context_sample_counts": train_dataset.context_counts(),
        "digit_sample_counts": {str(digit): digit_counts[digit] for digit in range(10)},
        "sample_count": len(train_dataset),
        "samples_seen": samples_seen,
        "epochs": args.epochs,
        "training_loss": training_loss,
        "training_accuracy": training_accuracy,
        "primary_condition_accuracy": primary_accuracy,
        "mixed_condition_accuracy": mixed_accuracy,
    }
    save_checkpoint(checkpoint_path, payload)
    metrics = {
        key: value for key, value in payload.items() if key != "model_state_dict"
    }
    metrics.update(
        {
            "primary_per_digit_accuracy": primary_per_digit,
            "mixed_per_digit_accuracy": mixed_per_digit,
            "elapsed_seconds": elapsed_seconds,
            "checkpoint": str(checkpoint_path),
        }
    )
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Vehicle: {VEHICLE_ID} | primary condition: {PRIMARY_CONDITION}")
    print(f"Training contexts: {train_dataset.context_counts()}")
    print(f"Digit counts: {dict(sorted(digit_counts.items()))}")
    print(f"Training loss={training_loss:.4f} accuracy={training_accuracy:.4f}")
    print(f"Rain/waterlogging test accuracy={primary_accuracy:.4f}")
    print(f"Mixed-condition test accuracy={mixed_accuracy:.4f}")
    print(f"Saved checkpoint: {checkpoint_path}")
    print(f"Saved metrics: {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
