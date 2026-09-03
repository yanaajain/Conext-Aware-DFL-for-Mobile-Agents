#!/usr/bin/env python3
"""Continue one vehicle's MNIST training on a Raspberry Pi 5 CPU.

This is the first hardware-stage experiment. It loads a checkpoint generated
by the desktop simulation, reconstructs the same CNN, creates a deterministic
non-IID MNIST partition for one vehicle, trains locally, evaluates the model,
and writes a new CPU-portable checkpoint. No raw MNIST samples are transmitted
to another participant.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.context_transforms import get_context_transform
from src.models.mnist_cnn import MODEL_ARCHITECTURE_ID, SmallMNISTCNN
from src.utils.seed import set_global_seed
from src.utils.serialization import (
    CHECKPOINT_FORMAT_VERSION,
    clone_state_dict_to_cpu,
    load_checkpoint,
    load_model_state,
    save_checkpoint,
)


DOMINANT_DIGITS = {
    "HYD_V1": (0, 1),
    "HYD_V2": (1, 2),
    "CHE_V1": (2, 3),
    "CHE_V2": (3, 4),
    "DEL_V1": (4, 5),
    "DEL_V2": (5, 6),
    "BLR_V1": (6, 7),
    "BLR_V2": (7, 8),
    "KOL_V1": (8, 9),
    "KOL_V2": (9, 0),
}


class ContextMNISTSubset(Dataset):
    """Apply one simulated environmental transform to an MNIST subset."""

    def __init__(self, base_dataset: Dataset, indices: Sequence[int], context: str) -> None:
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.context_transform = get_context_transform(context)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, int]:
        image, label = self.base_dataset[self.indices[item]]
        return self.context_transform(image), int(label)


def select_non_iid_indices(
    labels: torch.Tensor,
    dominant_digits: Sequence[int],
    sample_count: int,
    dominant_fraction: float,
    seed: int,
) -> list[int]:
    """Select a deterministic skewed partition with dominant and minority digits."""
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    if not 0.0 < dominant_fraction < 1.0:
        raise ValueError("dominant_fraction must be between 0 and 1")
    dominant_digits = tuple(dict.fromkeys(int(digit) for digit in dominant_digits))
    if not dominant_digits or any(digit < 0 or digit > 9 for digit in dominant_digits):
        raise ValueError("dominant_digits must contain MNIST digits from 0 to 9")

    generator = torch.Generator().manual_seed(seed)
    dominant_target = int(round(sample_count * dominant_fraction))
    selected: list[int] = []

    for position, digit in enumerate(dominant_digits):
        allocation = dominant_target // len(dominant_digits)
        if position < dominant_target % len(dominant_digits):
            allocation += 1
        pool = torch.where(labels == digit)[0]
        permutation = torch.randperm(len(pool), generator=generator)
        selected.extend(pool[permutation[:allocation]].tolist())

    minority_target = sample_count - len(selected)
    minority_mask = torch.ones_like(labels, dtype=torch.bool)
    for digit in dominant_digits:
        minority_mask &= labels != digit
    minority_pool = torch.where(minority_mask)[0]
    permutation = torch.randperm(len(minority_pool), generator=generator)
    selected.extend(minority_pool[permutation[:minority_target]].tolist())

    if len(selected) != sample_count:
        raise ValueError(
            f"Requested {sample_count} samples but only selected {len(selected)}."
        )
    order = torch.randperm(len(selected), generator=generator).tolist()
    return [selected[index] for index in order]


def append_rare_digit_indices(
    labels: torch.Tensor,
    selected_indices: Sequence[int],
    rare_digit: int,
    rare_sample_count: int,
    seed: int,
) -> list[int]:
    """Append unique samples of one digit to emulate a rare local observation."""
    if rare_digit < 0 or rare_digit > 9:
        raise ValueError("rare_digit must be between 0 and 9")
    if rare_sample_count <= 0:
        return list(selected_indices)

    selected_set = set(int(index) for index in selected_indices)
    pool = [
        int(index)
        for index in torch.where(labels == rare_digit)[0].tolist()
        if int(index) not in selected_set
    ]
    if len(pool) < rare_sample_count:
        raise ValueError(
            f"Only {len(pool)} unused digit-{rare_digit} samples are available; "
            f"requested {rare_sample_count}."
        )
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(len(pool), generator=generator).tolist()
    combined = list(selected_indices) + [pool[index] for index in permutation[:rare_sample_count]]
    order = torch.randperm(len(combined), generator=generator).tolist()
    return [combined[index] for index in order]


def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, dict[str, float]]:
    """Return overall and per-digit classification accuracy using CPU inference."""
    model.eval()
    correct = 0
    total = 0
    correct_by_digit = torch.zeros(10, dtype=torch.int64)
    total_by_digit = torch.zeros(10, dtype=torch.int64)
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images)
            predictions = logits.argmax(dim=1)
            matches = predictions == labels
            correct += int(matches.sum().item())
            total += int(labels.numel())
            for digit in range(10):
                digit_mask = labels == digit
                correct_by_digit[digit] += (matches & digit_mask).sum().cpu()
                total_by_digit[digit] += digit_mask.sum().cpu()
    per_digit = {
        str(digit): float(correct_by_digit[digit].item())
        / max(int(total_by_digit[digit].item()), 1)
        for digit in range(10)
    }
    return correct / max(total, 1), per_digit


def train_one_vehicle(
    model: nn.Module,
    loader: DataLoader,
    epochs: int,
    learning_rate: float,
) -> tuple[float, float, int]:
    """Train locally and return average loss, training accuracy, and samples seen."""
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    loss_sum = 0.0
    correct = 0
    samples_seen = 0

    for _ in range(epochs):
        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            current_batch_size = int(labels.numel())
            loss_sum += float(loss.item()) * current_batch_size
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            samples_seen += current_batch_size

    return (
        loss_sum / max(samples_seen, 1),
        correct / max(samples_seen, 1),
        samples_seen,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line interface for the Pi training experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vehicle-id", default="HYD_V1", choices=sorted(DOMINANT_DIGITS))
    parser.add_argument(
        "--input-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "checkpoints" / "HYD_V1_final.pt",
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "raspberry_pi_outputs")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--context", help="Defaults to the context stored in the checkpoint.")
    parser.add_argument("--city", help="Defaults to the city stored in the checkpoint.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--samples", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--dominant-fraction", type=float, default=0.85)
    parser.add_argument(
        "--rare-digit",
        type=int,
        choices=range(10),
        help="Digit used as an analogy for a rare locally observed category.",
    )
    parser.add_argument(
        "--rare-samples",
        type=int,
        default=0,
        help="Extra rare-digit samples added to the local partition.",
    )
    parser.add_argument(
        "--run-name",
        help="Safe suffix used to keep baseline and rare-observation outputs separate.",
    )
    parser.add_argument("--max-test-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow torchvision to download MNIST if it is not already present.",
    )
    return parser


def main() -> int:
    """Run the checkpoint-load, local-train, evaluate, and save workflow."""
    args = build_parser().parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.threads <= 0:
        raise SystemExit("epochs, batch-size, and threads must be positive")
    if args.rare_samples < 0:
        raise SystemExit("rare-samples cannot be negative")
    if args.rare_samples and args.rare_digit is None:
        raise SystemExit("--rare-digit is required when --rare-samples is greater than zero")
    if args.run_name and not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_name):
        raise SystemExit("run-name may contain only letters, digits, underscores, and hyphens")

    torch.set_num_threads(args.threads)
    set_global_seed(args.seed)
    checkpoint = load_checkpoint(args.input_checkpoint)
    model = SmallMNISTCNN().cpu()
    load_model_state(model, checkpoint, expected_architecture=MODEL_ARCHITECTURE_ID)

    context = args.context or str(checkpoint.get("context", "normal_traffic"))
    city = args.city or str(checkpoint.get("city", "Hyderabad"))
    tensor_transform = transforms.ToTensor()
    train_base = datasets.MNIST(
        root=str(args.data_dir), train=True, download=args.download, transform=tensor_transform
    )
    test_base = datasets.MNIST(
        root=str(args.data_dir), train=False, download=args.download, transform=tensor_transform
    )

    train_indices = select_non_iid_indices(
        labels=train_base.targets,
        dominant_digits=DOMINANT_DIGITS[args.vehicle_id],
        sample_count=args.samples,
        dominant_fraction=args.dominant_fraction,
        seed=args.seed,
    )
    if args.rare_digit is not None and args.rare_samples:
        train_indices = append_rare_digit_indices(
            labels=train_base.targets,
            selected_indices=train_indices,
            rare_digit=args.rare_digit,
            rare_sample_count=args.rare_samples,
            seed=args.seed + 1,
        )
    train_dataset = ContextMNISTSubset(train_base, train_indices, context)
    test_indices = list(range(min(args.max_test_samples, len(test_base))))
    test_dataset = ContextMNISTSubset(test_base, test_indices, context)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=max(args.batch_size, 128),
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    print(f"Loaded: {args.input_checkpoint}")
    print(f"Vehicle: {args.vehicle_id} | city: {city} | context: {context}")
    print(f"Model: {MODEL_ARCHITECTURE_ID} | parameters: {model.parameter_count():,}")
    print(f"CPU threads: {args.threads} | local samples: {len(train_dataset)}")

    # Repeat the same stochastic context-transform sequence before and after
    # training so the comparison measures model change rather than new noise.
    set_global_seed(args.seed + 1000)
    accuracy_before, per_digit_before = evaluate(model, test_loader)
    set_global_seed(args.seed)
    started_at = time.perf_counter()
    training_loss, training_accuracy, samples_seen = train_one_vehicle(
        model=model,
        loader=train_loader,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
    )
    elapsed_seconds = time.perf_counter() - started_at
    set_global_seed(args.seed + 1000)
    accuracy_after, per_digit_after = evaluate(model, test_loader)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_stem = f"{args.vehicle_id}_pi_trained"
    if args.run_name:
        output_stem = f"{output_stem}_{args.run_name}"
    output_checkpoint = args.output_dir / f"{output_stem}.pt"
    output_metrics = args.output_dir / f"{output_stem}_metrics.json"
    model_version = int(checkpoint.get("model_version", 0)) + 1
    training_round = int(checkpoint.get("training_round", 0)) + 1
    payload = {
        "project_title": checkpoint.get(
            "project_title", "Location-based Decentralized FL for Mobile Agents"
        ),
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "architecture": MODEL_ARCHITECTURE_ID,
        "model_state_dict": clone_state_dict_to_cpu(model.state_dict()),
        "model_version": model_version,
        "source_id": args.vehicle_id,
        "city": city,
        "context": context,
        "training_round": training_round,
        "sample_count": samples_seen,
        "validation_accuracy": accuracy_after,
        "training_loss": training_loss,
        "training_accuracy": training_accuracy,
        "rare_digit": args.rare_digit,
        "rare_sample_count": args.rare_samples,
        "base_checkpoint": args.input_checkpoint.name,
        "training_device": "Raspberry Pi 5 CPU",
        "elapsed_seconds": elapsed_seconds,
    }
    save_checkpoint(output_checkpoint, payload)

    metrics = {
        "vehicle_id": args.vehicle_id,
        "city": city,
        "context": context,
        "dominant_digits": list(DOMINANT_DIGITS[args.vehicle_id]),
        "rare_digit": args.rare_digit,
        "rare_sample_count": args.rare_samples,
        "local_samples": len(train_dataset),
        "epochs": args.epochs,
        "samples_seen": samples_seen,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "cpu_threads": args.threads,
        "accuracy_before": accuracy_before,
        "per_digit_accuracy_before": per_digit_before,
        "training_loss": training_loss,
        "training_accuracy": training_accuracy,
        "accuracy_after": accuracy_after,
        "per_digit_accuracy_after": per_digit_after,
        "elapsed_seconds": elapsed_seconds,
        "output_checkpoint": str(output_checkpoint),
    }
    output_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Accuracy before local training: {accuracy_before:.4f}")
    print(f"Training loss: {training_loss:.4f} | training accuracy: {training_accuracy:.4f}")
    print(f"Accuracy after local training:  {accuracy_after:.4f}")
    if args.rare_digit is not None and args.rare_samples:
        digit_key = str(args.rare_digit)
        print(
            f"Rare digit {args.rare_digit} accuracy: "
            f"{per_digit_before[digit_key]:.4f} -> {per_digit_after[digit_key]:.4f}"
        )
    print(f"Training time: {elapsed_seconds:.2f} seconds")
    print(f"Saved checkpoint: {output_checkpoint}")
    print(f"Saved metrics: {output_metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
