#!/usr/bin/env python3
"""Verify checkpoint integrity and compatibility with SmallMNISTCNN."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.mnist_cnn import MODEL_ARCHITECTURE_ID, SmallMNISTCNN
from src.utils.serialization import checkpoint_sha256, load_checkpoint, load_model_state


def main() -> int:
    """Load a checkpoint strictly and execute a shape-only forward pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint",
        nargs="?",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "checkpoints" / "HYD_V1_final.pt",
    )
    args = parser.parse_args()

    checkpoint = load_checkpoint(args.checkpoint)
    model = SmallMNISTCNN().cpu().eval()
    load_model_state(model, checkpoint, expected_architecture=MODEL_ARCHITECTURE_ID)
    with torch.inference_mode():
        output = model(torch.zeros(1, *model.input_shape))

    print(f"Checkpoint: {args.checkpoint.resolve()}")
    print(f"SHA-256: {checkpoint_sha256(args.checkpoint)}")
    print(f"Size: {args.checkpoint.stat().st_size / 1024:.1f} KiB")
    print(f"Architecture: {checkpoint.get('architecture', 'legacy checkpoint; inferred')}")
    print(f"Parameters: {model.parameter_count():,}")
    print(f"Forward output shape: {tuple(output.shape)}")
    print(f"Vehicle/source: {checkpoint.get('source_id', 'unknown')}")
    print(
        "City/context: "
        f"{checkpoint.get('city', 'unknown')} / {checkpoint.get('context', 'unknown')}"
    )
    print("Compatibility check: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
