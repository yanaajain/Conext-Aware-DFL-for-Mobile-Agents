#!/usr/bin/env python3
"""Load the Car 2 monsoon checkpoint and run CPU inference on Raspberry Pi."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

from model import MonsoonCNN, load_checkpoint


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "monsoon_model.pth"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_image(path: Path, invert: bool) -> torch.Tensor:
    """Convert a digit image to the 1x1x28x28 tensor expected by the model."""

    with Image.open(path) as source:
        image = ImageOps.grayscale(source)
        if invert:
            image = ImageOps.invert(image)
        image = ImageOps.fit(image, (28, 28), method=Image.Resampling.LANCZOS)
        tensor = TF.pil_to_tensor(image).float().div(255.0)
    return tensor.unsqueeze(0)


def health_check_input() -> torch.Tensor:
    """Create a fixed digit-like input so no dataset is required on the Pi."""

    sample = torch.zeros(1, *MonsoonCNN.input_shape)
    sample[:, :, 4:8, 6:22] = 0.8
    sample[:, :, 8:14, 18:22] = 0.8
    sample[:, :, 13:17, 6:22] = 0.8
    sample[:, :, 17:23, 6:10] = 0.8
    sample[:, :, 22:26, 6:22] = 0.8
    return sample


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--image", type=Path, help="Optional MNIST-like digit image")
    parser.add_argument(
        "--invert",
        action="store_true",
        help="Invert a dark-digit-on-light-background input image",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable output")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    torch.set_num_threads(1)
    model, checkpoint = load_checkpoint(args.model, device="cpu")
    inputs = prepare_image(args.image, args.invert) if args.image else health_check_input()

    with torch.inference_mode():
        probabilities = torch.softmax(model(inputs), dim=1)[0]
    predicted_digit = int(probabilities.argmax())
    confidence = float(probabilities[predicted_digit])
    result = {
        "status": "ready",
        "source_id": checkpoint.get("source_id", "unknown"),
        "city": checkpoint.get("city", "unknown"),
        "context": checkpoint.get("context", "unknown"),
        "architecture": checkpoint.get("architecture"),
        "parameters": model.parameter_count(),
        "checkpoint_sha256": sha256(args.model),
        "input": str(args.image.resolve()) if args.image else "built-in health-check pattern",
        "predicted_digit": predicted_digit,
        "confidence": confidence,
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("Car 2 monsoon model: READY")
        print(f"Vehicle/context: {result['source_id']} / {result['city']} / {result['context']}")
        print(f"Architecture/parameters: {result['architecture']} / {result['parameters']:,}")
        print(f"Checkpoint SHA-256: {result['checkpoint_sha256']}")
        print(
            f"Input: {result['input']} | predicted digit={predicted_digit} "
            f"confidence={confidence:.4f}"
        )
        if args.image is None:
            print("Health check passed. Use --image PATH for an MNIST-like sample.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
