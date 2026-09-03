#!/usr/bin/env python3
"""Create a minimal, platform-independent Raspberry Pi deployment ZIP."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_PROJECT_FILES = (
    "src/__init__.py",
    "src/models/__init__.py",
    "src/models/mnist_cnn.py",
    "src/data/__init__.py",
    "src/data/context_transforms.py",
    "src/utils/__init__.py",
    "src/utils/seed.py",
    "src/utils/serialization.py",
    "raspberry_pi/README.md",
    "raspberry_pi/requirements-rpi.txt",
    "raspberry_pi/train_vehicle.py",
    "raspberry_pi/verify_checkpoint.py",
    "raspberry_pi/vehicle_model_store.py",
    "docs/project_scope_and_experimental_analysis.md",
)


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    """Write the source subset, checkpoint, and integrity manifest to a ZIP."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=(
            PROJECT_ROOT
            / "outputs"
            / "local_condition_models"
            / "normal_road_vehicle_model.pt"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "dist" / "NORMAL_V1_rpi5_bundle.zip",
    )
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint does not exist: {checkpoint}")
    missing = [relative for relative in REQUIRED_PROJECT_FILES if not (PROJECT_ROOT / relative).is_file()]
    if missing:
        raise SystemExit(f"Required bundle files are missing: {missing}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        checkpoint_archive_path = checkpoint.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        checkpoint_archive_path = f"outputs/checkpoints/{checkpoint.name}"
    manifest = {
        "project": "Location-based Decentralized FL for Mobile Agents",
        "target": "Raspberry Pi 5 (64-bit OS, CPU training)",
        "checkpoint": checkpoint_archive_path,
        "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_size_bytes": checkpoint.stat().st_size,
        "entrypoints": {
            "verify": "raspberry_pi/verify_checkpoint.py",
            "train": "raspberry_pi/train_vehicle.py",
            "stage_and_cache": "raspberry_pi/vehicle_model_store.py",
        },
    }

    with ZipFile(args.output, "w", compression=ZIP_DEFLATED) as archive:
        for relative in REQUIRED_PROJECT_FILES:
            archive.write(PROJECT_ROOT / relative, arcname=relative)
        archive.write(checkpoint, arcname=checkpoint_archive_path)
        archive.writestr("bundle_manifest.json", json.dumps(manifest, indent=2))

    print(f"Created: {args.output.resolve()}")
    print(f"Checkpoint SHA-256: {manifest['checkpoint_sha256']}")
    print(f"Bundle size: {args.output.stat().st_size / 1024:.1f} KiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
