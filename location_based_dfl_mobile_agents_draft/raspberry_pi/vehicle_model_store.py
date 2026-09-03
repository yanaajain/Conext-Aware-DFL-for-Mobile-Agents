#!/usr/bin/env python3
"""Validate, activate, and cache a vehicle CNN checkpoint on Raspberry Pi.

The active copy is used by the local vehicle.  A second, immutable copy is
registered in the exchange cache so a future V2V transport can send it without
touching the active model.  Only model weights and checkpoint metadata are
stored; no training images are copied into the cache.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.mnist_cnn import MODEL_ARCHITECTURE_ID, SmallMNISTCNN
from src.utils.serialization import checkpoint_sha256, load_checkpoint, load_model_state


DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "outputs" / "local_condition_models" / "normal_road_vehicle_model.pt"
)
DEFAULT_RUNTIME_DIR = PROJECT_ROOT / "raspberry_pi_runtime"
INDEX_SCHEMA_VERSION = 1


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_component(value: object) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    return text.strip("._-") or "unknown"


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        with source.open("rb") as input_handle:
            shutil.copyfileobj(input_handle, temporary, length=1024 * 1024)
        temporary.flush()
        os.fsync(temporary.fileno())
    try:
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
        json.dump(payload, temporary, indent=2, sort_keys=True)
        temporary.write("\n")
        temporary.flush()
        os.fsync(temporary.fileno())
    try:
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def validate_checkpoint(path: Path) -> tuple[dict[str, Any], str, int]:
    """Strictly load a checkpoint and execute a CPU shape check."""
    path = path.resolve()
    checkpoint = load_checkpoint(path)
    model = SmallMNISTCNN().cpu().eval()
    load_model_state(model, checkpoint, expected_architecture=MODEL_ARCHITECTURE_ID)
    with torch.inference_mode():
        output = model(torch.zeros(1, *model.input_shape))
    if tuple(output.shape) != (1, model.number_of_classes):
        raise ValueError(f"Unexpected inference output shape: {tuple(output.shape)}")
    return checkpoint, checkpoint_sha256(path), path.stat().st_size


def _public_metadata(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    """Extract JSON-safe exchange metadata without serializing model tensors."""
    keys = (
        "checkpoint_format_version",
        "architecture",
        "source_id",
        "city",
        "context",
        "weather_condition",
        "model_version",
        "training_round",
        "sample_count",
        "samples_seen",
        "epochs",
        "training_loss",
        "training_accuracy",
        "primary_condition_accuracy",
        "mixed_condition_accuracy",
    )
    metadata: dict[str, Any] = {}
    for key in keys:
        value = checkpoint.get(key)
        if value is None or isinstance(value, (str, int, float, bool)):
            metadata[key] = value
    return metadata


def stage_checkpoint(checkpoint_path: Path, runtime_dir: Path) -> dict[str, Any]:
    """Install a validated active checkpoint and add an exchange-cache copy."""
    checkpoint_path = checkpoint_path.resolve()
    runtime_dir = runtime_dir.resolve()
    checkpoint, digest, size_bytes = validate_checkpoint(checkpoint_path)
    metadata = _public_metadata(checkpoint)

    source_id = _safe_component(metadata.get("source_id") or "vehicle")
    city = _safe_component(metadata.get("city") or "unknown_city")
    context = _safe_component(metadata.get("context") or "unknown_context")
    version = int(metadata.get("model_version") or metadata.get("training_round") or 1)
    model_id = f"{source_id}_{city}_{context}_v{version}_{digest[:12]}"
    staged_at = _utc_now()

    active_path = runtime_dir / "active" / "model.pt"
    cached_path = runtime_dir / "cache" / "models" / f"{model_id}.pt"
    _atomic_copy(checkpoint_path, active_path)
    _atomic_copy(checkpoint_path, cached_path)

    active_record = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "model_id": model_id,
        "checkpoint": str(active_path.relative_to(runtime_dir)),
        "sha256": digest,
        "size_bytes": size_bytes,
        "activated_at_utc": staged_at,
        "metadata": metadata,
    }
    _atomic_json(runtime_dir / "active" / "manifest.json", active_record)

    cache_index_path = runtime_dir / "cache" / "index.json"
    if cache_index_path.is_file():
        try:
            cache_index = json.loads(cache_index_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise ValueError(f"Cannot read cache index {cache_index_path}: {exc}") from exc
    else:
        cache_index = {"schema_version": INDEX_SCHEMA_VERSION, "entries": []}

    cache_record = {
        "model_id": model_id,
        "checkpoint": str(cached_path.relative_to(runtime_dir)),
        "sha256": digest,
        "size_bytes": size_bytes,
        "cached_at_utc": staged_at,
        "source_type": "local",
        "shareable": True,
        "metadata": metadata,
    }
    entries = [
        entry for entry in cache_index.get("entries", []) if entry.get("model_id") != model_id
    ]
    entries.append(cache_record)
    cache_index = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "updated_at_utc": staged_at,
        "entries": entries,
    }
    _atomic_json(cache_index_path, cache_index)
    return {"active": active_record, "cache": cache_record, "runtime_dir": str(runtime_dir)}


def inspect_store(runtime_dir: Path) -> tuple[dict[str, Any], bool]:
    """Read the store manifests and verify every referenced file checksum."""
    runtime_dir = runtime_dir.resolve()
    active_manifest_path = runtime_dir / "active" / "manifest.json"
    cache_index_path = runtime_dir / "cache" / "index.json"
    if not active_manifest_path.is_file() or not cache_index_path.is_file():
        raise FileNotFoundError(
            f"Model store is not staged under {runtime_dir}; run the stage command first."
        )

    active = json.loads(active_manifest_path.read_text(encoding="utf-8"))
    cache_index = json.loads(cache_index_path.read_text(encoding="utf-8"))
    records = [("active", active)] + [
        ("cache", entry) for entry in cache_index.get("entries", [])
    ]
    checks: list[dict[str, Any]] = []
    all_valid = True
    for location, record in records:
        path = runtime_dir / record["checkpoint"]
        exists = path.is_file()
        actual_digest = checkpoint_sha256(path) if exists else None
        valid = exists and actual_digest == record.get("sha256")
        all_valid = all_valid and valid
        checks.append(
            {
                "location": location,
                "model_id": record.get("model_id"),
                "checkpoint": str(path),
                "exists": exists,
                "checksum_valid": valid,
                "shareable": record.get("shareable", location == "cache"),
            }
        )
    return {"runtime_dir": str(runtime_dir), "checks": checks}, all_valid


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    stage = subparsers.add_parser("stage", help="load, activate, and cache a checkpoint")
    stage.add_argument("checkpoint", nargs="?", type=Path, default=DEFAULT_CHECKPOINT)
    stage.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)

    status = subparsers.add_parser("status", help="verify active and cached copies")
    status.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "stage":
        result = stage_checkpoint(args.checkpoint, args.runtime_dir)
        active = result["active"]
        cache = result["cache"]
        metadata = active["metadata"]
        print("Vehicle model load: PASS")
        print(f"Model ID: {active['model_id']}")
        print(f"Architecture: {metadata.get('architecture')}")
        print(f"Source/city/context: {metadata.get('source_id')} / {metadata.get('city')} / {metadata.get('context')}")
        print(f"SHA-256: {active['sha256']}")
        print(f"Active checkpoint: {Path(result['runtime_dir']) / active['checkpoint']}")
        print(f"Exchange-cache copy: {Path(result['runtime_dir']) / cache['checkpoint']}")
        print("Cache registration: PASS (shareable=true)")
        return 0

    report, valid = inspect_store(args.runtime_dir)
    for check in report["checks"]:
        state = "PASS" if check["checksum_valid"] else "FAIL"
        print(
            f"[{state}] {check['location']}: {check['model_id']} | "
            f"shareable={str(check['shareable']).lower()} | {check['checkpoint']}"
        )
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
