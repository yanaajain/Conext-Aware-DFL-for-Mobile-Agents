"""Zone A context gate and safe model blending for the two-vehicle demo."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import torch


DEFAULT_WEIGHTS = {
    "location": 0.30,
    "environment": 0.30,
    "time": 0.10,
    "freshness": 0.15,
    "destination": 0.15,
}

ENVIRONMENT_FAMILIES = (
    {"normal", "normal_traffic", "normal_dry", "office"},
    {"monsoon", "rain", "rain_waterlogging", "flood", "waterlogging"},
    {"fog", "mist", "low_visibility"},
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_component(value: object) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    return cleaned.strip("._-") or "unknown"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def environment_similarity(left: object, right: object) -> float:
    left_value = str(left or "unknown").lower()
    right_value = str(right or "unknown").lower()
    if left_value == right_value:
        return 1.0
    if any(left_value in family and right_value in family for family in ENVIRONMENT_FAMILIES):
        return 0.6
    return 0.2


def evaluate_similarity(
    local_manifest: Mapping[str, Any],
    peer_manifest: Mapping[str, Any],
    settings: Mapping[str, Any],
    destination_city: str,
) -> dict[str, Any]:
    """Evaluate the Zone A similarity gate and return an auditable breakdown."""

    local = local_manifest.get("metadata", {})
    peer = peer_manifest.get("metadata", {})
    local_city = str(local.get("city", ""))
    peer_city = str(peer.get("city", ""))
    zone_city = str(settings.get("city", "City_A"))
    same_zone = local_city == peer_city == zone_city

    age_rounds = max(0.0, float(settings.get("model_age_rounds", 0)))
    max_age = max(1.0, float(settings.get("max_model_age_rounds", 8)))
    components = {
        "location": 1.0 if same_zone else 0.0,
        "environment": environment_similarity(local.get("context"), peer.get("context")),
        "time": 1.0,
        "freshness": max(0.0, 1.0 - age_rounds / max_age),
        "destination": 1.0 if peer_city == destination_city else 0.2,
    }
    weights = {**DEFAULT_WEIGHTS, **settings.get("similarity_weights", {})}
    score = sum(float(weights[name]) * value for name, value in components.items())
    threshold = float(settings.get("minimum_context_similarity", 0.55))
    return {
        "accepted": same_zone and score >= threshold,
        "score": round(score, 6),
        "threshold": threshold,
        "same_zone": same_zone,
        "zone_city": zone_city,
        "components": components,
        "weights": weights,
    }


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(dict(payload), temporary_path)
        with temporary_path.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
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


def blend_models(
    local_model_path: Path,
    peer_model_path: Path,
    runtime_dir: Path,
    local_manifest: Mapping[str, Any],
    peer_manifest: Mapping[str, Any],
    gate: Mapping[str, Any],
    alpha: float,
) -> dict[str, Any]:
    """Create a blended candidate without replacing either active checkpoint."""

    try:
        local_checkpoint = torch.load(local_model_path, map_location="cpu", weights_only=True)
        peer_checkpoint = torch.load(peer_model_path, map_location="cpu", weights_only=True)
    except TypeError:
        local_checkpoint = torch.load(local_model_path, map_location="cpu")
        peer_checkpoint = torch.load(peer_model_path, map_location="cpu")

    local_state = local_checkpoint["model_state_dict"]
    peer_state = peer_checkpoint["model_state_dict"]
    if set(local_state) != set(peer_state):
        raise ValueError("Cannot blend checkpoints with different tensor names")

    blended_state: dict[str, Any] = {}
    for name, local_tensor in local_state.items():
        peer_tensor = peer_state[name]
        if tuple(local_tensor.shape) != tuple(peer_tensor.shape):
            raise ValueError(f"Cannot blend tensor {name!r}: shapes differ")
        if torch.is_floating_point(local_tensor) or torch.is_complex(local_tensor):
            blended_state[name] = alpha * local_tensor + (1.0 - alpha) * peer_tensor
        else:
            blended_state[name] = local_tensor.clone()

    created_at = utc_now()
    local_metadata = local_manifest["metadata"]
    peer_metadata = peer_manifest["metadata"]
    blend_id = (
        f"blend_{safe_component(local_metadata['source_id'])}_"
        f"{safe_component(peer_metadata['source_id'])}_"
        f"{local_manifest['sha256'][:8]}_{peer_manifest['sha256'][:8]}"
    )
    output_path = runtime_dir / "blended" / "models" / f"{blend_id}.pth"
    payload = {
        "checkpoint_format_version": 1,
        "architecture": local_metadata["architecture"],
        "source_id": f"{local_metadata['source_id']}+{peer_metadata['source_id']}",
        "city": local_metadata["city"],
        "context": f"{local_metadata['context']}__{peer_metadata['context']}",
        "source_type": "zone_a_v2v_blend",
        "created_at_utc": created_at,
        "local_parent": {
            "model_id": local_manifest["model_id"],
            "sha256": local_manifest["sha256"],
        },
        "peer_parent": {
            "model_id": peer_manifest["model_id"],
            "sha256": peer_manifest["sha256"],
        },
        "similarity_score": gate["score"],
        "similarity_breakdown": gate["components"],
        "local_weight": alpha,
        "peer_weight": 1.0 - alpha,
        "model_state_dict": blended_state,
    }
    _atomic_torch_save(output_path, payload)
    record = {
        "blend_id": blend_id,
        "checkpoint": str(output_path.relative_to(runtime_dir)),
        "sha256": sha256_file(output_path),
        "size_bytes": output_path.stat().st_size,
        "created_at_utc": created_at,
        "local_model_id": local_manifest["model_id"],
        "peer_model_id": peer_manifest["model_id"],
        "similarity_score": gate["score"],
        "local_weight": alpha,
        "peer_weight": 1.0 - alpha,
        "active_model_unchanged": True,
    }
    index_path = runtime_dir / "blended" / "index.json"
    entries: list[dict[str, Any]] = []
    if index_path.is_file():
        existing = json.loads(index_path.read_text(encoding="utf-8"))
        entries = list(existing.get("entries", []))
    entries = [entry for entry in entries if entry.get("blend_id") != blend_id]
    entries.append(record)
    _atomic_json(
        index_path,
        {"schema_version": 1, "updated_at_utc": created_at, "entries": entries},
    )
    return record
