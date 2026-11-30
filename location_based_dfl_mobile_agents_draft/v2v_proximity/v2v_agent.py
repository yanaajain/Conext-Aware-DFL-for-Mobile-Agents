#!/usr/bin/env python3
"""Zone A proximity-triggered model caching and context-aware blending.

Each Raspberry Pi becomes discoverable over classic Bluetooth and scans for
the configured peer. Repeated RSSI observations above a configurable threshold
trigger parallel model downloads over Tailscale. Each received model passes a
context-similarity gate, is checksum validated, cached, and blended into a
candidate checkpoint. The vehicle's active model is never changed.

Optional experiment metadata is copied into the JSONL event stream so measured
two-Pi runs can be compared and graphed without changing the communication
path. Bluetooth remains the encounter trigger.
"""

import argparse
import asyncio
import collections
import contextlib
import hashlib
import hmac
import json
import os
import re
import signal
import statistics
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping

import torch

from zone_a import blend_models, evaluate_similarity


SCHEMA_VERSION = 1
ARCHITECTURE_ID = "small_mnist_cnn_v1"
MAX_MODEL_BYTES = 50 * 1024 * 1024


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_component(value: object) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    return cleaned.strip("._-") or "unknown"


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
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


def restore_runtime_ownership(config: Mapping[str, Any]) -> None:
    """Return root-created runtime artifacts to the active model's owner."""

    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        return
    owner = Path(config["vehicle"]["active_model"]).stat()
    runtime_dir = Path(config["vehicle"]["runtime_dir"])
    if not runtime_dir.exists():
        return
    for directory, _subdirectories, filenames in os.walk(runtime_dir):
        directory_path = Path(directory)
        os.chown(directory_path, owner.st_uid, owner.st_gid)
        for filename in filenames:
            os.chown(directory_path / filename, owner.st_uid, owner.st_gid)


def load_torch_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a dictionary")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, Mapping) or not state:
        raise ValueError("Checkpoint is missing model_state_dict")
    architecture = checkpoint.get("architecture")
    if architecture and architecture != ARCHITECTURE_ID:
        raise ValueError(
            f"Unsupported architecture {architecture!r}; expected {ARCHITECTURE_ID!r}"
        )
    return checkpoint


def state_signature(checkpoint: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    state = checkpoint["model_state_dict"]
    return {str(key): tuple(value.shape) for key, value in state.items()}


def public_manifest(config: Mapping[str, Any]) -> dict[str, Any]:
    model_path = Path(config["vehicle"]["active_model"])
    checkpoint = load_torch_checkpoint(model_path)
    digest = sha256_file(model_path)
    metadata_keys = (
        "checkpoint_format_version",
        "checkpoint_version",
        "architecture",
        "source_id",
        "city",
        "context",
        "weather_condition",
        "model_version",
        "training_round",
        "sample_count",
        "epochs",
        "training_accuracy",
        "primary_condition_accuracy",
        "monsoon_test_accuracy",
    )
    metadata = {
        key: checkpoint.get(key)
        for key in metadata_keys
        if checkpoint.get(key) is None
        or isinstance(checkpoint.get(key), (str, int, float, bool))
    }
    zone_a_enabled = bool(config.get("zone_a", {}).get("enabled", False))
    if zone_a_enabled:
        # The checkpoint retains its training origin while this experiment's
        # manifest authoritatively places both vehicles in City A.
        if metadata.get("city") and metadata["city"] != config["vehicle"]["city"]:
            metadata["training_origin_city"] = metadata["city"]
        if metadata.get("context") and metadata["context"] != config["vehicle"]["context"]:
            metadata["training_origin_context"] = metadata["context"]
        metadata["architecture"] = ARCHITECTURE_ID
        metadata["source_id"] = config["vehicle"]["id"]
        metadata["city"] = config["vehicle"]["city"]
        metadata["context"] = config["vehicle"]["context"]
        metadata["destination_city"] = config["vehicle"].get(
            "destination_city", config["vehicle"]["city"]
        )
    else:
        metadata.setdefault("architecture", ARCHITECTURE_ID)
        metadata.setdefault("source_id", config["vehicle"]["id"])
        metadata.setdefault("city", config["vehicle"]["city"])
        metadata.setdefault("context", config["vehicle"]["context"])
    model_id = "_".join(
        (
            safe_component(metadata["source_id"]),
            safe_component(metadata["city"]),
            safe_component(metadata["context"]),
            digest[:12],
        )
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "model_id": model_id,
        "sha256": digest,
        "size_bytes": model_path.stat().st_size,
        "shareable": True,
        "metadata": metadata,
    }


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    for section in ("vehicle", "peer", "bluetooth", "transfer"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Configuration is missing section {section!r}")
    config["_config_path"] = str(path.resolve())
    config["vehicle"]["active_model"] = str(
        Path(config["vehicle"]["active_model"]).expanduser()
    )
    config["vehicle"]["runtime_dir"] = str(
        Path(config["vehicle"]["runtime_dir"]).expanduser()
    )
    threshold = int(config["bluetooth"]["rssi_threshold_dbm"])
    if not -100 <= threshold <= -20:
        raise ValueError("rssi_threshold_dbm must be between -100 and -20")
    if int(config["bluetooth"]["required_hits"]) < 1:
        raise ValueError("required_hits must be positive")
    enter_threshold = int(
        config["bluetooth"].get("enter_threshold_dbm", threshold)
    )
    exit_threshold = int(
        config["bluetooth"].get("exit_threshold_dbm", threshold - 8)
    )
    if enter_threshold <= exit_threshold:
        raise ValueError("enter_threshold_dbm must be greater than exit_threshold_dbm")
    if int(config["bluetooth"].get("rolling_window_samples", 5)) < 1:
        raise ValueError("rolling_window_samples must be positive")
    if float(config["bluetooth"].get("exit_hold_seconds", 5)) < 0:
        raise ValueError("exit_hold_seconds cannot be negative")
    if int(config["bluetooth"].get("exit_required_medians", 3)) < 1:
        raise ValueError("exit_required_medians must be positive")
    if float(config["bluetooth"].get("signal_timeout_seconds", 0)) < 0:
        raise ValueError("signal_timeout_seconds cannot be negative")
    if int(config["bluetooth"].get("baseline_calibration_medians", 0)) < 0:
        raise ValueError("baseline_calibration_medians cannot be negative")
    if float(config["bluetooth"].get("approach_delta_db", 0)) < 0:
        raise ValueError("approach_delta_db cannot be negative")
    if float(config["bluetooth"].get("separation_drop_db", 0)) < 0:
        raise ValueError("separation_drop_db cannot be negative")
    zone_a = config.get("zone_a", {})
    if zone_a.get("enabled", False):
        if config["vehicle"].get("city") != zone_a.get("city"):
            raise ValueError("vehicle.city must match zone_a.city")
        alpha = float(zone_a.get("blending_alpha", 0.7))
        minimum = float(zone_a.get("minimum_context_similarity", 0.55))
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("zone_a.blending_alpha must be between 0 and 1")
        if not 0.0 <= minimum <= 1.0:
            raise ValueError(
                "zone_a.minimum_context_similarity must be between 0 and 1"
            )
        weights = zone_a.get("similarity_weights", {})
        if weights and abs(sum(float(value) for value in weights.values()) - 1.0) > 1e-9:
            raise ValueError("zone_a.similarity_weights must sum to 1.0")
    if not Path(config["vehicle"]["active_model"]).is_file():
        raise FileNotFoundError(config["vehicle"]["active_model"])
    return config


def shared_token(config: Mapping[str, Any]) -> str:
    if not bool(config["transfer"].get("require_shared_token", True)):
        return ""
    variable = config["transfer"].get("token_environment", "V2V_SHARED_TOKEN")
    token = os.environ.get(variable, "")
    if len(token) < 32:
        raise ValueError(
            f"Set {variable} to the same random secret of at least 32 characters on both vehicles"
        )
    return token


class ModelServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], config: dict[str, Any], token: str):
        super().__init__(address, ModelRequestHandler)
        self.config = config
        self.token = token


class ModelRequestHandler(BaseHTTPRequestHandler):
    server: ModelServer

    def _authenticated(self) -> bool:
        supplied = self.headers.get("X-V2V-Token", "")
        peer_ip = self.server.config["peer"]["tailscale_ip"]
        peer_matches = not peer_ip or self.client_address[0] == peer_ip
        token_required = bool(
            self.server.config.get("transfer", {}).get("require_shared_token", True)
        )
        token_matches = (
            hmac.compare_digest(supplied, self.server.token)
            if token_required
            else True
        )
        return peer_matches and token_matches

    def _error(self, status: HTTPStatus, message: str) -> None:
        payload = json.dumps({"error": message}).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        if not self._authenticated():
            self._error(HTTPStatus.FORBIDDEN, "unauthorized peer")
            return
        if self.path == "/manifest":
            payload = json.dumps(public_manifest(self.server.config)).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.path == "/model":
            model_path = Path(self.server.config["vehicle"]["active_model"])
            digest = sha256_file(model_path)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(model_path.stat().st_size))
            self.send_header("X-Model-SHA256", digest)
            self.end_headers()
            with model_path.open("rb") as handle:
                while block := handle.read(1024 * 1024):
                    self.wfile.write(block)
            return
        self._error(HTTPStatus.NOT_FOUND, "unknown endpoint")

    def do_POST(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        if not self._authenticated():
            self._error(HTTPStatus.FORBIDDEN, "unauthorized peer")
            return
        if self.path not in ("/encounter", "/proximity-state"):
            self._error(HTTPStatus.NOT_FOUND, "unknown endpoint")
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0 or content_length > 4096:
                raise ValueError("invalid encounter message size")
            message = json.loads(self.rfile.read(content_length).decode("utf-8"))
            if message.get("source_id") != self.server.config["peer"]["id"]:
                raise ValueError("encounter source_id does not match configured peer")
            rssi = message.get("rssi_dbm")
            if rssi is not None:
                rssi = int(rssi)
            median_rssi = message.get("median_rssi_dbm")
            if median_rssi is not None:
                median_rssi = float(median_rssi)
            exchange_id = message.get("exchange_id")
            if exchange_id is not None:
                exchange_id = safe_component(exchange_id)
        except (ValueError, json.JSONDecodeError) as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
            return

        if self.path == "/proximity-state":
            event = str(message.get("event", ""))
            if event not in ("proximity_entered", "proximity_exited"):
                self._error(HTTPStatus.BAD_REQUEST, "invalid proximity event")
                return
            sharing_enabled = event == "proximity_entered"
            record = {
                "timestamp_utc": utc_now(),
                "event": event,
                "local_vehicle": self.server.config["vehicle"]["id"],
                "peer_vehicle": self.server.config["peer"]["id"],
                "observed_by": self.server.config["peer"]["id"],
                "rssi_dbm": rssi,
                "median_rssi_dbm": median_rssi,
                "reason": message.get("reason", "peer_proximity_notification"),
                "sharing_enabled": sharing_enabled,
                "cached_model_retained": not sharing_enabled,
            }
            runtime_dir = Path(self.server.config["vehicle"]["runtime_dir"])
            append_encounter(runtime_dir, record)
            if self.server.config.get("zone_a", {}).get("enabled", False):
                append_zone_a_log(self.server.config, record)
            restore_runtime_ownership(self.server.config)
            label = "ENTERED" if sharing_enabled else "EXITED"
            sharing = "ENABLED" if sharing_enabled else "DISABLED"
            print(
                f"PEER PROXIMITY {label}: median RSSI={median_rssi} dBm | "
                f"SHARING {sharing}",
                flush=True,
            )
            payload = json.dumps({"status": "accepted"}).encode("utf-8")
            self.send_response(HTTPStatus.ACCEPTED)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        try:
            result = download_peer_model(
                self.server.config, self.server.token, rssi, exchange_id
            )
            print("Peer-triggered reciprocal cache pipeline completed:", flush=True)
            print(json.dumps(result, indent=2), flush=True)
        except Exception as exc:
            runtime_dir = Path(self.server.config["vehicle"]["runtime_dir"])
            record = {
                "timestamp_utc": utc_now(),
                "event": "reciprocal_model_exchange_failed",
                "exchange_id": exchange_id,
                "local_vehicle": self.server.config["vehicle"]["id"],
                "peer_vehicle": self.server.config["peer"]["id"],
                "rssi_dbm": rssi,
                "error": str(exc),
            }
            append_encounter(runtime_dir, record)
            if self.server.config.get("zone_a", {}).get("enabled", False):
                append_zone_a_log(self.server.config, record)
            restore_runtime_ownership(self.server.config)
            print(json.dumps(record, indent=2), flush=True)
            self._error(HTTPStatus.BAD_GATEWAY, str(exc))
            return

        payload = json.dumps(
            {
                "status": "completed",
                "exchange_id": exchange_id,
                "peer_cache_result": result,
            }
        ).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format_string: str, *args: object) -> None:
        print(
            f"[HTTP {self.client_address[0]}] " + format_string % args,
            flush=True,
        )


def start_model_server(config: dict[str, Any], token: str) -> ModelServer:
    address = (
        str(config["transfer"].get("listen_host", "0.0.0.0")),
        int(config["transfer"]["port"]),
    )
    server = ModelServer(address, config, token)
    thread = threading.Thread(target=server.serve_forever, name="model-server", daemon=True)
    thread.start()
    print(f"Model server listening on {address[0]}:{address[1]}", flush=True)
    return server


def request(url: str, token: str | None, timeout: float) -> Any:
    headers = {"X-V2V-Token": token} if token else {}
    return urllib.request.urlopen(
        urllib.request.Request(url, headers=headers),
        timeout=timeout,
    )


def read_cache_index(runtime_dir: Path) -> dict[str, Any]:
    path = runtime_dir / "cache" / "index.json"
    if not path.is_file():
        return {"schema_version": SCHEMA_VERSION, "entries": []}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("entries"), list):
        raise ValueError(f"Invalid cache index: {path}")
    return payload


def append_encounter(runtime_dir: Path, record: Mapping[str, Any]) -> None:
    log_path = runtime_dir / "encounters.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def append_zone_a_log(
    config: Mapping[str, Any], record: Mapping[str, Any]
) -> None:
    """Write the experiment-specific, line-delimited simulation record."""

    runtime_dir = Path(config["vehicle"]["runtime_dir"])
    zone_settings = config.get("zone_a", {})
    experiment = config.get("_experiment", {})
    enriched = {
        "simulation_id": config.get("zone_a", {}).get(
            "simulation_id", "zone-a-city-a-two-vehicle"
        ),
        "scope": "Zone A / City A / intra-city V2V",
        "experiment_id": experiment.get("id"),
        "scenario": experiment.get("scenario"),
        "trial": experiment.get("trial"),
        "encounter_trigger": "classic_bluetooth",
        "model_transfer": "http_over_configured_peer_network",
        "algorithm": {
            "minimum_context_similarity": zone_settings.get(
                "minimum_context_similarity"
            ),
            "blending_alpha": zone_settings.get("blending_alpha"),
            "model_age_rounds": zone_settings.get("model_age_rounds"),
            "max_model_age_rounds": zone_settings.get("max_model_age_rounds"),
        },
        **record,
    }
    destination = runtime_dir / "zone_a_simulation.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(enriched, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def download_peer_model(
    config: dict[str, Any],
    token: str | None,
    rssi: int | None,
    exchange_id: str | None = None,
) -> dict[str, Any]:
    pipeline_started = time.perf_counter()
    peer = config["peer"]
    transfer = config["transfer"]
    base_url = f"http://{peer['tailscale_ip']}:{int(transfer['port'])}"
    timeout = float(transfer.get("timeout_seconds", 20))
    runtime_dir = Path(config["vehicle"]["runtime_dir"])
    index = read_cache_index(runtime_dir)

    with request(f"{base_url}/manifest", token, timeout) as response:
        manifest = json.loads(response.read().decode("utf-8"))
    if manifest.get("metadata", {}).get("source_id") != peer["id"]:
        raise ValueError("Peer manifest source_id does not match configured peer")
    if manifest.get("metadata", {}).get("architecture") != ARCHITECTURE_ID:
        raise ValueError("Peer model architecture is incompatible")
    expected_size = int(manifest["size_bytes"])
    expected_digest = str(manifest["sha256"])
    if expected_size <= 0 or expected_size > MAX_MODEL_BYTES:
        raise ValueError(f"Peer model size is invalid: {expected_size}")

    zone_settings = config.get("zone_a", {})
    zone_enabled = bool(zone_settings.get("enabled", False))
    local_manifest: dict[str, Any] | None = None
    gate: dict[str, Any] | None = None
    if zone_enabled:
        local_manifest = public_manifest(config)
        gate = evaluate_similarity(
            local_manifest,
            manifest,
            zone_settings,
            str(
                config["vehicle"].get(
                    "destination_city", config["vehicle"]["city"]
                )
            ),
        )
        if not gate["accepted"]:
            result = {
                "timestamp_utc": utc_now(),
                "event": "zone_a_context_gate_rejected",
                "exchange_id": exchange_id,
                "local_vehicle": config["vehicle"]["id"],
                "peer_vehicle": peer["id"],
                "rssi_dbm": rssi,
                "peer_model_id": manifest["model_id"],
                "context_gate": gate,
                "cached": False,
                "blended": False,
                "model_bytes_transferred": 0,
                "model_transfer_duration_seconds": 0.0,
                "pipeline_duration_seconds": round(
                    time.perf_counter() - pipeline_started, 6
                ),
                "active_model_unchanged": True,
            }
            append_encounter(runtime_dir, result)
            append_zone_a_log(config, result)
            restore_runtime_ownership(config)
            return result

    existing = next(
        (entry for entry in index["entries"] if entry.get("sha256") == expected_digest),
        None,
    )
    if existing and not (runtime_dir / str(existing.get("checkpoint", ""))).is_file():
        existing = None
    if existing:
        if zone_enabled:
            existing.update(
                {
                    "model_id": manifest["model_id"],
                    "source_type": "zone_a_v2v",
                    "metadata": manifest["metadata"],
                    "context_gate": gate,
                    "simulation_id": zone_settings.get("simulation_id"),
                }
            )
            atomic_json(
                runtime_dir / "cache" / "index.json",
                {
                    "schema_version": SCHEMA_VERSION,
                    "updated_at_utc": utc_now(),
                    "entries": index["entries"],
                },
            )
        blend_record = None
        if zone_enabled and local_manifest is not None and gate is not None:
            blend_record = blend_models(
                Path(config["vehicle"]["active_model"]),
                runtime_dir / existing["checkpoint"],
                runtime_dir,
                local_manifest,
                manifest,
                gate,
                float(zone_settings.get("blending_alpha", 0.7)),
            )
        result = {
            "timestamp_utc": utc_now(),
            "event": "model_already_cached",
            "exchange_id": exchange_id,
            "local_vehicle": config["vehicle"]["id"],
            "peer_vehicle": peer["id"],
            "rssi_dbm": rssi,
            "model_id": manifest["model_id"],
            "sha256": expected_digest,
            "model_bytes_transferred": 0,
            "model_transfer_duration_seconds": 0.0,
            "model_transfer_skipped": "already_cached",
            "pipeline_duration_seconds": round(
                time.perf_counter() - pipeline_started, 6
            ),
            "context_gate": gate,
            "blend": blend_record,
            "active_model_unchanged": True,
        }
        append_encounter(runtime_dir, result)
        if zone_enabled:
            append_zone_a_log(config, result)
        restore_runtime_ownership(config)
        return result

    models_dir = runtime_dir / "cache" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    destination = models_dir / f"{safe_component(manifest['model_id'])}.pth"
    with tempfile.NamedTemporaryFile(
        prefix=f".{destination.name}.", suffix=".part", dir=models_dir, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        received = 0
        try:
            model_transfer_started = time.perf_counter()
            with request(f"{base_url}/model", token, timeout) as response:
                while block := response.read(1024 * 1024):
                    received += len(block)
                    if received > MAX_MODEL_BYTES:
                        raise ValueError("Peer model exceeded the maximum transfer size")
                    temporary.write(block)
            model_transfer_duration = time.perf_counter() - model_transfer_started
            temporary.flush()
            os.fsync(temporary.fileno())
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

    try:
        if received != expected_size:
            raise ValueError(f"Transfer size mismatch: expected {expected_size}, got {received}")
        actual_digest = sha256_file(temporary_path)
        if not hmac.compare_digest(actual_digest, expected_digest):
            raise ValueError("Downloaded model SHA-256 does not match the manifest")
        local_checkpoint = load_torch_checkpoint(Path(config["vehicle"]["active_model"]))
        peer_checkpoint = load_torch_checkpoint(temporary_path)
        if state_signature(local_checkpoint) != state_signature(peer_checkpoint):
            raise ValueError("Peer tensor names or shapes are incompatible with the local model")
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)

    received_at = utc_now()
    cache_record = {
        "model_id": manifest["model_id"],
        "checkpoint": str(destination.relative_to(runtime_dir)),
        "sha256": expected_digest,
        "size_bytes": expected_size,
        "cached_at_utc": received_at,
        "source_type": "zone_a_v2v" if zone_enabled else "v2v",
        "shareable": True,
        "received_from": peer["id"],
        "encounter_rssi_dbm": rssi,
        "metadata": manifest["metadata"],
        "context_gate": gate,
        "simulation_id": zone_settings.get("simulation_id") if zone_enabled else None,
    }
    entries = [
        entry for entry in index["entries"] if entry.get("model_id") != manifest["model_id"]
    ]
    entries.append(cache_record)
    atomic_json(
        runtime_dir / "cache" / "index.json",
        {
            "schema_version": SCHEMA_VERSION,
            "updated_at_utc": received_at,
            "entries": entries,
        },
    )
    blend_record = None
    if zone_enabled and local_manifest is not None and gate is not None:
        blend_record = blend_models(
            Path(config["vehicle"]["active_model"]),
            destination,
            runtime_dir,
            local_manifest,
            manifest,
            gate,
            float(zone_settings.get("blending_alpha", 0.7)),
        )
    result = {
        "timestamp_utc": received_at,
        "event": "model_received",
        "exchange_id": exchange_id,
        "local_vehicle": config["vehicle"]["id"],
        "peer_vehicle": peer["id"],
        "peer_ip": peer["tailscale_ip"],
        "peer_ble_address": peer["ble_address"],
        "rssi_dbm": rssi,
        "model_id": manifest["model_id"],
        "sha256": expected_digest,
        "size_bytes": expected_size,
        "model_bytes_transferred": received,
        "model_transfer_duration_seconds": round(model_transfer_duration, 6),
        "pipeline_duration_seconds": round(
            time.perf_counter() - pipeline_started, 6
        ),
        "cache_path": str(destination),
        "context_gate": gate,
        "blend": blend_record,
        "active_model_unchanged": True,
    }
    append_encounter(runtime_dir, result)
    if zone_enabled:
        append_zone_a_log(config, result)
    restore_runtime_ownership(config)
    return result


def notify_peer_encounter(
    config: Mapping[str, Any],
    token: str | None,
    rssi: int | None,
    exchange_id: str | None = None,
) -> dict[str, Any]:
    """Ask the peer to cache this model and wait for completion."""

    peer = config["peer"]
    transfer = config["transfer"]
    url = f"http://{peer['tailscale_ip']}:{int(transfer['port'])}/encounter"
    payload = json.dumps(
        {
            "source_id": config["vehicle"]["id"],
            "rssi_dbm": rssi,
            "exchange_id": exchange_id,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-V2V-Token"] = token
    encounter_request = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers=headers,
    )
    with urllib.request.urlopen(
        encounter_request,
        timeout=float(
            transfer.get(
                "bilateral_timeout_seconds",
                2 * float(transfer.get("timeout_seconds", 20)) + 10,
            )
        ),
    ) as response:
        result = json.loads(response.read().decode("utf-8"))
    if result.get("status") != "completed":
        raise ValueError(f"Peer did not complete reciprocal exchange: {result}")
    if exchange_id is not None and result.get("exchange_id") != exchange_id:
        raise ValueError("Peer returned a different bilateral exchange ID")
    return result


async def exchange_models_both_ways(
    config: dict[str, Any], token: str | None, rssi: int | None
) -> dict[str, Any]:
    """Complete and verify both cache directions for one encounter."""

    exchange_id = uuid.uuid4().hex
    local_result, peer_response = await asyncio.gather(
        asyncio.to_thread(
            download_peer_model, config, token, rssi, exchange_id
        ),
        asyncio.to_thread(
            notify_peer_encounter, config, token, rssi, exchange_id
        ),
        return_exceptions=True,
    )
    failures: list[str] = []
    if isinstance(local_result, Exception):
        failures.append(f"{config['vehicle']['id']} cache pipeline: {local_result}")
    if isinstance(peer_response, Exception):
        failures.append(f"{config['peer']['id']} cache pipeline: {peer_response}")
    if failures:
        raise RuntimeError(f"bilateral exchange {exchange_id} failed: {'; '.join(failures)}")

    peer_result = peer_response.get("peer_cache_result")
    if not isinstance(peer_result, dict):
        raise RuntimeError(
            f"bilateral exchange {exchange_id} returned no peer cache result"
        )
    record = {
        "timestamp_utc": utc_now(),
        "event": "bilateral_model_exchange_completed",
        "exchange_id": exchange_id,
        "local_vehicle": config["vehicle"]["id"],
        "peer_vehicle": config["peer"]["id"],
        "rssi_dbm": rssi,
        "local_cache_event": local_result.get("event"),
        "peer_cache_event": peer_result.get("event"),
        "directions_completed": [
            f"{config['peer']['id']}->{config['vehicle']['id']}",
            f"{config['vehicle']['id']}->{config['peer']['id']}",
        ],
        "active_models_unchanged": bool(
            local_result.get("active_model_unchanged")
            and peer_result.get("active_model_unchanged")
        ),
    }
    runtime_dir = Path(config["vehicle"]["runtime_dir"])
    append_encounter(runtime_dir, record)
    if config.get("zone_a", {}).get("enabled", False):
        append_zone_a_log(config, record)
    restore_runtime_ownership(config)
    return {
        **record,
        "local_cache_result": local_result,
        "peer_cache_result": peer_result,
    }


def notify_peer_proximity_state(
    config: Mapping[str, Any],
    token: str | None,
    event: str,
    rssi: int | None,
    median_rssi: float | None,
    reason: str,
) -> dict[str, Any]:
    """Mirror Car 1's proximity state into passive Car 2's simulation log."""

    if event not in ("proximity_entered", "proximity_exited"):
        raise ValueError(f"Unsupported proximity event: {event}")
    peer = config["peer"]
    transfer = config["transfer"]
    url = f"http://{peer['tailscale_ip']}:{int(transfer['port'])}/proximity-state"
    payload = json.dumps(
        {
            "source_id": config["vehicle"]["id"],
            "event": event,
            "rssi_dbm": rssi,
            "median_rssi_dbm": median_rssi,
            "reason": reason,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-V2V-Token"] = token
    proximity_request = urllib.request.Request(
        url, data=payload, method="POST", headers=headers
    )
    with urllib.request.urlopen(
        proximity_request,
        timeout=float(transfer.get("timeout_seconds", 20)),
    ) as response:
        result = json.loads(response.read().decode("utf-8"))
    if result.get("status") != "accepted":
        raise ValueError(f"Peer rejected proximity state: {result}")
    return result


class ProximityMonitor:
    def __init__(self, config: dict[str, Any], token: str | None, scan_only: bool):
        self.config = config
        self.token = token
        self.scan_only = scan_only
        sample_count = int(config["bluetooth"].get("rolling_window_samples", 5))
        self.samples: collections.deque[int] = collections.deque(maxlen=sample_count)
        baseline_count = int(
            config["bluetooth"].get("baseline_calibration_medians", 0)
        )
        self.baseline_medians: collections.deque[float] = collections.deque(
            maxlen=max(1, baseline_count)
        )
        self.baseline_required = baseline_count
        self.far_baseline_rssi: float | None = None
        self.peak_in_range_rssi: float | None = None
        self.hits: collections.deque[float] = collections.deque()
        self.last_sample = float("-inf")
        self.last_signal = float("-inf")
        self.last_print = 0.0
        self.last_attempt = float("-inf")
        self.last_raw_rssi: int | None = None
        self.last_median_rssi: float | None = None
        self.exit_candidate_since: float | None = None
        self.exit_candidate_samples = 0
        self.proximity_state = "OUT_OF_RANGE"
        self.exchange_in_progress = False

    def announce_initial_state(self) -> None:
        if not self.config["bluetooth"].get("scan_for_encounters", True):
            calibration = "passive role; waiting for scanner state"
        elif self.baseline_required:
            calibration = (
                f"calibrating separated baseline ({self.baseline_required} medians)"
            )
        else:
            calibration = "waiting for rolling RSSI samples"
        print(
            "PROXIMITY STATE: OUT_OF_RANGE | SHARING DISABLED | "
            + calibration,
            flush=True,
        )

    def _effective_enter_threshold(self) -> float:
        fixed = float(
            self.config["bluetooth"].get(
                "enter_threshold_dbm",
                self.config["bluetooth"]["rssi_threshold_dbm"],
            )
        )
        if self.far_baseline_rssi is None:
            return fixed
        delta = float(self.config["bluetooth"].get("approach_delta_db", 0))
        if delta <= 0:
            return fixed
        return max(fixed, self.far_baseline_rssi + delta)

    def _effective_exit_threshold(self) -> float:
        fixed = float(
            self.config["bluetooth"].get(
                "exit_threshold_dbm",
                int(self.config["bluetooth"]["rssi_threshold_dbm"]) - 8,
            )
        )
        if self.peak_in_range_rssi is None:
            return fixed
        drop = float(self.config["bluetooth"].get("separation_drop_db", 0))
        if drop <= 0:
            return fixed
        return max(fixed, self.peak_in_range_rssi - drop)

    def _record_transition(
        self,
        event: str,
        now: float,
        reason: str,
    ) -> None:
        sharing_enabled = event == "proximity_entered" and not self.scan_only
        record = {
            "timestamp_utc": utc_now(),
            "event": event,
            "local_vehicle": self.config["vehicle"]["id"],
            "peer_vehicle": self.config["peer"]["id"],
            "rssi_dbm": self.last_raw_rssi,
            "median_rssi_dbm": self.last_median_rssi,
            "enter_threshold_dbm": int(
                self.config["bluetooth"].get(
                    "enter_threshold_dbm",
                    self.config["bluetooth"]["rssi_threshold_dbm"],
                )
            ),
            "exit_threshold_dbm": int(
                self.config["bluetooth"].get(
                    "exit_threshold_dbm",
                    int(self.config["bluetooth"]["rssi_threshold_dbm"]) - 8,
                )
            ),
            "effective_enter_threshold_dbm": self._effective_enter_threshold(),
            "effective_exit_threshold_dbm": self._effective_exit_threshold(),
            "far_baseline_rssi_dbm": self.far_baseline_rssi,
            "peak_in_range_rssi_dbm": self.peak_in_range_rssi,
            "reason": reason,
            "sharing_enabled": sharing_enabled,
            "cached_model_retained": event == "proximity_exited",
            "monotonic_seconds": round(now, 3),
        }
        runtime_dir = Path(self.config["vehicle"]["runtime_dir"])
        append_encounter(runtime_dir, record)
        if self.config.get("zone_a", {}).get("enabled", False):
            append_zone_a_log(self.config, record)
        restore_runtime_ownership(self.config)

        label = "ENTERED" if event == "proximity_entered" else "EXITED"
        sharing = "ENABLED" if sharing_enabled else "DISABLED"
        suffix = "" if event == "proximity_entered" else " — cached model retained"
        print(
            f"PROXIMITY {label}: median RSSI={self.last_median_rssi} dBm | "
            f"SHARING {sharing}{suffix}",
            flush=True,
        )
        if not self.scan_only:
            raw_snapshot = self.last_raw_rssi
            median_snapshot = self.last_median_rssi
            asyncio.create_task(
                self._notify_peer_state(
                    event, reason, raw_snapshot, median_snapshot
                ),
                name=f"notify-peer-{event}",
            )

    async def _notify_peer_state(
        self,
        event: str,
        reason: str,
        raw_rssi: int | None,
        median_rssi: float | None,
    ) -> None:
        try:
            await asyncio.to_thread(
                notify_peer_proximity_state,
                self.config,
                self.token,
                event,
                raw_rssi,
                median_rssi,
                reason,
            )
        except Exception as exc:
            # A state-notification failure must not hide or reverse local gating.
            print(f"Peer proximity-state notification failed: {exc}", flush=True)

    def _exit_proximity(self, now: float, reason: str) -> None:
        if self.proximity_state != "IN_RANGE":
            return
        self.proximity_state = "OUT_OF_RANGE"
        self.hits.clear()
        self.exit_candidate_since = None
        self.exit_candidate_samples = 0
        self._record_transition("proximity_exited", now, reason)
        self.peak_in_range_rssi = None

    def check_timeouts(self) -> None:
        """Optionally mark a missing peer signal; disabled for classic BT by default."""

        if self.proximity_state != "IN_RANGE":
            return
        now = time.monotonic()
        timeout = float(
            self.config["bluetooth"].get("signal_timeout_seconds", 0)
        )
        if timeout > 0 and now - self.last_signal >= timeout:
            self._exit_proximity(now, "peer_signal_timeout")

    def detection_callback(self, device: Any, advertisement_data: Any) -> None:
        peer_address = self.config["peer"]["ble_address"].upper()
        if str(device.address).upper() != peer_address:
            return
        rssi = int(advertisement_data.rssi)
        now = time.monotonic()
        self.last_signal = now
        self.last_raw_rssi = rssi
        min_interval = float(
            self.config["bluetooth"].get("minimum_hit_interval_seconds", 1.0)
        )
        if now - self.last_sample < min_interval:
            return
        self.last_sample = now
        self.samples.append(rssi)
        required_samples = int(
            self.config["bluetooth"].get("rolling_window_samples", 5)
        )
        if len(self.samples) < required_samples:
            print(
                f"Peer {self.config['peer']['id']} raw RSSI={rssi} dBm | "
                f"collecting median samples {len(self.samples)}/{required_samples}",
                flush=True,
            )
            return
        median_rssi = float(statistics.median(self.samples))
        self.last_median_rssi = median_rssi
        if self.far_baseline_rssi is None and self.baseline_required:
            self.baseline_medians.append(median_rssi)
            collected = len(self.baseline_medians)
            print(
                "CALIBRATING SEPARATED BASELINE: keep cars at the starting "
                f"distance | {collected}/{self.baseline_required} | "
                f"median={median_rssi:.1f} dBm",
                flush=True,
            )
            if collected >= self.baseline_required:
                self.far_baseline_rssi = float(
                    statistics.median(self.baseline_medians)
                )
                print(
                    f"BASELINE LOCKED: {self.far_baseline_rssi:.1f} dBm | "
                    f"approach target>={self._effective_enter_threshold():.1f} dBm | "
                    "PROXIMITY SHARING ARMED",
                    flush=True,
                )
            return

        enter_threshold = self._effective_enter_threshold()
        if self.proximity_state == "IN_RANGE":
            if self.peak_in_range_rssi is None:
                self.peak_in_range_rssi = median_rssi
            else:
                self.peak_in_range_rssi = max(
                    self.peak_in_range_rssi, median_rssi
                )
        exit_threshold = self._effective_exit_threshold()
        if now - self.last_print >= 1.0:
            print(
                f"Peer {self.config['peer']['id']} raw={rssi} dBm | "
                f"median={median_rssi:.1f} dBm | state={self.proximity_state} | "
                f"enter>={enter_threshold:.1f}, exit<={exit_threshold:.1f} dBm | "
                f"baseline={self.far_baseline_rssi}",
                flush=True,
            )
            self.last_print = now

        if self.proximity_state == "IN_RANGE":
            if median_rssi <= exit_threshold:
                if self.exit_candidate_since is None:
                    self.exit_candidate_since = now
                    self.exit_candidate_samples = 1
                else:
                    self.exit_candidate_samples += 1
                hold = float(
                    self.config["bluetooth"].get("exit_hold_seconds", 5)
                )
                required_exit_medians = int(
                    self.config["bluetooth"].get("exit_required_medians", 3)
                )
                elapsed = now - self.exit_candidate_since
                print(
                    "EXIT CANDIDATE: fresh weak medians "
                    f"{self.exit_candidate_samples}/{required_exit_medians}, "
                    f"held {elapsed:.1f}/{hold:.1f} s",
                    flush=True,
                )
                if (
                    self.exit_candidate_samples >= required_exit_medians
                    and elapsed >= hold
                ):
                    self._exit_proximity(
                        now, "sustained_median_below_exit_threshold"
                    )
            else:
                self.exit_candidate_since = None
                self.exit_candidate_samples = 0
            return

        if median_rssi < enter_threshold:
            self.hits.clear()
            return

        # Classic Bluetooth discovery reports at an irregular rate. Treat the
        # configured window as the maximum allowed gap between consecutive
        # strong rolling medians, rather than requiring the complete sequence
        # to fit inside one short wall-clock window. A weak median below clears
        # the sequence, so isolated RSSI spikes still cannot open the gate.
        maximum_gap = float(self.config["bluetooth"]["hit_window_seconds"])
        if self.hits and now - self.hits[-1] > maximum_gap:
            self.hits.clear()
        self.hits.append(now)
        required = int(self.config["bluetooth"]["required_hits"])
        print(
            "ENTRY CANDIDATE: consecutive strong rolling medians "
            f"{len(self.hits)}/{required} | median={median_rssi:.1f} dBm "
            f">= {enter_threshold:.1f} dBm",
            flush=True,
        )
        if len(self.hits) >= required:
            self.hits.clear()
            self.proximity_state = "IN_RANGE"
            self.exit_candidate_since = None
            self.peak_in_range_rssi = median_rssi
            self._record_transition(
                "proximity_entered",
                now,
                "sustained_rssi_rise_above_separated_baseline",
            )
            if self.scan_only:
                return
            cooldown = float(self.config["bluetooth"]["cooldown_seconds"])
            if now - self.last_attempt < cooldown:
                remaining = cooldown - (now - self.last_attempt)
                print(
                    f"SHARING DEFERRED: cooldown has {remaining:.1f} seconds remaining",
                    flush=True,
                )
                asyncio.create_task(
                    self._exchange_after_cooldown(remaining, round(median_rssi)),
                    name="deferred-proximity-exchange",
                )
                return
            if not self.exchange_in_progress:
                self.last_attempt = now
                self.exchange_in_progress = True
                asyncio.create_task(self._exchange(round(median_rssi)))

    async def _exchange_after_cooldown(self, delay: float, rssi: int) -> None:
        await asyncio.sleep(max(0.0, delay))
        if self.proximity_state != "IN_RANGE" or self.exchange_in_progress:
            return
        self.last_attempt = time.monotonic()
        self.exchange_in_progress = True
        await self._exchange(rssi)

    async def _exchange(self, rssi: int) -> None:
        print(
            f"PROXIMITY TRIGGER: starting parallel two-way exchange at RSSI={rssi} dBm",
            flush=True,
        )
        try:
            result = await exchange_models_both_ways(
                self.config, self.token, rssi
            )
            print(
                "BILATERAL SHARING COMPLETED: "
                f"exchange_id={result['exchange_id']} | "
                f"{result['directions_completed'][0]}={result['local_cache_event']} | "
                f"{result['directions_completed'][1]}={result['peer_cache_event']}",
                flush=True,
            )
            print(json.dumps(result, indent=2), flush=True)
        except Exception as exc:
            runtime_dir = Path(self.config["vehicle"]["runtime_dir"])
            record = {
                "timestamp_utc": utc_now(),
                "event": "model_exchange_failed",
                "local_vehicle": self.config["vehicle"]["id"],
                "peer_vehicle": self.config["peer"]["id"],
                "rssi_dbm": rssi,
                "error": str(exc),
            }
            append_encounter(runtime_dir, record)
            if self.config.get("zone_a", {}).get("enabled", False):
                append_zone_a_log(self.config, record)
            restore_runtime_ownership(self.config)
            print(json.dumps(record, indent=2), flush=True)
        finally:
            self.exchange_in_progress = False


async def run_bluetooth(
    config: dict[str, Any], token: str | None, scan_only: bool
) -> None:
    """Use BR/EDR discovery RSSI, avoiding broken LE advertising on Pi 6.18."""

    try:
        from dbus_next import BusType, Message, MessageType, Variant
        from dbus_next.aio import MessageBus
    except ImportError as exc:
        raise RuntimeError("Install dbus-next from requirements.txt") from exc

    bluetooth = config["bluetooth"]
    adapter_path = bluetooth.get("adapter_path", "/org/bluez/hci0")
    peer_device_path = (
        adapter_path + "/dev_" + config["peer"]["ble_address"].upper().replace(":", "_")
    )
    monitor = ProximityMonitor(config, token, scan_only)
    bus = await MessageBus(bus_type=BusType.SYSTEM).connect()
    introspection = await bus.introspect("org.bluez", adapter_path)
    proxy = bus.get_proxy_object("org.bluez", adapter_path, introspection)
    adapter = proxy.get_interface("org.bluez.Adapter1")
    properties = proxy.get_interface("org.freedesktop.DBus.Properties")

    def emit_rssi(rssi_variant: Any) -> None:
        advertisement = type(
            "DiscoveryData", (), {"rssi": int(rssi_variant.value)}
        )()
        device = type("DiscoveredDevice", (), {"address": config["peer"]["ble_address"]})()
        monitor.detection_callback(device, advertisement)

    def message_handler(message: Any) -> None:
        if message.message_type != MessageType.SIGNAL or not message.body:
            return
        if (
            message.interface == "org.freedesktop.DBus.Properties"
            and message.member == "PropertiesChanged"
            and message.path == peer_device_path
            and message.body[0] == "org.bluez.Device1"
        ):
            changed = message.body[1]
            if "RSSI" in changed:
                emit_rssi(changed["RSSI"])
            return
        if (
            message.interface == "org.freedesktop.DBus.ObjectManager"
            and message.member == "InterfacesAdded"
            and message.body[0] == peer_device_path
        ):
            device_properties = message.body[1].get("org.bluez.Device1", {})
            if "RSSI" in device_properties:
                emit_rssi(device_properties["RSSI"])

    bus.add_message_handler(message_handler)
    match_rules = (
        "type='signal',sender='org.bluez',"
        "interface='org.freedesktop.DBus.Properties',"
        f"member='PropertiesChanged',path='{peer_device_path}'",
        "type='signal',sender='org.bluez',"
        "interface='org.freedesktop.DBus.ObjectManager',"
        "member='InterfacesAdded'",
    )
    for rule in match_rules:
        reply = await bus.call(
            Message(
                destination="org.freedesktop.DBus",
                path="/org/freedesktop/DBus",
                interface="org.freedesktop.DBus",
                member="AddMatch",
                signature="s",
                body=[rule],
            )
        )
        if reply.message_type == MessageType.ERROR:
            raise RuntimeError(f"Could not subscribe to BlueZ signals: {reply.body}")
    original_discoverable = await properties.call_get(
        "org.bluez.Adapter1", "Discoverable"
    )
    original_timeout = await properties.call_get(
        "org.bluez.Adapter1", "DiscoverableTimeout"
    )
    await properties.call_set("org.bluez.Adapter1", "Powered", Variant("b", True))
    await properties.call_set("org.bluez.Adapter1", "Pairable", Variant("b", True))
    await properties.call_set(
        "org.bluez.Adapter1", "DiscoverableTimeout", Variant("u", 0)
    )
    await properties.call_set(
        "org.bluez.Adapter1", "Discoverable", Variant("b", True)
    )
    await adapter.call_set_discovery_filter(
        {
            "Transport": Variant("s", "bredr"),
            "RSSI": Variant("n", -100),
        }
    )
    scan_for_encounters = bool(bluetooth.get("scan_for_encounters", True))
    discovery_started = False
    if scan_for_encounters:
        await adapter.call_start_discovery()
        discovery_started = True
    try:
        monitor.announce_initial_state()
        print(
            f"Classic Bluetooth discoverable as {bluetooth['advertised_name']}",
            flush=True,
        )
        if scan_for_encounters:
            print(
                f"Scanning for {config['peer']['id']} at {config['peer']['ble_address']}",
                flush=True,
            )
        else:
            print(
                f"Passive encounter role: waiting for {config['peer']['id']} to detect proximity",
                flush=True,
            )
        while True:
            await asyncio.sleep(1)
            monitor.check_timeouts()
    finally:
        if discovery_started:
            with contextlib.suppress(Exception):
                await adapter.call_stop_discovery()
        with contextlib.suppress(Exception):
            await properties.call_set(
                "org.bluez.Adapter1", "Discoverable", original_discoverable
            )
            await properties.call_set(
                "org.bluez.Adapter1", "DiscoverableTimeout", original_timeout
            )
        bus.remove_message_handler(message_handler)
        for rule in match_rules:
            with contextlib.suppress(Exception):
                await bus.call(
                    Message(
                        destination="org.freedesktop.DBus",
                        path="/org/freedesktop/DBus",
                        interface="org.freedesktop.DBus",
                        member="RemoveMatch",
                        signature="s",
                        body=[rule],
                    )
                )
        bus.disconnect()


def print_status(config: dict[str, Any]) -> int:
    runtime_dir = Path(config["vehicle"]["runtime_dir"])
    local_manifest = public_manifest(config)
    index = read_cache_index(runtime_dir)
    blended_index_path = runtime_dir / "blended" / "index.json"
    blended_index = {"entries": []}
    if blended_index_path.is_file():
        blended_index = json.loads(blended_index_path.read_text(encoding="utf-8"))
    report = {
        "vehicle": config["vehicle"]["id"],
        "zone": config.get("zone_a", {}),
        "active_model": config["vehicle"]["active_model"],
        "active_sha256": local_manifest["sha256"],
        "active_model_id": local_manifest["model_id"],
        "active_model_unchanged": True,
        "cached_models": index["entries"],
        "blended_candidates": blended_index.get("entries", []),
        "encounter_log": str(runtime_dir / "encounters.jsonl"),
        "zone_a_simulation_log": str(runtime_dir / "zone_a_simulation.jsonl"),
    }
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--experiment-id",
        help="identifier copied into measured JSONL records",
    )
    parser.add_argument(
        "--scenario",
        default="zone_a_normal_monsoon",
        help="scenario label copied into measured JSONL records",
    )
    parser.add_argument(
        "--trial",
        type=int,
        default=1,
        help="positive trial number copied into measured JSONL records",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--scan-only",
        action="store_true",
        help="advertise and print peer RSSI without transferring a model",
    )
    mode.add_argument("--serve-only", action="store_true", help="run only the model server")
    mode.add_argument(
        "--exchange-now",
        action="store_true",
        help="perform a bilateral model exchange now (peer server must be running)",
    )
    mode.add_argument("--status", action="store_true", help="show active and cached models")
    mode.add_argument("--self-test", action="store_true", help="validate config and local model")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.trial < 1:
        raise SystemExit("--trial must be positive")
    config = load_config(args.config)
    config["_experiment"] = {
        "id": args.experiment_id,
        "scenario": args.scenario,
        "trial": args.trial,
    }
    manifest = public_manifest(config)
    if args.self_test:
        print(
            json.dumps(
                {
                    "status": "ready",
                    "config": config["_config_path"],
                    "vehicle": config["vehicle"]["id"],
                    "peer": config["peer"]["id"],
                    "local_manifest": manifest,
                },
                indent=2,
            )
        )
        return 0
    if args.status:
        return print_status(config)

    token = None if args.scan_only else shared_token(config)
    if args.exchange_now:
        server = start_model_server(config, token)
        try:
            result = asyncio.run(exchange_models_both_ways(config, token, None))
            print(json.dumps(result, indent=2))
            return 0
        except Exception as exc:
            print(f"Bilateral exchange failed: {exc}", file=sys.stderr)
            return 1
        finally:
            server.shutdown()
            server.server_close()

    server = None
    if not args.scan_only:
        server = start_model_server(config, token)
    if args.serve_only:
        stop_event = threading.Event()

        def stop_server(_signum: int, _frame: object) -> None:
            stop_event.set()

        signal.signal(signal.SIGINT, stop_server)
        signal.signal(signal.SIGTERM, stop_server)
        try:
            while not stop_event.wait(1):
                pass
        finally:
            server.shutdown()
            server.server_close()
        return 0

    try:
        asyncio.run(run_bluetooth(config, token, args.scan_only))
    except KeyboardInterrupt:
        print("Stopping V2V agent", flush=True)
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
