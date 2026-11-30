#!/usr/bin/env python3
"""Two-Raspberry-Pi bilateral model sharing over ZeroMQ and an IP mesh.

This is a parallel implementation of the existing Bluetooth/HTTP experiment.
The original scripts remain unchanged.  One Pi runs ``--serve-only`` and the
other runs ``--exchange-now``.  Completion is reported only after both Pis
have received (or checksum-verified in cache) the other Pi's model.
"""

from __future__ import annotations

import argparse
import csv
import hmac
import json
import os
import signal
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Mapping

try:
    import zmq
except ImportError as exc:  # pragma: no cover - exercised by Pi preflight
    raise SystemExit(
        "pyzmq is required; install it with: python -m pip install -r requirements-zmq.txt"
    ) from exc

from v2v_agent import (
    ARCHITECTURE_ID,
    MAX_MODEL_BYTES,
    SCHEMA_VERSION,
    atomic_json,
    load_torch_checkpoint,
    public_manifest,
    read_cache_index,
    restore_runtime_ownership,
    safe_component,
    sha256_file,
    state_signature,
    utc_now,
)
from zone_a import blend_models, evaluate_similarity


CSV_FIELDS = (
    "timestamp_utc",
    "event",
    "exchange_id",
    "experiment_id",
    "scenario",
    "trial",
    "transport",
    "sender_vehicle",
    "receiver_vehicle",
    "peer_ip",
    "model_id",
    "sha256",
    "model_bytes_transferred",
    "model_transfer_duration_seconds",
    "pipeline_duration_seconds",
    "cache_result",
    "context_score",
    "cache_path",
    "active_model_unchanged",
    "directions_completed",
    "error",
)

_log_lock = threading.Lock()
_cache_lock = threading.Lock()
_blend_lock = threading.Lock()
SUCCESSFUL_CACHE_EVENTS = {"zmq_model_received", "zmq_model_already_cached"}


def load_mesh_config(path: Path) -> dict[str, Any]:
    try:
        config = json.loads(path.expanduser().read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"configuration does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"configuration is not valid JSON: {exc}") from exc

    for section in ("vehicle", "peer", "zeromq"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"configuration is missing section {section!r}")
    for key in ("id", "city", "context", "active_model", "runtime_dir"):
        if not config["vehicle"].get(key):
            raise ValueError(f"configuration is missing vehicle.{key}")
    for key in ("id", "mesh_ip"):
        if not config["peer"].get(key):
            raise ValueError(f"configuration is missing peer.{key}")
    if config["peer"]["id"] == config["vehicle"]["id"]:
        raise ValueError("vehicle and peer IDs must be different")

    config["vehicle"]["active_model"] = str(
        Path(config["vehicle"]["active_model"]).expanduser()
    )
    config["vehicle"]["runtime_dir"] = str(
        Path(config["vehicle"]["runtime_dir"]).expanduser()
    )
    model_path = Path(config["vehicle"]["active_model"])
    load_torch_checkpoint(model_path)

    port = int(config["zeromq"].get("port", 8766))
    if not 1 <= port <= 65535:
        raise ValueError("zeromq.port must be between 1 and 65535")
    timeout = float(config["zeromq"].get("timeout_seconds", 30))
    if timeout <= 0:
        raise ValueError("zeromq.timeout_seconds must be positive")
    config["_config_path"] = str(path.resolve())
    return config


def shared_token(config: Mapping[str, Any]) -> str:
    settings = config["zeromq"]
    if not bool(settings.get("require_shared_token", False)):
        return ""
    variable = str(settings.get("token_environment", "V2V_SHARED_TOKEN"))
    token = os.environ.get(variable, "")
    if len(token) < 32:
        raise ValueError(
            f"set {variable} to the same secret of at least 32 characters on both Pis"
        )
    return token


def runtime_dir(config: Mapping[str, Any]) -> Path:
    return Path(config["vehicle"]["runtime_dir"])


def append_event(config: Mapping[str, Any], record: Mapping[str, Any]) -> None:
    """Append the same event to detailed JSONL and panel-readable CSV logs."""

    experiment = config.get("_experiment", {})
    enriched = {
        "timestamp_utc": record.get("timestamp_utc", utc_now()),
        "experiment_id": experiment.get("id"),
        "scenario": experiment.get("scenario"),
        "trial": experiment.get("trial"),
        "transport": "zeromq_tcp_over_80211s",
        **record,
    }
    destination = runtime_dir(config)
    destination.mkdir(parents=True, exist_ok=True)
    jsonl_path = destination / "zmq_mesh_events.jsonl"
    csv_path = destination / "zmq_model_sharing.csv"
    with _log_lock:
        with jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(enriched, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        needs_header = not csv_path.is_file() or csv_path.stat().st_size == 0
        with csv_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            if needs_header:
                writer.writeheader()
            row = {}
            for field in CSV_FIELDS:
                value = enriched.get(field, "")
                if isinstance(value, (list, dict)):
                    value = json.dumps(value, sort_keys=True)
                row[field] = value
            writer.writerow(row)
            handle.flush()
            os.fsync(handle.fileno())
    restore_runtime_ownership(config)


def endpoint_for_peer(config: Mapping[str, Any]) -> str:
    return "tcp://{}:{}".format(
        config["peer"]["mesh_ip"], int(config["zeromq"].get("port", 8766))
    )


def _request_frames(
    config: Mapping[str, Any], token: str, message: Mapping[str, Any]
) -> list[bytes]:
    timeout_ms = int(float(config["zeromq"].get("timeout_seconds", 30)) * 1000)
    socket = zmq.Context.instance().socket(zmq.REQ)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
    socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
    socket.connect(endpoint_for_peer(config))
    payload = {
        "source_id": config["vehicle"]["id"],
        "token": token,
        **message,
    }
    try:
        socket.send_json(payload)
        frames = socket.recv_multipart()
    except zmq.Again as exc:
        raise TimeoutError(
            f"ZeroMQ request to {endpoint_for_peer(config)} timed out"
        ) from exc
    finally:
        socket.close()
    if not frames:
        raise RuntimeError("peer returned an empty ZeroMQ response")
    header = json.loads(frames[0].decode("utf-8"))
    if not header.get("ok"):
        raise RuntimeError(str(header.get("error", "peer rejected request")))
    return frames


def _request_json(
    config: Mapping[str, Any], token: str, message: Mapping[str, Any]
) -> dict[str, Any]:
    return json.loads(_request_frames(config, token, message)[0].decode("utf-8"))


def _context_gate(
    config: Mapping[str, Any], manifest: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    local_manifest = public_manifest(config)
    zone = config.get("zone_a", {})
    if not bool(zone.get("enabled", False)):
        return local_manifest, None
    gate = evaluate_similarity(
        local_manifest,
        manifest,
        zone,
        str(
            config["vehicle"].get(
                "destination_city", config["vehicle"]["city"]
            )
        ),
    )
    return local_manifest, gate


def receive_peer_model(
    config: dict[str, Any], token: str, exchange_id: str
) -> dict[str, Any]:
    """Fetch, validate, and cache the configured peer's active checkpoint."""

    pipeline_started = time.perf_counter()
    active_path = Path(config["vehicle"]["active_model"])
    active_hash_before = sha256_file(active_path)
    peer = config["peer"]

    manifest_response = _request_json(
        config, token, {"type": "manifest", "exchange_id": exchange_id}
    )
    manifest = manifest_response.get("manifest")
    if not isinstance(manifest, dict):
        raise ValueError("peer response did not contain a manifest")
    metadata = manifest.get("metadata", {})
    if metadata.get("source_id") != peer["id"]:
        raise ValueError("peer manifest source_id does not match configured peer")
    if metadata.get("architecture") != ARCHITECTURE_ID:
        raise ValueError("peer model architecture is incompatible")
    expected_size = int(manifest["size_bytes"])
    expected_digest = str(manifest["sha256"])
    if expected_size <= 0 or expected_size > MAX_MODEL_BYTES:
        raise ValueError(f"peer model size is invalid: {expected_size}")

    local_manifest, gate = _context_gate(config, manifest)
    if gate is not None and not gate["accepted"]:
        result = {
            "timestamp_utc": utc_now(),
            "event": "zmq_context_gate_rejected",
            "exchange_id": exchange_id,
            "sender_vehicle": peer["id"],
            "receiver_vehicle": config["vehicle"]["id"],
            "peer_ip": peer["mesh_ip"],
            "model_id": manifest["model_id"],
            "sha256": expected_digest,
            "model_bytes_transferred": 0,
            "pipeline_duration_seconds": round(
                time.perf_counter() - pipeline_started, 6
            ),
            "cache_result": "rejected",
            "context_score": gate.get("score"),
            "active_model_unchanged": sha256_file(active_path) == active_hash_before,
        }
        append_event(config, result)
        return result

    destination_root = runtime_dir(config)
    with _cache_lock:
        index = read_cache_index(destination_root)
        existing = next(
            (
                entry
                for entry in index["entries"]
                if entry.get("sha256") == expected_digest
                and (destination_root / str(entry.get("checkpoint", ""))).is_file()
            ),
            None,
        )
    if existing:
        result = {
            "timestamp_utc": utc_now(),
            "event": "zmq_model_already_cached",
            "exchange_id": exchange_id,
            "sender_vehicle": peer["id"],
            "receiver_vehicle": config["vehicle"]["id"],
            "peer_ip": peer["mesh_ip"],
            "model_id": manifest["model_id"],
            "sha256": expected_digest,
            "model_bytes_transferred": 0,
            "model_transfer_duration_seconds": 0.0,
            "pipeline_duration_seconds": round(
                time.perf_counter() - pipeline_started, 6
            ),
            "cache_result": "verified_in_cache",
            "context_score": gate.get("score") if gate else "",
            "active_model_unchanged": sha256_file(active_path) == active_hash_before,
        }
        append_event(config, result)
        return result

    transfer_started = time.perf_counter()
    frames = _request_frames(
        config, token, {"type": "model", "exchange_id": exchange_id}
    )
    if len(frames) != 2:
        raise ValueError("peer model response must contain metadata and one model frame")
    response_header = json.loads(frames[0].decode("utf-8"))
    model_bytes = frames[1]
    transfer_duration = time.perf_counter() - transfer_started
    if response_header.get("sha256") != expected_digest:
        raise ValueError("model response SHA-256 differs from manifest")
    if len(model_bytes) != expected_size:
        raise ValueError(
            f"transfer size mismatch: expected {expected_size}, got {len(model_bytes)}"
        )

    models_dir = destination_root / "cache" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    destination = models_dir / f"{safe_component(manifest['model_id'])}.pth"
    with tempfile.NamedTemporaryFile(
        prefix=f".{destination.name}.",
        suffix=".part",
        dir=models_dir,
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
        temporary.write(model_bytes)
        temporary.flush()
        os.fsync(temporary.fileno())
    try:
        if not hmac.compare_digest(sha256_file(temporary_path), expected_digest):
            raise ValueError("downloaded model SHA-256 does not match manifest")
        local_checkpoint = load_torch_checkpoint(active_path)
        peer_checkpoint = load_torch_checkpoint(temporary_path)
        if state_signature(local_checkpoint) != state_signature(peer_checkpoint):
            raise ValueError("peer tensor names or shapes are incompatible")
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)

    cached_at = utc_now()
    cache_record = {
        "model_id": manifest["model_id"],
        "checkpoint": str(destination.relative_to(destination_root)),
        "sha256": expected_digest,
        "size_bytes": expected_size,
        "cached_at_utc": cached_at,
        "source_type": "zeromq_80211s_v2v",
        "shareable": True,
        "received_from": peer["id"],
        "metadata": metadata,
        "context_gate": gate,
    }
    with _cache_lock:
        index = read_cache_index(destination_root)
        entries = [
            entry
            for entry in index["entries"]
            if entry.get("model_id") != manifest["model_id"]
        ]
        entries.append(cache_record)
        atomic_json(
            destination_root / "cache" / "index.json",
            {
                "schema_version": SCHEMA_VERSION,
                "updated_at_utc": cached_at,
                "entries": entries,
            },
        )

    blend_record = None
    zone = config.get("zone_a", {})
    if gate is not None:
        with _blend_lock:
            blend_record = blend_models(
                active_path,
                destination,
                destination_root,
                local_manifest,
                manifest,
                gate,
                float(zone.get("blending_alpha", 0.7)),
            )
    active_unchanged = sha256_file(active_path) == active_hash_before
    result = {
        "timestamp_utc": cached_at,
        "event": "zmq_model_received",
        "exchange_id": exchange_id,
        "sender_vehicle": peer["id"],
        "receiver_vehicle": config["vehicle"]["id"],
        "peer_ip": peer["mesh_ip"],
        "model_id": manifest["model_id"],
        "sha256": expected_digest,
        "model_bytes_transferred": len(model_bytes),
        "model_transfer_duration_seconds": round(transfer_duration, 6),
        "pipeline_duration_seconds": round(
            time.perf_counter() - pipeline_started, 6
        ),
        "cache_result": "received_and_verified",
        "context_score": gate.get("score") if gate else "",
        "cache_path": str(destination),
        "blend": blend_record,
        "active_model_unchanged": active_unchanged,
    }
    append_event(config, result)
    if not active_unchanged:
        raise RuntimeError("active checkpoint changed during ZeroMQ transfer")
    return result


class ZmqModelServer:
    """Single-owner REP server; all ZeroMQ socket work stays in its thread."""

    def __init__(self, config: dict[str, Any], token: str) -> None:
        self.config = config
        self.token = token
        self.stop_event = threading.Event()
        self.ready = threading.Event()
        self.thread = threading.Thread(
            target=self._run, name="zmq-model-server", daemon=True
        )
        self.error: Exception | None = None

    @property
    def bind_endpoint(self) -> str:
        return "tcp://{}:{}".format(
            self.config["zeromq"].get("listen_host", "*"),
            int(self.config["zeromq"].get("port", 8766)),
        )

    def start(self) -> None:
        self.thread.start()
        if not self.ready.wait(5):
            raise RuntimeError("ZeroMQ server did not become ready")
        if self.error is not None:
            raise RuntimeError(f"ZeroMQ server failed: {self.error}")
        print(
            f"ZeroMQ model server listening on {self.bind_endpoint}", flush=True
        )

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=5)

    def _authorized(self, request: Mapping[str, Any]) -> bool:
        if request.get("source_id") != self.config["peer"]["id"]:
            return False
        if not bool(self.config["zeromq"].get("require_shared_token", False)):
            return True
        return hmac.compare_digest(str(request.get("token", "")), self.token)

    def _run(self) -> None:
        socket = zmq.Context.instance().socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, 0)
        try:
            socket.bind(self.bind_endpoint)
            poller = zmq.Poller()
            poller.register(socket, zmq.POLLIN)
            self.ready.set()
            while not self.stop_event.is_set():
                if socket not in dict(poller.poll(250)):
                    continue
                try:
                    request = socket.recv_json()
                    if not isinstance(request, dict) or not self._authorized(request):
                        socket.send_json({"ok": False, "error": "unauthorized peer"})
                        continue
                    self._handle(socket, request)
                except Exception as exc:
                    socket.send_json({"ok": False, "error": str(exc)})
        except Exception as exc:
            self.error = exc
            self.ready.set()
        finally:
            socket.close()

    def _handle(self, socket: Any, request: Mapping[str, Any]) -> None:
        request_type = request.get("type")
        exchange_id = safe_component(request.get("exchange_id", uuid.uuid4().hex))
        if request_type == "health":
            socket.send_json(
                {"ok": True, "vehicle": self.config["vehicle"]["id"]}
            )
            return
        if request_type == "manifest":
            socket.send_json({"ok": True, "manifest": public_manifest(self.config)})
            return
        if request_type == "model":
            manifest = public_manifest(self.config)
            model_path = Path(self.config["vehicle"]["active_model"])
            payload = model_path.read_bytes()
            socket.send_multipart(
                [
                    json.dumps(
                        {
                            "ok": True,
                            "sha256": manifest["sha256"],
                            "size_bytes": len(payload),
                        }
                    ).encode("utf-8"),
                    payload,
                ]
            )
            append_event(
                self.config,
                {
                    "event": "zmq_model_sent",
                    "exchange_id": exchange_id,
                    "sender_vehicle": self.config["vehicle"]["id"],
                    "receiver_vehicle": self.config["peer"]["id"],
                    "peer_ip": self.config["peer"]["mesh_ip"],
                    "model_id": manifest["model_id"],
                    "sha256": manifest["sha256"],
                    "model_bytes_transferred": len(payload),
                    "cache_result": "sent",
                    "active_model_unchanged": True,
                },
            )
            return
        if request_type == "reciprocal_exchange":
            if request.get("initiator_cache_event") not in SUCCESSFUL_CACHE_EVENTS:
                raise ValueError("initiator did not provide a completed cache direction")
            if request.get("initiator_active_model_unchanged") is not True:
                raise ValueError("initiator did not preserve its active checkpoint")
            result = receive_peer_model(self.config, self.token, exchange_id)
            if result.get("event") not in SUCCESSFUL_CACHE_EVENTS:
                raise RuntimeError("reciprocal cache direction did not complete")
            directions = [
                f"{self.config['vehicle']['id']}->{self.config['peer']['id']}",
                f"{self.config['peer']['id']}->{self.config['vehicle']['id']}",
            ]
            append_event(
                self.config,
                {
                    "event": "zmq_bilateral_model_exchange_completed",
                    "exchange_id": exchange_id,
                    "sender_vehicle": self.config["peer"]["id"],
                    "receiver_vehicle": self.config["vehicle"]["id"],
                    "peer_ip": self.config["peer"]["mesh_ip"],
                    "cache_result": "bilateral_completed",
                    "directions_completed": directions,
                    "active_model_unchanged": True,
                },
            )
            socket.send_json(
                {
                    "ok": True,
                    "status": "completed",
                    "exchange_id": exchange_id,
                    "peer_cache_result": result,
                }
            )
            return
        socket.send_json({"ok": False, "error": "unknown request type"})


def bilateral_exchange(
    config: dict[str, Any], token: str
) -> dict[str, Any]:
    """Verify both cache directions before reporting bilateral completion."""

    exchange_id = uuid.uuid4().hex
    local_result = receive_peer_model(config, token, exchange_id)
    peer_response = _request_json(
        config,
        token,
        {
            "type": "reciprocal_exchange",
            "exchange_id": exchange_id,
            "initiator_cache_event": local_result.get("event"),
            "initiator_active_model_unchanged": local_result.get(
                "active_model_unchanged"
            ),
        },
    )
    peer_result = peer_response.get("peer_cache_result")
    if peer_response.get("exchange_id") != exchange_id or not isinstance(
        peer_result, dict
    ):
        raise RuntimeError("peer did not return a verified reciprocal cache result")
    if local_result.get("event") not in SUCCESSFUL_CACHE_EVENTS:
        raise RuntimeError(f"local cache direction did not complete: {local_result}")
    if peer_result.get("event") not in SUCCESSFUL_CACHE_EVENTS:
        raise RuntimeError(f"peer cache direction did not complete: {peer_result}")
    active_unchanged = bool(
        local_result.get("active_model_unchanged")
        and peer_result.get("active_model_unchanged")
    )
    record = {
        "timestamp_utc": utc_now(),
        "event": "zmq_bilateral_model_exchange_completed",
        "exchange_id": exchange_id,
        "sender_vehicle": config["vehicle"]["id"],
        "receiver_vehicle": config["peer"]["id"],
        "peer_ip": config["peer"]["mesh_ip"],
        "cache_result": "bilateral_completed",
        "directions_completed": [
            f"{config['peer']['id']}->{config['vehicle']['id']}",
            f"{config['vehicle']['id']}->{config['peer']['id']}",
        ],
        "active_model_unchanged": active_unchanged,
    }
    append_event(config, record)
    if not active_unchanged:
        raise RuntimeError("one or both active checkpoints changed")
    return {
        **record,
        "local_cache_result": local_result,
        "peer_cache_result": peer_result,
    }


def print_status(config: dict[str, Any]) -> int:
    destination = runtime_dir(config)
    report = {
        "vehicle": config["vehicle"]["id"],
        "peer": config["peer"],
        "transport": "zeromq_tcp_over_80211s",
        "active_model": config["vehicle"]["active_model"],
        "active_manifest": public_manifest(config),
        "cached_models": read_cache_index(destination)["entries"],
        "event_log": str(destination / "zmq_mesh_events.jsonl"),
        "csv_log": str(destination / "zmq_model_sharing.csv"),
    }
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment-id", default="zone-a-two-pi-zmq")
    parser.add_argument("--scenario", default="normal-vs-monsoon-80211s")
    parser.add_argument("--trial", type=int, default=1)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--serve-only", action="store_true")
    mode.add_argument("--exchange-now", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--self-test", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.trial < 1:
        print("ERROR: --trial must be positive", file=sys.stderr)
        return 2
    try:
        config = load_mesh_config(args.config)
        token = shared_token(config)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    config["_experiment"] = {
        "id": args.experiment_id,
        "scenario": args.scenario,
        "trial": args.trial,
    }
    if args.self_test:
        print(
            json.dumps(
                {
                    "status": "ready",
                    "vehicle": config["vehicle"]["id"],
                    "peer": config["peer"]["id"],
                    "listen_endpoint": "tcp://{}:{}".format(
                        config["zeromq"].get("listen_host", "*"),
                        config["zeromq"].get("port", 8766),
                    ),
                    "peer_endpoint": endpoint_for_peer(config),
                    "manifest": public_manifest(config),
                },
                indent=2,
            )
        )
        return 0
    if args.status:
        return print_status(config)

    server = ZmqModelServer(config, token)
    try:
        server.start()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    try:
        if args.exchange_now:
            active_hash_before = sha256_file(Path(config["vehicle"]["active_model"]))
            try:
                result = bilateral_exchange(config, token)
            except Exception as exc:
                append_event(
                    config,
                    {
                        "event": "zmq_bilateral_model_exchange_failed",
                        "sender_vehicle": config["vehicle"]["id"],
                        "receiver_vehicle": config["peer"]["id"],
                        "peer_ip": config["peer"]["mesh_ip"],
                        "cache_result": "failed",
                        "active_model_unchanged": sha256_file(
                            Path(config["vehicle"]["active_model"])
                        )
                        == active_hash_before,
                        "error": str(exc),
                    },
                )
                print(f"Bilateral ZeroMQ exchange failed: {exc}", file=sys.stderr)
                return 1
            print(
                "BILATERAL SHARING COMPLETED: "
                + " | ".join(result["directions_completed"]),
                flush=True,
            )
            print(json.dumps(result, indent=2))
            return 0

        stop_event = threading.Event()

        def request_stop(_signum: int, _frame: object) -> None:
            stop_event.set()

        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
        print(
            f"{config['vehicle']['id']} is ready for a bilateral ZeroMQ exchange. "
            "Press Ctrl+C after completion.",
            flush=True,
        )
        while not stop_event.wait(1):
            pass
        return 0
    finally:
        server.stop()


if __name__ == "__main__":
    raise SystemExit(main())
