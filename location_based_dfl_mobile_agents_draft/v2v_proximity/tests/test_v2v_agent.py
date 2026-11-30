from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v2v_agent import (  # noqa: E402
    ARCHITECTURE_ID,
    ModelServer,
    atomic_json,
    download_peer_model,
    exchange_models_both_ways,
    load_torch_checkpoint,
    notify_peer_encounter,
    safe_component,
    sha256_file,
    state_signature,
)


def checkpoint(path: Path, source_id: str) -> None:
    torch.save(
        {
            "architecture": ARCHITECTURE_ID,
            "source_id": source_id,
            "model_state_dict": {
                "layer.weight": torch.zeros(2, 3),
                "layer.bias": torch.zeros(2),
            },
        },
        path,
    )


def test_checkpoint_signature_and_hash(tmp_path: Path) -> None:
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    checkpoint(first, "CAR1")
    checkpoint(second, "CAR2")
    first_payload = load_torch_checkpoint(first)
    second_payload = load_torch_checkpoint(second)
    assert state_signature(first_payload) == state_signature(second_payload)
    assert len(sha256_file(first)) == 64


def test_atomic_json_and_safe_component(tmp_path: Path) -> None:
    path = tmp_path / "cache" / "index.json"
    atomic_json(path, {"entries": [{"model_id": "car2"}]})
    assert json.loads(path.read_text())["entries"][0]["model_id"] == "car2"
    assert safe_component("CAR 2/Chennai") == "CAR_2_Chennai"


def test_authenticated_transfer_preserves_active_model(tmp_path: Path) -> None:
    car1_model = tmp_path / "car1.pt"
    car2_model = tmp_path / "car2.pt"
    checkpoint(car1_model, "CAR1")
    checkpoint(car2_model, "CAR2")
    token = "a" * 32
    server_config = {
        "vehicle": {
            "id": "CAR2",
            "city": "Chennai",
            "context": "monsoon",
            "active_model": str(car2_model),
        },
        "peer": {"tailscale_ip": "127.0.0.1"},
    }
    server = ModelServer(("127.0.0.1", 0), server_config, token)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client_config = {
        "vehicle": {
            "id": "CAR1",
            "active_model": str(car1_model),
            "runtime_dir": str(tmp_path / "runtime"),
        },
        "peer": {
            "id": "CAR2",
            "tailscale_ip": "127.0.0.1",
            "ble_address": "00:11:22:33:44:55",
        },
        "transfer": {"port": server.server_port, "timeout_seconds": 5},
    }
    original_active_hash = sha256_file(car1_model)
    try:
        result = download_peer_model(client_config, token, rssi=-55)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert result["event"] == "model_received"
    assert result["active_model_unchanged"] is True
    assert sha256_file(car1_model) == original_active_hash
    cache_path = Path(result["cache_path"])
    assert cache_path.is_file()
    assert sha256_file(cache_path) == sha256_file(car2_model)


def test_encounter_notice_triggers_reciprocal_download(tmp_path: Path) -> None:
    car1_model = tmp_path / "car1.pt"
    car2_model = tmp_path / "car2.pt"
    checkpoint(car1_model, "CAR1")
    checkpoint(car2_model, "CAR2")
    token = "b" * 32

    car1_server_config = {
        "vehicle": {
            "id": "CAR1",
            "city": "Hyderabad",
            "context": "normal",
            "active_model": str(car1_model),
        },
        "peer": {"tailscale_ip": "127.0.0.1"},
    }
    car1_server = ModelServer(("127.0.0.1", 0), car1_server_config, token)
    car1_thread = threading.Thread(target=car1_server.serve_forever, daemon=True)
    car1_thread.start()

    car2_runtime = tmp_path / "car2-runtime"
    car2_server_config = {
        "vehicle": {
            "id": "CAR2",
            "city": "Chennai",
            "context": "monsoon",
            "active_model": str(car2_model),
            "runtime_dir": str(car2_runtime),
        },
        "peer": {
            "id": "CAR1",
            "tailscale_ip": "127.0.0.1",
            "ble_address": "00:11:22:33:44:66",
        },
        "transfer": {
            "port": car1_server.server_port,
            "timeout_seconds": 5,
        },
    }
    car2_server = ModelServer(("127.0.0.1", 0), car2_server_config, token)
    car2_thread = threading.Thread(target=car2_server.serve_forever, daemon=True)
    car2_thread.start()
    notifier_config = {
        "vehicle": {"id": "CAR1"},
        "peer": {"tailscale_ip": "127.0.0.1"},
        "transfer": {
            "port": car2_server.server_port,
            "timeout_seconds": 5,
        },
    }

    try:
        response = notify_peer_encounter(
            notifier_config, token, -64, "exchange-test-1"
        )
        assert response["status"] == "completed"
        assert response["exchange_id"] == "exchange-test-1"
        assert response["peer_cache_result"]["event"] == "model_received"
        index_path = car2_runtime / "cache" / "index.json"
        deadline = time.monotonic() + 3
        while not index_path.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert index_path.is_file()
        index = json.loads(index_path.read_text())
        assert index["entries"][0]["metadata"]["source_id"] == "CAR1"
        assert index["entries"][0]["source_type"] == "v2v"
    finally:
        car2_server.shutdown()
        car2_server.server_close()
        car2_thread.join(timeout=2)
        car1_server.shutdown()
        car1_server.server_close()
        car1_thread.join(timeout=2)


def test_bilateral_exchange_waits_for_both_caches(tmp_path: Path) -> None:
    car1_model = tmp_path / "car1.pt"
    car2_model = tmp_path / "car2.pt"
    checkpoint(car1_model, "CAR1")
    checkpoint(car2_model, "CAR2")
    token = "c" * 32
    car1_runtime = tmp_path / "car1-runtime"
    car2_runtime = tmp_path / "car2-runtime"
    car1_config = {
        "vehicle": {
            "id": "CAR1",
            "city": "City_A",
            "context": "normal",
            "active_model": str(car1_model),
            "runtime_dir": str(car1_runtime),
        },
        "peer": {
            "id": "CAR2",
            "tailscale_ip": "127.0.0.1",
            "ble_address": "00:11:22:33:44:55",
        },
        "transfer": {"timeout_seconds": 5},
    }
    car2_config = {
        "vehicle": {
            "id": "CAR2",
            "city": "City_A",
            "context": "monsoon",
            "active_model": str(car2_model),
            "runtime_dir": str(car2_runtime),
        },
        "peer": {
            "id": "CAR1",
            "tailscale_ip": "127.0.0.1",
            "ble_address": "00:11:22:33:44:66",
        },
        "transfer": {"timeout_seconds": 5},
    }
    car1_server = ModelServer(("127.0.0.1", 0), car1_config, token)
    car2_server = ModelServer(("127.0.0.1", 0), car2_config, token)
    car1_config["transfer"]["port"] = car2_server.server_port
    car2_config["transfer"]["port"] = car1_server.server_port
    threads = [
        threading.Thread(target=car1_server.serve_forever, daemon=True),
        threading.Thread(target=car2_server.serve_forever, daemon=True),
    ]
    for thread in threads:
        thread.start()

    try:
        result = asyncio.run(exchange_models_both_ways(car1_config, token, -60))
    finally:
        car2_server.shutdown()
        car2_server.server_close()
        car1_server.shutdown()
        car1_server.server_close()
        for thread in threads:
            thread.join(timeout=2)

    assert result["event"] == "bilateral_model_exchange_completed"
    assert result["directions_completed"] == ["CAR2->CAR1", "CAR1->CAR2"]
    assert result["local_cache_result"]["event"] == "model_received"
    assert result["peer_cache_result"]["event"] == "model_received"
    assert json.loads((car1_runtime / "cache" / "index.json").read_text())["entries"]
    assert json.loads((car2_runtime / "cache" / "index.json").read_text())["entries"]
