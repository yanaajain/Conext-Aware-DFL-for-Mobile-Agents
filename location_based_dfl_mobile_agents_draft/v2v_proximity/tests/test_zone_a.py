from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zone_a import blend_models, evaluate_similarity, sha256_file  # noqa: E402
from v2v_agent import ModelServer, download_peer_model  # noqa: E402
from v2v_agent import ProximityMonitor, notify_peer_proximity_state  # noqa: E402


def manifest(source: str, context: str, digest: str) -> dict:
    return {
        "model_id": f"{source}_City_A_{context}_{digest[:12]}",
        "sha256": digest,
        "metadata": {
            "source_id": source,
            "architecture": "small_mnist_cnn_v1",
            "city": "City_A",
            "context": context,
        },
    }


def test_city_a_normal_and_monsoon_pass_similarity_gate() -> None:
    settings = {
        "city": "City_A",
        "minimum_context_similarity": 0.55,
        "model_age_rounds": 0,
        "max_model_age_rounds": 8,
    }
    gate = evaluate_similarity(
        manifest("NORMAL_V1", "normal_traffic", "a" * 64),
        manifest("CAR2", "monsoon", "b" * 64),
        settings,
        "City_A",
    )
    assert gate["accepted"] is True
    assert gate["same_zone"] is True
    assert gate["score"] == 0.76


def test_blend_is_separate_and_uses_70_percent_local(tmp_path: Path) -> None:
    local_path = tmp_path / "local.pt"
    peer_path = tmp_path / "peer.pt"
    torch.save(
        {
            "architecture": "small_mnist_cnn_v1",
            "model_state_dict": {"layer.weight": torch.zeros(2, 2)},
        },
        local_path,
    )
    torch.save(
        {
            "architecture": "small_mnist_cnn_v1",
            "model_state_dict": {"layer.weight": torch.ones(2, 2)},
        },
        peer_path,
    )
    original_local_hash = sha256_file(local_path)
    local_manifest = manifest("NORMAL_V1", "normal_traffic", original_local_hash)
    peer_manifest = manifest("CAR2", "monsoon", sha256_file(peer_path))
    gate = evaluate_similarity(local_manifest, peer_manifest, {"city": "City_A"}, "City_A")

    record = blend_models(
        local_path,
        peer_path,
        tmp_path / "runtime",
        local_manifest,
        peer_manifest,
        gate,
        0.7,
    )

    output = tmp_path / "runtime" / record["checkpoint"]
    blended = torch.load(output, map_location="cpu", weights_only=True)
    assert torch.allclose(
        blended["model_state_dict"]["layer.weight"],
        torch.full((2, 2), 0.3),
    )
    assert sha256_file(local_path) == original_local_hash
    assert record["active_model_unchanged"] is True
    index = json.loads((tmp_path / "runtime" / "blended" / "index.json").read_text())
    assert index["entries"][0]["blend_id"] == record["blend_id"]


def test_tokenless_city_a_transfer_caches_blends_and_logs(tmp_path: Path) -> None:
    local_path = tmp_path / "normal.pt"
    peer_path = tmp_path / "monsoon.pt"
    torch.save(
        {
            "architecture": "small_mnist_cnn_v1",
            "source_id": "NORMAL_V1",
            "city": "Hyderabad",
            "context": "normal_traffic",
            "model_state_dict": {"layer.weight": torch.zeros(2, 2)},
        },
        local_path,
    )
    torch.save(
        {
            "architecture": "small_mnist_cnn_v1",
            "source_id": "CAR2",
            "city": "Chennai",
            "context": "monsoon",
            "model_state_dict": {"layer.weight": torch.ones(2, 2)},
        },
        peer_path,
    )
    original_local_hash = sha256_file(local_path)
    zone = {
        "enabled": True,
        "city": "City_A",
        "minimum_context_similarity": 0.55,
        "blending_alpha": 0.7,
    }
    server_config = {
        "vehicle": {
            "id": "CAR2",
            "city": "City_A",
            "destination_city": "City_A",
            "context": "monsoon",
            "active_model": str(peer_path),
        },
        "peer": {"id": "NORMAL_V1", "tailscale_ip": "127.0.0.1"},
        "transfer": {"require_shared_token": False},
        "zone_a": zone,
    }
    server = ModelServer(("127.0.0.1", 0), server_config, "")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    runtime = tmp_path / "runtime"
    client_config = {
        "vehicle": {
            "id": "NORMAL_V1",
            "city": "City_A",
            "destination_city": "City_A",
            "context": "normal_traffic",
            "active_model": str(local_path),
            "runtime_dir": str(runtime),
        },
        "peer": {
            "id": "CAR2",
            "tailscale_ip": "127.0.0.1",
            "ble_address": "00:11:22:33:44:55",
        },
        "transfer": {
            "port": server.server_port,
            "timeout_seconds": 5,
            "require_shared_token": False,
        },
        "zone_a": zone,
    }
    try:
        result = download_peer_model(client_config, "", -50)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert result["event"] == "model_received"
    assert result["context_gate"]["accepted"] is True
    assert result["context_gate"]["score"] == 0.76
    assert result["model_bytes_transferred"] == peer_path.stat().st_size
    assert result["model_transfer_duration_seconds"] >= 0
    assert result["pipeline_duration_seconds"] >= result["model_transfer_duration_seconds"]
    assert Path(result["cache_path"]).is_file()
    assert (runtime / result["blend"]["checkpoint"]).is_file()
    assert (runtime / "zone_a_simulation.jsonl").is_file()
    assert result["active_model_unchanged"] is True
    assert sha256_file(local_path) == original_local_hash


def test_rolling_median_logs_enter_and_exit(tmp_path: Path) -> None:
    config = {
        "vehicle": {"id": "NORMAL_V1", "runtime_dir": str(tmp_path / "runtime")},
        "peer": {"id": "CAR2", "ble_address": "00:11:22:33:44:55"},
        "bluetooth": {
            "rssi_threshold_dbm": -68,
            "enter_threshold_dbm": -68,
            "exit_threshold_dbm": -76,
            "rolling_window_samples": 3,
            "exit_hold_seconds": 0,
            "exit_required_medians": 1,
            "signal_timeout_seconds": 0,
            "required_hits": 1,
            "hit_window_seconds": 10,
            "minimum_hit_interval_seconds": 0,
            "cooldown_seconds": 15,
        },
        "zone_a": {"enabled": True, "simulation_id": "test-zone-a"},
    }
    monitor = ProximityMonitor(config, token="", scan_only=True)
    device = type("Device", (), {"address": "00:11:22:33:44:55"})()
    for rssi in (-60, -62, -64, -90, -91):
        advertisement = type("Advertisement", (), {"rssi": rssi})()
        monitor.detection_callback(device, advertisement)

    assert monitor.proximity_state == "OUT_OF_RANGE"
    records = [
        json.loads(line)
        for line in (tmp_path / "runtime" / "zone_a_simulation.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [record["event"] for record in records] == [
        "proximity_entered",
        "proximity_exited",
    ]
    assert records[-1]["sharing_enabled"] is False
    assert records[-1]["cached_model_retained"] is True


def test_passive_peer_logs_proximity_exit_notification(tmp_path: Path) -> None:
    peer_runtime = tmp_path / "peer-runtime"
    server_config = {
        "vehicle": {"id": "CAR2", "runtime_dir": str(peer_runtime)},
        "peer": {"id": "NORMAL_V1", "tailscale_ip": "127.0.0.1"},
        "transfer": {"require_shared_token": False},
        "zone_a": {"enabled": True, "simulation_id": "test-zone-a"},
    }
    server = ModelServer(("127.0.0.1", 0), server_config, "")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    notifier_config = {
        "vehicle": {"id": "NORMAL_V1"},
        "peer": {"tailscale_ip": "127.0.0.1"},
        "transfer": {
            "port": server.server_port,
            "timeout_seconds": 5,
            "require_shared_token": False,
        },
    }
    try:
        result = notify_peer_proximity_state(
            notifier_config,
            "",
            "proximity_exited",
            -84,
            -82.0,
            "median_below_exit_threshold",
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert result == {"status": "accepted"}
    record = json.loads(
        (peer_runtime / "zone_a_simulation.jsonl").read_text().splitlines()[-1]
    )
    assert record["event"] == "proximity_exited"
    assert record["sharing_enabled"] is False
    assert record["cached_model_retained"] is True


def test_session_baseline_requires_approach_and_retreat_evidence(tmp_path: Path) -> None:
    config = {
        "vehicle": {"id": "NORMAL_V1", "runtime_dir": str(tmp_path / "runtime")},
        "peer": {"id": "CAR2", "ble_address": "00:11:22:33:44:55"},
        "bluetooth": {
            "rssi_threshold_dbm": -84,
            "enter_threshold_dbm": -84,
            "exit_threshold_dbm": -87,
            "rolling_window_samples": 3,
            "baseline_calibration_medians": 3,
            "approach_delta_db": 8,
            "separation_drop_db": 8,
            "exit_hold_seconds": 0,
            "exit_required_medians": 2,
            "signal_timeout_seconds": 0,
            "required_hits": 2,
            "hit_window_seconds": 12,
            "minimum_hit_interval_seconds": 0,
            "cooldown_seconds": 15,
        },
        "zone_a": {"enabled": True, "simulation_id": "test-zone-a"},
    }
    monitor = ProximityMonitor(config, token="", scan_only=True)
    device = type("Device", (), {"address": "00:11:22:33:44:55"})()

    def observe(rssi: int) -> None:
        advertisement = type("Advertisement", (), {"rssi": rssi})()
        monitor.detection_callback(device, advertisement)

    for value in (-88, -89, -87, -88, -89):
        observe(value)
    assert monitor.far_baseline_rssi == -88.0
    assert monitor._effective_enter_threshold() == -80.0
    assert monitor.proximity_state == "OUT_OF_RANGE"

    for value in (-74, -73, -72):
        observe(value)
    assert monitor.proximity_state == "IN_RANGE"
    assert monitor.peak_in_range_rssi == -73.0
    assert monitor._effective_exit_threshold() == -81.0

    for value in (-89, -90, -88):
        observe(value)
    assert monitor.proximity_state == "OUT_OF_RANGE"
