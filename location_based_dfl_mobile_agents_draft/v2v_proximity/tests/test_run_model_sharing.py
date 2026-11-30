import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_model_sharing as launcher


def test_resolve_config_uses_selected_vehicle(tmp_path: Path) -> None:
    expected = (tmp_path / "configs" / "car2.json").resolve()
    assert launcher.resolve_config(tmp_path, "car2", None) == expected


def test_build_agent_command_maps_each_mode(tmp_path: Path) -> None:
    command = launcher.build_agent_command(
        "python", tmp_path / "v2v_agent.py", tmp_path / "car1.json", "exchange-now"
    )
    assert command[-1] == "--exchange-now"
    assert command[:2] == ["python", "-u"]


def test_build_agent_command_carries_experiment_metadata(tmp_path: Path) -> None:
    command = launcher.build_agent_command(
        "python",
        tmp_path / "v2v_agent.py",
        tmp_path / "car1.json",
        "live",
        "zone-a-demo",
        "non-iid",
        3,
    )
    assert command[-6:] == [
        "--experiment-id",
        "zone-a-demo",
        "--scenario",
        "non-iid",
        "--trial",
        "3",
    ]


def test_sha256_file_is_repeatable(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"checkpoint data")
    assert launcher.sha256_file(checkpoint) == launcher.sha256_file(checkpoint)
    assert len(launcher.sha256_file(checkpoint)) == 64


def test_jsonl_delta_and_exchange_summary(tmp_path: Path) -> None:
    event_log = tmp_path / "zone_a_simulation.jsonl"
    event_log.write_text(json.dumps({"event": "old"}) + "\n", encoding="utf-8")
    offset = launcher.jsonl_offset(event_log)
    new_records = [
        {
            "event": "model_received",
            "model_bytes_transferred": 4096,
            "model_transfer_duration_seconds": 0.2,
            "pipeline_duration_seconds": 0.3,
            "context_gate": {"accepted": True, "score": 0.76},
        },
        {
            "event": "model_already_cached",
            "model_bytes_transferred": 0,
            "pipeline_duration_seconds": 0.04,
            "context_gate": {"accepted": True, "score": 0.76},
        },
    ]
    with event_log.open("a", encoding="utf-8") as handle:
        for record in new_records:
            handle.write(json.dumps(record) + "\n")

    measured = launcher.summarize_exchange_events(
        launcher.read_jsonl_since(event_log, offset)
    )
    assert measured["exchange_attempt_count"] == 2
    assert measured["cache_misses"] == 1
    assert measured["cache_hits"] == 1
    assert measured["total_model_bytes_transferred"] == 4096
    assert measured["exchange_attempts"][1]["cache_hit"] is True


def test_preflight_only_with_fake_agent(tmp_path: Path, capsys) -> None:
    model = tmp_path / "model.pt"
    model.write_bytes(b"checkpoint")
    runtime = tmp_path / "runtime"
    agent = tmp_path / "fake_agent.py"
    agent.write_text(
        "import json\nprint(json.dumps({'status': 'ready'}))\n",
        encoding="utf-8",
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "vehicle": {
                    "id": "TEST_CAR",
                    "active_model": str(model),
                    "runtime_dir": str(runtime),
                },
                "peer": {"id": "PEER", "tailscale_ip": "100.64.0.2"},
            }
        ),
        encoding="utf-8",
    )

    result = launcher.main(
        [
            "--config",
            str(config),
            "--agent",
            str(agent),
            "--mode",
            "self-test",
            "--preflight-only",
        ]
    )

    assert result == 0
    assert "Preflight passed" in capsys.readouterr().out


def test_missing_active_model_stops_before_launch(tmp_path: Path) -> None:
    agent = tmp_path / "fake_agent.py"
    agent.write_text("print('ready')\n", encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "vehicle": {
                    "id": "TEST_CAR",
                    "active_model": str(tmp_path / "missing.pt"),
                    "runtime_dir": str(tmp_path / "runtime"),
                },
                "peer": {"id": "PEER", "tailscale_ip": "100.64.0.2"},
            }
        ),
        encoding="utf-8",
    )

    assert (
        launcher.main(
            [
                "--config",
                str(config),
                "--agent",
                str(agent),
                "--mode",
                "self-test",
                "--preflight-only",
            ]
        )
        == 2
    )
