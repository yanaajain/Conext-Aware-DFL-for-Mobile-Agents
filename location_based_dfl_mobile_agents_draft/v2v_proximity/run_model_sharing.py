#!/usr/bin/env python3
"""Preflight, launch, and log a Raspberry Pi V2V model-sharing run.

Run this script with the same virtual-environment Python used for
``v2v_agent.py``.  It deliberately does not alter or activate a checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO


MODE_FLAGS = {
    "live": [],
    "exchange-now": ["--exchange-now"],
    "serve-only": ["--serve-only"],
    "status": ["--status"],
    "self-test": ["--self-test"],
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_config(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"configuration file does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"configuration is not valid JSON: {path}: {exc}") from exc

    for key_path in (
        ("vehicle", "id"),
        ("vehicle", "active_model"),
        ("vehicle", "runtime_dir"),
        ("peer", "id"),
        ("peer", "tailscale_ip"),
    ):
        value: Any = payload
        try:
            for key in key_path:
                value = value[key]
        except (KeyError, TypeError) as exc:
            dotted = ".".join(key_path)
            raise ValueError(f"configuration is missing {dotted}: {path}") from exc
    return payload


def resolve_config(script_dir: Path, vehicle: str | None, config: Path | None) -> Path:
    if config is not None:
        return config.expanduser().resolve()
    if vehicle is None:
        raise ValueError("choose --vehicle car1/car2, or provide --config PATH")
    return (script_dir / "configs" / f"{vehicle}.json").resolve()


def build_agent_command(
    python_executable: str,
    agent_path: Path,
    config_path: Path,
    mode: str,
    experiment_id: str | None = None,
    scenario: str = "zone_a_normal_monsoon",
    trial: int = 1,
) -> list[str]:
    command = [
        python_executable,
        "-u",
        str(agent_path),
        "--config",
        str(config_path),
    ]
    if experiment_id:
        command.extend(("--experiment-id", experiment_id))
    command.extend(("--scenario", scenario, "--trial", str(trial)))
    command.extend(MODE_FLAGS[mode])
    return command


def emit(message: str, log_handle: TextIO | None = None) -> None:
    print(message, flush=True)
    if log_handle is not None:
        log_handle.write(message + "\n")
        log_handle.flush()


def run_checked(command: list[str], timeout: float = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def tailscale_preflight(peer_ip: str) -> tuple[bool, str]:
    executable = shutil.which("tailscale")
    if executable is None:
        return False, "tailscale command was not found"
    try:
        result = run_checked([executable, "ping", "--c", "1", peer_ip], timeout=15)
    except subprocess.TimeoutExpired:
        return False, f"Tailscale ping to {peer_ip} timed out"
    output = (result.stdout + "\n" + result.stderr).strip()
    if result.returncode != 0:
        return False, f"Tailscale cannot reach {peer_ip}: {output or 'no diagnostic output'}"
    return True, f"Tailscale reached peer {peer_ip}"


def bluetooth_preflight() -> tuple[bool, str]:
    if not sys.platform.startswith("linux"):
        return False, "live proximity mode requires Linux/BlueZ on a Raspberry Pi"
    adapters = sorted(Path("/sys/class/bluetooth").glob("hci*"))
    if not adapters:
        return False, "no Bluetooth adapter was found under /sys/class/bluetooth"
    if importlib.util.find_spec("dbus_next") is None:
        return False, "Python package dbus-next is missing; install v2v_proximity/requirements.txt"
    return True, "Bluetooth adapter and dbus-next are available"


def run_preflight(
    *,
    command: list[str],
    active_model: Path,
    peer_ip: str,
    mode: str,
    skip_tailscale_ping: bool,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    if not active_model.is_file():
        checks.append(
            {"name": "active_model", "ok": False, "detail": f"missing: {active_model}"}
        )
    else:
        checks.append(
            {
                "name": "active_model",
                "ok": True,
                "detail": f"found {active_model} ({active_model.stat().st_size} bytes)",
            }
        )

    self_test = command[:5] + ["--self-test"]
    try:
        result = run_checked(self_test)
        detail = (result.stdout if result.returncode == 0 else result.stderr or result.stdout).strip()
        checks.append({"name": "agent_self_test", "ok": result.returncode == 0, "detail": detail})
    except subprocess.TimeoutExpired:
        checks.append({"name": "agent_self_test", "ok": False, "detail": "timed out"})

    if mode == "live":
        ok, detail = bluetooth_preflight()
        checks.append({"name": "bluetooth", "ok": ok, "detail": detail})

    if mode in {"live", "exchange-now"}:
        if skip_tailscale_ping:
            checks.append(
                {"name": "tailscale_peer", "ok": True, "detail": "skipped by request"}
            )
        else:
            ok, detail = tailscale_preflight(peer_ip)
            checks.append({"name": "tailscale_peer", "ok": ok, "detail": detail})

    return checks


def stream_agent(command: list[str], log_handle: TextIO) -> int:
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    try:
        assert process.stdout is not None
        for line in process.stdout:
            emit(line.rstrip("\n"), log_handle)
        return process.wait()
    except KeyboardInterrupt:
        emit("[launcher] Ctrl+C received; stopping the V2V agent cleanly...", log_handle)
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        try:
            return process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            emit("[launcher] Agent did not stop in 15 seconds; terminating it.", log_handle)
            process.terminate()
            return process.wait(timeout=10)


def write_summary(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def jsonl_offset(path: Path) -> int:
    """Return a stable byte offset for records appended during this run."""

    return path.stat().st_size if path.is_file() else 0


def read_jsonl_since(path: Path, offset: int) -> list[dict[str, Any]]:
    """Read complete JSON objects appended after *offset*."""

    if not path.is_file():
        return []
    if path.stat().st_size < offset:
        offset = 0
    records: list[dict[str, Any]] = []
    with path.open("rb") as handle:
        handle.seek(offset)
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                value = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"invalid JSONL record {line_number} after offset {offset} in {path}"
                ) from exc
            if isinstance(value, dict):
                records.append(value)
    return records


def summarize_exchange_events(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Produce graph-ready sharing/cache measurements from one launcher run."""

    attempt_names = {
        "model_received",
        "model_already_cached",
        "zone_a_context_gate_rejected",
    }
    attempts: list[dict[str, Any]] = []
    for record in records:
        event = str(record.get("event", ""))
        if event not in attempt_names:
            continue
        gate = record.get("context_gate") or {}
        attempts.append(
            {
                "attempt": len(attempts) + 1,
                "timestamp_utc": record.get("timestamp_utc"),
                "event": event,
                "cache_hit": event == "model_already_cached",
                "accepted": bool(gate.get("accepted", event != "zone_a_context_gate_rejected")),
                "context_score": gate.get("score"),
                "model_bytes_transferred": int(record.get("model_bytes_transferred", 0)),
                "model_transfer_duration_seconds": float(
                    record.get("model_transfer_duration_seconds", 0.0)
                ),
                "pipeline_duration_seconds": float(
                    record.get("pipeline_duration_seconds", 0.0)
                ),
                "rssi_dbm": record.get("rssi_dbm"),
            }
        )

    durations = [item["pipeline_duration_seconds"] for item in attempts]
    bilateral = [
        record
        for record in records
        if record.get("event") == "bilateral_model_exchange_completed"
    ]
    return {
        "event_count": len(records),
        "exchange_attempt_count": len(attempts),
        "cache_misses": sum(item["event"] == "model_received" for item in attempts),
        "cache_hits": sum(item["cache_hit"] for item in attempts),
        "context_rejections": sum(
            item["event"] == "zone_a_context_gate_rejected" for item in attempts
        ),
        "failures": sum("failed" in str(record.get("event", "")) for record in records),
        "bilateral_completion_count": len(bilateral),
        "bilateral_exchange_ids": [
            record.get("exchange_id") for record in bilateral
        ],
        "total_model_bytes_transferred": sum(
            item["model_bytes_transferred"] for item in attempts
        ),
        "mean_pipeline_duration_seconds": (
            sum(durations) / len(durations) if durations else None
        ),
        "exchange_attempts": attempts,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vehicle", choices=("car1", "car2"), help="use the bundled Pi config")
    parser.add_argument("--config", type=Path, help="use a different JSON configuration")
    parser.add_argument("--agent", type=Path, help="path to v2v_agent.py")
    parser.add_argument(
        "--experiment-id",
        default="zone-a-two-pi",
        help="shared ID used to combine Car 1 and Car 2 results",
    )
    parser.add_argument(
        "--scenario",
        default="normal-vs-monsoon",
        help="human-readable curve label (for example non-iid or iid)",
    )
    parser.add_argument(
        "--trial",
        type=int,
        default=1,
        help="positive repeat number for this scenario",
    )
    parser.add_argument(
        "--mode",
        choices=tuple(MODE_FLAGS),
        default="live",
        help="operation to run (default: live proximity-triggered sharing)",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="validate the Pi, checkpoint, and peer without starting the agent",
    )
    parser.add_argument(
        "--skip-tailscale-ping",
        action="store_true",
        help="continue without checking peer reachability (for offline preparation only)",
    )
    parser.add_argument("--log-dir", type=Path, help="override the run-log directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.trial < 1:
        print("ERROR: --trial must be positive", file=sys.stderr)
        return 2
    script_dir = Path(__file__).resolve().parent
    try:
        config_path = resolve_config(script_dir, args.vehicle, args.config)
        config = read_config(config_path)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    agent_path = (args.agent or script_dir / "v2v_agent.py").expanduser().resolve()
    if not agent_path.is_file():
        print(f"ERROR: V2V agent does not exist: {agent_path}", file=sys.stderr)
        return 2

    vehicle_id = str(config["vehicle"]["id"])
    peer_id = str(config["peer"]["id"])
    peer_ip = str(config["peer"]["tailscale_ip"])
    active_model = Path(str(config["vehicle"]["active_model"])).expanduser()
    runtime_dir = Path(str(config["vehicle"]["runtime_dir"])).expanduser()
    command = build_agent_command(
        sys.executable,
        agent_path,
        config_path,
        args.mode,
        args.experiment_id,
        args.scenario,
        args.trial,
    )

    checks = run_preflight(
        command=command,
        active_model=active_model,
        peer_ip=peer_ip,
        mode=args.mode,
        skip_tailscale_ping=args.skip_tailscale_ping,
    )
    print(json.dumps({"vehicle": vehicle_id, "peer": peer_id, "checks": checks}, indent=2))
    failed = [check for check in checks if not check["ok"]]
    if failed:
        print("ERROR: preflight failed; the sharing agent was not started.", file=sys.stderr)
        return 2
    if args.preflight_only:
        print("Preflight passed. No model-sharing process was started.")
        return 0

    log_dir = (args.log_dir or runtime_dir / "run_logs").expanduser()
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"{vehicle_id.lower()}_{args.mode}_{timestamp}"
    log_path = log_dir / f"{stem}.log"
    summary_path = log_dir / f"{stem}.summary.json"
    active_sha_before = sha256_file(active_model)
    event_log_path = runtime_dir / "zone_a_simulation.jsonl"
    event_log_start = jsonl_offset(event_log_path)

    started_at = utc_now()
    with log_path.open("a", encoding="utf-8", buffering=1) as log_handle:
        emit(f"[launcher] Vehicle: {vehicle_id}; peer: {peer_id} ({peer_ip})", log_handle)
        emit(f"[launcher] Mode: {args.mode}", log_handle)
        emit(
            f"[launcher] Experiment: {args.experiment_id}; scenario: {args.scenario}; "
            f"trial: {args.trial}",
            log_handle,
        )
        emit(f"[launcher] Active checkpoint SHA-256 before run: {active_sha_before}", log_handle)
        emit(f"[launcher] Full log: {log_path}", log_handle)
        if args.mode == "live":
            emit(
                "[launcher] Keep both vehicles separated while five baseline medians are collected, "
                "then move them together.",
                log_handle,
            )
        return_code = stream_agent(command, log_handle)

        active_sha_after = sha256_file(active_model) if active_model.is_file() else None
        active_unchanged = active_sha_after == active_sha_before
        emit(f"[launcher] Agent exit code: {return_code}", log_handle)
        emit(f"[launcher] Active checkpoint unchanged: {active_unchanged}", log_handle)

        status_command = build_agent_command(
            sys.executable,
            agent_path,
            config_path,
            "status",
            args.experiment_id,
            args.scenario,
            args.trial,
        )
        status_result = run_checked(status_command)
        if status_result.stdout.strip():
            emit("[launcher] Final cache status:", log_handle)
            emit(status_result.stdout.strip(), log_handle)
        if status_result.returncode != 0:
            emit(f"[launcher] Status check failed: {status_result.stderr.strip()}", log_handle)

    try:
        run_events = read_jsonl_since(event_log_path, event_log_start)
        measured = summarize_exchange_events(run_events)
    except ValueError as exc:
        print(f"ERROR: could not summarize measured event log: {exc}", file=sys.stderr)
        return 4

    summary = {
        "schema_version": 1,
        "source_class": "measured_two_raspberry_pi_run",
        "experiment_id": args.experiment_id,
        "scenario": args.scenario,
        "trial": args.trial,
        "vehicle": vehicle_id,
        "peer": peer_id,
        "mode": args.mode,
        "started_at": started_at,
        "finished_at": utc_now(),
        "agent_exit_code": return_code,
        "active_model": str(active_model),
        "active_sha256_before": active_sha_before,
        "active_sha256_after": active_sha_after,
        "active_model_unchanged": active_unchanged,
        "log": str(log_path),
        "event_log": str(event_log_path),
        "communication": {
            "encounter_trigger": "classic_bluetooth",
            "model_transfer": "http_over_configured_peer_network",
        },
        "algorithm": {
            "minimum_context_similarity": config.get("zone_a", {}).get(
                "minimum_context_similarity"
            ),
            "blending_alpha": config.get("zone_a", {}).get("blending_alpha"),
            "model_age_rounds": config.get("zone_a", {}).get("model_age_rounds"),
            "max_model_age_rounds": config.get("zone_a", {}).get(
                "max_model_age_rounds"
            ),
        },
        "measurements": measured,
    }
    write_summary(summary_path, summary)
    print(f"Run summary: {summary_path}")
    if not active_unchanged:
        print("ERROR: active checkpoint hash changed during the run.", file=sys.stderr)
        return 3
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
