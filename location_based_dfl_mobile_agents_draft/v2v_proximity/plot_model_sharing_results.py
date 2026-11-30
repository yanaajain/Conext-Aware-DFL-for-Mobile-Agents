#!/usr/bin/env python3
"""Plot measured two-Raspberry-Pi model sharing and cache results.

The input is one or more ``*.summary.json`` files produced by
``run_model_sharing.py``.  The figure follows the supplied paper-style layout:
two side-by-side panels, one shared legend, and zoomed insets.  It plots only
measurements captured by the two-Pi implementation; it does not synthesize
accuracy or network results.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "results" / "graphs"
PALETTE = (
    "#2a77b5",
    "#ef7c2f",
    "#31a354",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#4c78a8",
)


def _configure_matplotlib():
    cache_dir = SCRIPT_DIR / ".matplotlib-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    except ImportError as exc:
        raise SystemExit(
            "matplotlib is required on the laptop used for plotting; install "
            "the main project requirements.txt"
        ) from exc

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 130,
            "savefig.dpi": 300,
        }
    )
    return plt, inset_axes


def discover_summaries(inputs: Iterable[Path]) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        expanded = item.expanduser().resolve()
        if expanded.is_dir():
            paths.extend(sorted(expanded.rglob("*.summary.json")))
        elif expanded.is_file():
            paths.append(expanded)
        else:
            raise FileNotFoundError(expanded)
    unique = list(dict.fromkeys(paths))
    if not unique:
        raise ValueError("no *.summary.json files were found")
    return unique


def load_summary(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON summary {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"summary must be a JSON object: {path}")
    measurements = value.get("measurements")
    if not isinstance(measurements, dict) or not isinstance(
        measurements.get("exchange_attempts"), list
    ):
        raise ValueError(
            f"summary has no graph-ready measurements.exchange_attempts: {path}"
        )
    value["_source_path"] = str(path)
    return value


def build_rows(summaries: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(
        summaries,
        key=lambda value: (
            str(value.get("experiment_id", "")),
            str(value.get("scenario", "")),
            int(value.get("trial", 1)),
            str(value.get("vehicle", "")),
            str(value.get("started_at", "")),
        ),
    )
    counters: dict[tuple[str, str, str, str], int] = defaultdict(int)
    rows: list[dict[str, Any]] = []
    for summary in ordered:
        algorithm = summary.get("algorithm") or {}
        tau = algorithm.get("max_model_age_rounds")
        tau_label = "unspecified" if tau is None else str(tau)
        key = (
            str(summary.get("experiment_id") or "experiment"),
            str(summary.get("scenario") or "scenario"),
            str(summary.get("vehicle") or "vehicle"),
            tau_label,
        )
        attempts = summary["measurements"]["exchange_attempts"]
        for attempt in attempts:
            counters[key] += 1
            rows.append(
                {
                    "experiment_id": key[0],
                    "scenario": key[1],
                    "vehicle": key[2],
                    "tau_max_rounds": key[3],
                    "trial": int(summary.get("trial", 1)),
                    "attempt": counters[key],
                    "event": str(attempt.get("event", "")),
                    "cache_hit": bool(attempt.get("cache_hit", False)),
                    "accepted": bool(attempt.get("accepted", False)),
                    "context_score": attempt.get("context_score"),
                    "model_bytes_transferred": int(
                        attempt.get("model_bytes_transferred", 0)
                    ),
                    "pipeline_duration_seconds": float(
                        attempt.get("pipeline_duration_seconds", 0.0)
                    ),
                    "source_summary": summary["_source_path"],
                }
            )
    if not rows:
        raise ValueError(
            "the summaries contain no exchange attempts; complete at least one "
            "Bluetooth-triggered sharing encounter first"
        )
    return rows


def series_label(key: tuple[str, str, str, str]) -> str:
    _experiment, scenario, vehicle, tau = key
    tau_text = rf"$\tau_{{max}}={tau}$" if tau != "unspecified" else "tau unspecified"
    return f"{tau_text} · {scenario} · {vehicle}"


def _zoom_tail(axis, inset_axes, series: list[tuple[list[int], list[float], str]]) -> None:
    largest = max((len(x_values) for x_values, _y, _color in series), default=0)
    if largest < 4:
        return
    zoom = inset_axes(axis, width="47%", height="45%", loc="center right", borderpad=0.9)
    tail_start = max(2, largest - max(2, largest // 3))
    visible_y: list[float] = []
    for x_values, y_values, color in series:
        pairs = [(x, y) for x, y in zip(x_values, y_values) if x >= tail_start]
        if not pairs:
            continue
        tail_x, tail_y = zip(*pairs)
        zoom.plot(tail_x, tail_y, color=color, linewidth=1.0)
        visible_y.extend(tail_y)
    zoom.set_xlim(tail_start, largest)
    if visible_y:
        lower, upper = min(visible_y), max(visible_y)
        padding = max((upper - lower) * 0.15, abs(upper) * 0.05, 1e-6)
        zoom.set_ylim(max(0.0, lower - padding), upper + padding)
    zoom.grid(alpha=0.25)
    zoom.ticklabel_format(axis="y", style="plain", useOffset=False)
    zoom.tick_params(labelsize=7)
    axis.indicate_inset_zoom(zoom, edgecolor="#d62728", alpha=0.75)


def generate_graph(rows: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    plt, inset_axes = _configure_matplotlib()
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            row["experiment_id"],
            row["scenario"],
            row["vehicle"],
            row["tau_max_rounds"],
        )
        grouped[key].append(row)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.9))
    transfer_series: list[tuple[list[int], list[float], str]] = []
    latency_series: list[tuple[list[int], list[float], str]] = []
    for index, (key, values) in enumerate(sorted(grouped.items())):
        values.sort(key=lambda item: item["attempt"])
        color = PALETTE[index % len(PALETTE)]
        x_values = [item["attempt"] for item in values]
        cumulative_mib: list[float] = []
        total_bytes = 0
        for item in values:
            total_bytes += item["model_bytes_transferred"]
            cumulative_mib.append(total_bytes / (1024 * 1024))
        latency = [item["pipeline_duration_seconds"] for item in values]
        marker_faces = ["white" if item["cache_hit"] else color for item in values]
        label = series_label(key)
        axes[0].plot(x_values, cumulative_mib, color=color, linewidth=1.7, label=label)
        axes[1].plot(x_values, latency, color=color, linewidth=1.7, label=label)
        axes[0].scatter(x_values, cumulative_mib, s=24, facecolors=marker_faces, edgecolors=color, zorder=3)
        axes[1].scatter(x_values, latency, s=24, facecolors=marker_faces, edgecolors=color, zorder=3)
        transfer_series.append((x_values, cumulative_mib, color))
        latency_series.append((x_values, latency, color))

    axes[0].set_title("Sharing cost and cache reuse")
    axes[0].set_ylabel("Cumulative checkpoint data (MiB)")
    axes[1].set_title("End-to-end cache pipeline")
    axes[1].set_ylabel("Pipeline duration (seconds)")
    for axis in axes:
        axis.set_xlabel("Model-sharing attempt")
        axis.grid(alpha=0.25)
        axis.set_ylim(bottom=0)
        axis.xaxis.get_major_locator().set_params(integer=True)

    _zoom_tail(axes[0], inset_axes, transfer_series)
    _zoom_tail(axes[1], inset_axes, latency_series)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=min(3, max(1, len(labels))),
        frameon=True,
    )
    fig.suptitle("Bluetooth-triggered two-Pi model sharing and caching", y=0.99, fontsize=14)
    fig.text(
        0.01,
        0.01,
        "Filled marker: checkpoint transferred (cache miss); hollow marker: cached checkpoint reused. "
        "Values are measured by the Raspberry Pi implementation.",
        fontsize=7.5,
        color="#555555",
    )
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.16, top=0.72, wspace=0.28)

    output_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    for suffix in ("png", "pdf"):
        target = output_dir / f"two_pi_model_sharing_cache_results.{suffix}"
        fig.savefig(target, bbox_inches="tight", facecolor="white")
        files.append(str(target))
    plt.close(fig)

    csv_path = output_dir / "two_pi_model_sharing_cache_results.csv"
    fieldnames = (
        "experiment_id",
        "scenario",
        "vehicle",
        "tau_max_rounds",
        "trial",
        "attempt",
        "event",
        "cache_hit",
        "accepted",
        "context_score",
        "model_bytes_transferred",
        "pipeline_duration_seconds",
        "source_summary",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "source_class": "measured_two_raspberry_pi_runs",
        "scientific_boundary": (
            "The curves contain measured sharing/cache events. They are not "
            "accuracy curves and are not NetSim/VANET results."
        ),
        "communication": {
            "encounter_trigger": "classic_bluetooth",
            "model_transfer": "http_over_configured_peer_network",
        },
        "series_count": len(grouped),
        "attempt_count": len(rows),
        "files": files,
        "data_file": str(csv_path),
    }
    manifest_path = output_dir / "two_pi_model_sharing_cache_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest["manifest_file"] = str(manifest_path)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="summary JSON files or directories containing *.summary.json",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = discover_summaries(args.inputs)
    summaries = [load_summary(path) for path in paths]
    rows = build_rows(summaries)
    manifest = generate_graph(rows, args.output_dir.expanduser().resolve())
    print(
        f"Plotted {manifest['attempt_count']} measured attempts from "
        f"{manifest['series_count']} series"
    )
    for output in manifest["files"]:
        print(output)
    print(manifest["data_file"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
