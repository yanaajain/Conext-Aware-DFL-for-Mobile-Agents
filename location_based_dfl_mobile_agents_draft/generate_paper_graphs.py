#!/usr/bin/env python3
"""Generate publication-ready graphs for the mobile DFL paper.

The script deliberately separates recorded outputs from analytical sensitivity
curves. It never labels values produced only by the approved equations as
hardware measurements.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Iterable, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "paper_graphs"
COMPONENT_ORDER = ("location", "environment", "time", "freshness", "destination")
COMPONENT_LABELS = {
    "location": "Location",
    "environment": "Environment",
    "time": "Time",
    "freshness": "Freshness",
    "destination": "Destination",
}
COLORS = {
    "blue": "#2F5597",
    "orange": "#E07A3F",
    "green": "#3A7D44",
    "red": "#B44343",
    "purple": "#6F4E8C",
    "gray": "#6B7280",
}


def clip(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    """Return *value* limited to the closed interval [lower, upper]."""

    if lower > upper:
        raise ValueError("lower bound cannot exceed upper bound")
    return max(lower, min(upper, float(value)))


def context_score(
    components: Mapping[str, float], weights: Mapping[str, float]
) -> tuple[float, dict[str, float]]:
    """Evaluate Equation (6) and return total plus weighted contributions."""

    missing = [name for name in COMPONENT_ORDER if name not in components or name not in weights]
    if missing:
        raise ValueError(f"missing context values: {', '.join(missing)}")
    weight_total = sum(float(weights[name]) for name in COMPONENT_ORDER)
    if not math.isclose(weight_total, 1.0, abs_tol=1e-9):
        raise ValueError(f"context weights must sum to 1, got {weight_total}")
    contributions = {
        name: clip(float(components[name])) * float(weights[name])
        for name in COMPONENT_ORDER
    }
    return sum(contributions.values()), contributions


def relevance_score(
    age: float, context_similarity: float, delta: float, kappa: float
) -> float:
    """Evaluate the age-aware relevance in Equation (7)."""

    if age < 0:
        raise ValueError("age cannot be negative")
    if not 0 < delta <= 1:
        raise ValueError("delta must be in (0, 1]")
    if not 0 <= kappa <= 1:
        raise ValueError("kappa must be in [0, 1]")
    similarity = clip(context_similarity)
    return (delta**age) * (kappa + (1.0 - kappa) * similarity)


def maximum_peer_contribution(
    relevance: float, beta_cap: float, relevance_threshold: float
) -> float:
    """Evaluate the relevance-limited peer contribution in Equation (10)."""

    if not 0 <= beta_cap <= 1:
        raise ValueError("beta_cap must be in [0, 1]")
    if not 0 <= relevance_threshold < 1:
        raise ValueError("relevance_threshold must be in [0, 1)")
    scaled = (clip(relevance) - relevance_threshold) / (1.0 - relevance_threshold)
    return beta_cap * clip(scaled)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def load_round_metrics(path: Path) -> list[dict[str, float]]:
    """Load and validate the recorded simulation round report."""

    required = {
        "round",
        "avg_local_loss",
        "avg_local_accuracy",
        "city_agg_accuracy",
        "v2v_exchanges",
        "hyd_v1_cache_size",
    }
    rows: list[dict[str, float]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        for raw in reader:
            rows.append({name: float(raw[name]) for name in required})
    if not rows:
        raise ValueError(f"no round metrics found in {path}")
    rows.sort(key=lambda item: item["round"])
    return rows


def _configure_matplotlib():
    matplotlib_cache = PROJECT_ROOT / "tmp" / "matplotlib"
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(
            "matplotlib is required. Install project requirements with "
            "'python -m pip install -r requirements.txt'."
        ) from exc

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )
    return plt


def _save_figure(fig, output_dir: Path, stem: str) -> list[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[str] = []
    for suffix in ("png", "pdf"):
        target = output_dir / f"{stem}.{suffix}"
        fig.savefig(target, bbox_inches="tight", facecolor="white")
        outputs.append(str(target.relative_to(PROJECT_ROOT)))
    return outputs


def _add_graph_rows(
    rows: list[dict[str, object]],
    figure: str,
    series: str,
    values: Iterable[tuple[object, float]],
    source_class: str,
) -> None:
    for x_value, y_value in values:
        rows.append(
            {
                "figure": figure,
                "series": series,
                "x": x_value,
                "y": float(y_value),
                "source_class": source_class,
            }
        )


def generate_graphs(
    output_dir: Path,
    delta: float,
    kappa: float,
    relevance_threshold: float,
    beta_cap: float,
) -> dict:
    """Generate all paper figures and return a machine-readable manifest."""

    plt = _configure_matplotlib()
    config = load_json(PROJECT_ROOT / "config" / "simulation_config.json")
    car1 = load_json(PROJECT_ROOT / "v2v_proximity" / "configs" / "car1.json")
    rows = load_round_metrics(PROJECT_ROOT / "outputs" / "reports" / "round_metrics.csv")
    output_dir.mkdir(parents=True, exist_ok=True)

    figure_records: list[dict[str, object]] = []
    graph_rows: list[dict[str, object]] = []

    # Figure 1: recorded two-Pi context gate values from the completed Zone A run.
    weights = car1["zone_a"]["similarity_weights"]
    components = {
        "location": 1.0,
        "environment": 0.20,
        "time": 1.0,
        "freshness": 1.0,
        "destination": 1.0,
    }
    total, contributions = context_score(components, weights)
    gate_threshold = float(car1["zone_a"]["minimum_context_similarity"])
    if not math.isclose(total, 0.76, abs_tol=1e-9):
        raise ValueError(f"Zone A context score changed unexpectedly: {total:.6f}")
    labels = [COMPONENT_LABELS[name] for name in COMPONENT_ORDER]
    values = [contributions[name] for name in COMPONENT_ORDER]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    colors = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["purple"], COLORS["gray"]]
    left = 0.0
    for label, value, color in zip(labels, values, colors):
        ax.barh(["Context score"], [value], left=left, color=color, label=f"{label}: {value:.2f}")
        if value >= 0.08:
            ax.text(left + value / 2, 0, f"{value:.2f}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        left += value
    ax.axvline(gate_threshold, color=COLORS["red"], linestyle="--", linewidth=1.8, label=f"Acceptance threshold: {gate_threshold:.2f}")
    ax.set_xlim(0, 1.0)
    ax.set_title(f"Zone A context gate: total score = {total:.2f}")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8)
    fig.text(0.01, 0.01, "Recorded two-Pi configuration/result; contributions sum to 0.76.", fontsize=7, color=COLORS["gray"])
    fig.tight_layout(rect=(0, 0.18, 1, 1))
    outputs = _save_figure(fig, output_dir, "fig1_context_gate_breakdown")
    plt.close(fig)
    figure_records.append({"id": "fig1", "title": "Zone A context gate", "source_class": "recorded_hardware_configuration", "files": outputs})
    _add_graph_rows(graph_rows, "fig1", "weighted_contribution", zip(labels, values), "recorded_hardware_configuration")

    # Figure 2: existing simulation outputs, not hardware measurements.
    rounds = [int(row["round"]) for row in rows]
    local_loss = [row["avg_local_loss"] for row in rows]
    local_accuracy = [row["avg_local_accuracy"] for row in rows]
    city_accuracy = [row["city_agg_accuracy"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    axes[0].plot(rounds, local_loss, marker="o", color=COLORS["orange"], linewidth=2)
    axes[0].set(title="Average local loss", xlabel="Simulation round", ylabel="Loss")
    axes[1].plot(rounds, local_accuracy, marker="o", color=COLORS["blue"], linewidth=2, label="Average local")
    axes[1].plot(rounds, city_accuracy, marker="s", color=COLORS["green"], linewidth=2, label="City aggregate")
    axes[1].set(title="Accuracy by round", xlabel="Simulation round", ylabel="Accuracy", ylim=(0, 1))
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.set_xticks(rounds)
    fig.suptitle("Recorded multi-vehicle simulation learning curves", y=1.02)
    fig.text(0.01, 0.01, "Source: outputs/reports/round_metrics.csv (software simulation).", fontsize=7, color=COLORS["gray"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    outputs = _save_figure(fig, output_dir, "fig2_simulation_learning_curves")
    plt.close(fig)
    figure_records.append({"id": "fig2", "title": "Simulation learning curves", "source_class": "recorded_simulation_output", "files": outputs})
    _add_graph_rows(graph_rows, "fig2", "average_local_loss", zip(rounds, local_loss), "recorded_simulation_output")
    _add_graph_rows(graph_rows, "fig2", "average_local_accuracy", zip(rounds, local_accuracy), "recorded_simulation_output")
    _add_graph_rows(graph_rows, "fig2", "city_aggregate_accuracy", zip(rounds, city_accuracy), "recorded_simulation_output")

    # Figure 3: cache/communication behavior from the same recorded simulation.
    cache_size = [row["hyd_v1_cache_size"] for row in rows]
    exchanges = [row["v2v_exchanges"] for row in rows]
    max_cache = int(config["maximum_cache_size"])
    fig, ax_left = plt.subplots(figsize=(7.2, 4.2))
    ax_right = ax_left.twinx()
    line_cache = ax_left.plot(rounds, cache_size, marker="o", color=COLORS["blue"], linewidth=2, label="HYD_V1 cache size")
    line_exchange = ax_right.plot(rounds, exchanges, marker="s", color=COLORS["orange"], linewidth=2, label="Accepted V2V exchanges")
    ax_left.axhline(max_cache, color=COLORS["gray"], linestyle="--", linewidth=1.3, label=f"Cache limit = {max_cache}")
    ax_left.set(xlabel="Simulation round", ylabel="Cached context models", xticks=rounds, ylim=(0, max_cache + 1))
    ax_right.set_ylabel("Accepted V2V exchanges")
    ax_left.set_title("Cache occupancy and model-exchange activity")
    ax_left.grid(alpha=0.25)
    handles = line_cache + line_exchange + [ax_left.lines[-1]]
    ax_left.legend(handles, [item.get_label() for item in handles], loc="upper left")
    fig.text(0.01, 0.01, "Source: outputs/reports/round_metrics.csv (software simulation).", fontsize=7, color=COLORS["gray"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    outputs = _save_figure(fig, output_dir, "fig3_cache_and_v2v_activity")
    plt.close(fig)
    figure_records.append({"id": "fig3", "title": "Cache and V2V activity", "source_class": "recorded_simulation_output", "files": outputs})
    _add_graph_rows(graph_rows, "fig3", "cache_size", zip(rounds, cache_size), "recorded_simulation_output")
    _add_graph_rows(graph_rows, "fig3", "accepted_v2v_exchanges", zip(rounds, exchanges), "recorded_simulation_output")

    # Figure 4: analytical sensitivity of Equation (7), explicitly not measured.
    ages = list(range(0, 13))
    similarity_levels = ((0.40, "Low context match"), (0.76, "Zone A context score"), (1.00, "Exact context match"))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for (similarity, label), color in zip(similarity_levels, (COLORS["orange"], COLORS["blue"], COLORS["green"])):
        relevance_values = [relevance_score(age, similarity, delta, kappa) for age in ages]
        ax.plot(ages, relevance_values, marker="o", markersize=3.5, linewidth=2, label=f"{label} (S={similarity:.2f})", color=color)
        _add_graph_rows(graph_rows, "fig4", label, zip(ages, relevance_values), "analytical_sensitivity")
    tau = int(config["maximum_staleness_rounds"])
    ax.axvline(tau, color=COLORS["red"], linestyle="--", linewidth=1.4, label=f"Current tau = {tau} rounds")
    ax.axhline(relevance_threshold, color=COLORS["gray"], linestyle=":", linewidth=1.4, label=f"Relevance threshold = {relevance_threshold:.2f}")
    ax.set(xlabel="Cached-model age (rounds)", ylabel="Relevance R_ij(t)", title="Age-aware relevance sensitivity", xticks=ages, ylim=(0, 1.05))
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.text(0.01, 0.01, f"Analytical sensitivity only: delta={delta:.2f}, kappa={kappa:.2f}; not a hardware measurement.", fontsize=7, color=COLORS["gray"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    outputs = _save_figure(fig, output_dir, "fig4_relevance_vs_model_age")
    plt.close(fig)
    figure_records.append({"id": "fig4", "title": "Relevance versus model age", "source_class": "analytical_sensitivity", "files": outputs})

    # Figure 5: analytical sensitivity of Equation (10), with the fixed run marked.
    relevance_axis = [index / 100.0 for index in range(101)]
    caps = sorted({0.30, 0.50, round(beta_cap, 6)})
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for cap, color in zip(caps, (COLORS["orange"], COLORS["purple"], COLORS["blue"])):
        beta_values = [maximum_peer_contribution(value, cap, relevance_threshold) for value in relevance_axis]
        ax.plot(relevance_axis, beta_values, linewidth=2, label=f"beta_cap={cap:.2f}", color=color)
        _add_graph_rows(graph_rows, "fig5", f"beta_cap_{cap:.2f}", zip(relevance_axis, beta_values), "analytical_sensitivity")
    zone_relevance = relevance_score(0, total, delta, kappa)
    ax.scatter([zone_relevance], [0.30], s=60, marker="D", color=COLORS["red"], zorder=5, label="Completed run: fixed beta=0.30")
    ax.axvline(relevance_threshold, color=COLORS["gray"], linestyle="--", linewidth=1.3)
    ax.set(xlabel="Context-and-age relevance R_ij", ylabel="Maximum peer contribution", title="Adaptive peer-contribution sensitivity", xlim=(0, 1), ylim=(0, max(caps) + 0.08))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.text(0.01, 0.01, "Curves are analytical; the diamond is the fixed 70:30 blend used in the completed two-Pi run.", fontsize=7, color=COLORS["gray"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    outputs = _save_figure(fig, output_dir, "fig5_adaptive_beta_sensitivity")
    plt.close(fig)
    figure_records.append({"id": "fig5", "title": "Adaptive beta sensitivity", "source_class": "analytical_sensitivity_with_recorded_reference", "files": outputs})
    _add_graph_rows(graph_rows, "fig5", "completed_fixed_beta", [(zone_relevance, 0.30)], "recorded_hardware_configuration")

    # Figure 6: deterministic coefficient trade-off, not an accuracy claim.
    beta_axis = [index / 20.0 for index in range(21)]
    local_retention = [1.0 - value for value in beta_axis]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(beta_axis, local_retention, color=COLORS["blue"], linewidth=2.2, label="Local-model retention (1-beta)")
    ax.plot(beta_axis, beta_axis, color=COLORS["orange"], linewidth=2.2, label="Peer-model influence (beta)")
    ax.scatter([0.30], [0.70], color=COLORS["red"], marker="D", s=65, zorder=5, label="Completed run: 70:30 candidate")
    ax.set(xlabel="Peer contribution beta", ylabel="Blend coefficient", title="Local retention versus peer influence", xlim=(0, 1), ylim=(0, 1))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.text(0.01, 0.01, "Coefficient trade-off only; it does not imply an accuracy improvement.", fontsize=7, color=COLORS["gray"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    outputs = _save_figure(fig, output_dir, "fig6_blend_coefficient_tradeoff")
    plt.close(fig)
    figure_records.append({"id": "fig6", "title": "Blend coefficient trade-off", "source_class": "analytical_identity_with_recorded_reference", "files": outputs})
    _add_graph_rows(graph_rows, "fig6", "local_retention", zip(beta_axis, local_retention), "analytical_identity")
    _add_graph_rows(graph_rows, "fig6", "peer_influence", zip(beta_axis, beta_axis), "analytical_identity")

    # Figure 7: reference-paper-style 2 x 3 comparison matrix. The panels use
    # algorithm sensitivity values, not unmeasured accuracy curves.
    decay_values = (
        max(0.01, delta - 0.10),
        delta,
        min(1.00, delta + 0.05),
    )
    comparison_ages = list(range(0, 13))
    comparison_series = (
        (0.40, "Low context match", COLORS["orange"]),
        (0.76, "Zone A context", COLORS["blue"]),
        (1.00, "Exact context match", COLORS["green"]),
    )
    fig, axes = plt.subplots(2, 3, figsize=(10.0, 6.3), sharex=True, sharey="row")
    legend_handles = []
    legend_labels = []
    fixed_marker = None
    for column, decay in enumerate(decay_values):
        top_axis = axes[0, column]
        bottom_axis = axes[1, column]
        for similarity, label, color in comparison_series:
            relevance_values = [
                relevance_score(age, similarity, decay, kappa)
                for age in comparison_ages
            ]
            beta_values = [
                maximum_peer_contribution(value, beta_cap, relevance_threshold)
                for value in relevance_values
            ]
            top_line = top_axis.plot(
                comparison_ages,
                relevance_values,
                color=color,
                linewidth=1.8,
                marker="o",
                markersize=2.8,
            )[0]
            bottom_axis.plot(
                comparison_ages,
                beta_values,
                color=color,
                linewidth=1.8,
                marker="o",
                markersize=2.8,
            )
            if column == 0:
                legend_handles.append(top_line)
                legend_labels.append(f"{label} (S={similarity:.2f})")
            _add_graph_rows(
                graph_rows,
                "fig7",
                f"relevance_delta_{decay:.2f}_S_{similarity:.2f}",
                zip(comparison_ages, relevance_values),
                "analytical_sensitivity",
            )
            _add_graph_rows(
                graph_rows,
                "fig7",
                f"beta_delta_{decay:.2f}_S_{similarity:.2f}",
                zip(comparison_ages, beta_values),
                "analytical_sensitivity",
            )

        fixed_marker = bottom_axis.scatter(
            [0],
            [0.30],
            marker="D",
            s=38,
            color=COLORS["red"],
            zorder=5,
        )
        top_axis.axhline(
            relevance_threshold,
            color=COLORS["gray"],
            linestyle=":",
            linewidth=1.2,
        )
        top_axis.set_title(f"Age decay delta = {decay:.2f}")
        top_axis.set_ylim(0, 1.03)
        bottom_axis.set_ylim(0, max(beta_cap, 0.30) + 0.05)
        bottom_axis.set_xlabel("Cached-model age (rounds)")
        for axis in (top_axis, bottom_axis):
            axis.grid(alpha=0.25)
            axis.set_xticks(range(0, 13, 2))

    if fixed_marker is None:
        raise RuntimeError("comparison matrix did not create its fixed-beta marker")
    legend_handles.append(fixed_marker)
    legend_labels.append("Completed run: fixed beta=0.30 at age 0")
    axes[0, 0].set_ylabel("Relevance R_ij(t)")
    axes[1, 0].set_ylabel("Maximum peer contribution")
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=2,
        frameon=True,
    )
    fig.suptitle("Context-aware cache and blending comparison", y=1.055, fontsize=13)
    fig.text(
        0.01,
        0.01,
        "Analytical 2 x 3 comparison in the reference-paper layout; curves are not hardware accuracy measurements.",
        fontsize=7,
        color=COLORS["gray"],
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.88))
    outputs = _save_figure(fig, output_dir, "fig7_algorithm_comparison_matrix")
    plt.close(fig)
    figure_records.append(
        {
            "id": "fig7",
            "title": "Context-aware cache and blending comparison matrix",
            "source_class": "analytical_sensitivity_with_recorded_reference",
            "files": outputs,
        }
    )
    _add_graph_rows(
        graph_rows,
        "fig7",
        "completed_fixed_beta_age_zero",
        [(0, 0.30)],
        "recorded_hardware_configuration",
    )

    data_path = output_dir / "paper_graph_data.csv"
    with data_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("figure", "series", "x", "y", "source_class"))
        writer.writeheader()
        writer.writerows(graph_rows)

    manifest = {
        "purpose": "Paper graph generation for context-aware mobile DFL with model caching",
        "scientific_boundary": (
            "Recorded hardware/configuration and simulation outputs are identified separately "
            "from analytical sensitivity curves. Analytical curves are not hardware measurements."
        ),
        "parameters": {
            "delta": delta,
            "kappa": kappa,
            "relevance_threshold": relevance_threshold,
            "beta_cap": beta_cap,
            "completed_run_context_score": total,
            "completed_run_fixed_beta": 0.30,
        },
        "figures": figure_records,
        "data_file": str(data_path.relative_to(PROJECT_ROOT)),
    }
    manifest_path = output_dir / "paper_graph_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--delta", type=float, default=0.90, help="Age-decay factor in Equation (7)")
    parser.add_argument("--kappa", type=float, default=0.20, help="Minimum relevance share in Equation (7)")
    parser.add_argument("--relevance-threshold", type=float, default=0.55, help="gamma_R in Equation (10)")
    parser.add_argument("--beta-cap", type=float, default=0.70, help="Maximum allowed peer contribution")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = generate_graphs(
        output_dir=args.output_dir.resolve(),
        delta=args.delta,
        kappa=args.kappa,
        relevance_threshold=args.relevance_threshold,
        beta_cap=args.beta_cap,
    )
    print(f"Generated {len(manifest['figures'])} figures in {args.output_dir.resolve()}")
    for figure in manifest["figures"]:
        print(f"- {figure['id']}: {figure['title']} [{figure['source_class']}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
