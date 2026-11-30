"""Plot recovery from completed logs only; no training or checkpoint changes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHODS = ["cached_relay", "cached_relay_guard", "context_aware", "context_aware_guard"]
LABELS = {
    "cached_relay": "Cached-DFL adaptation",
    "cached_relay_guard": "Cached-DFL + guard",
    "context_aware": "Context-aware DFL",
    "context_aware_guard": "Context-aware DFL + guard",
}
COLORS = {m: ("#0072B2" if m.startswith("cached") else "#D55E00") for m in METHODS}
PAIRS = [("cached_relay", "context_aware"), ("cached_relay_guard", "context_aware_guard")]
STAGES = ["Before\nactivation", "After\nactivation", "Handoff\nround (0)", "+1 round", "+2 rounds", "+3 rounds"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--results", type=Path, default=root / "results/context_cache_next_100_rounds_5_seeds")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = args.results.resolve()
    out = args.output.resolve() if args.output else source / "graphs/recovery"
    config = json.loads((source / "config.json").read_text())
    status = json.loads((source / "status.json").read_text())
    if status["status"] != "complete":
        raise ValueError("The experiment must be complete before plotting.")
    seeds = config["seeds"]
    if set(config["methods"]) != set(METHODS):
        raise ValueError("Expected all four policies.")
    horizon = int(config["rounds"])
    event_rows, trajectory_rows, source_files = [], [], []
    keys_by_method = {}
    trajectory_keys, cdf_keys = {}, {}

    for seed in seeds:
        seed_dir = source / f"seed_{seed}"
        routes = pd.read_csv(seed_dir / "vehicle_routes.csv")
        routes = routes[routes["round"] <= horizon]
        route_lookup = routes.set_index(["round", "agent_id"])
        source_files.append(seed_dir / "vehicle_routes.csv")
        for method in METHODS:
            method_dir = seed_dir / method
            events_path = method_dir / "context_switch_accuracy.csv"
            metrics_path = method_dir / "accuracy_by_round.csv"
            source_files.extend([events_path, metrics_path])
            events = pd.read_csv(events_path)
            metrics = pd.read_csv(metrics_path).set_index(["round", "agent_id"])
            if len(metrics) != horizon * config["vehicles"] or not metrics.index.is_unique:
                raise ValueError(f"Incomplete or duplicate round records: {method_dir}")
            keys_by_method[seed, method] = set()
            trajectory_keys[seed, method] = set()
            cdf_keys[seed, method] = set()
            for event in events.to_dict("records"):
                round_, agent = int(event["round"]), event["agent_id"]
                key = (round_, agent)
                if key in keys_by_method[seed, method]:
                    raise ValueError(f"Duplicate transition {key}")
                keys_by_method[seed, method].add(key)
                context = event["destination_context"]
                # Stop at the FIRST exit from this destination condition.
                # Later revisits cannot retrospectively recover an earlier event.
                values = []
                for r in range(round_, horizon + 1):
                    route_context = route_lookup.loc[(r, agent), "environment"]
                    if route_context != context:
                        break
                    metric = metrics.loc[(r, agent)]
                    if metric["context"] != context:
                        raise ValueError("Route and evaluation contexts disagree.")
                    values.append(float(metric["test_accuracy"]))
                if not values:
                    raise ValueError("Transition has no destination observations.")
                before = float(event["pre_activation_accuracy"])
                after = float(event["post_activation_accuracy"])
                if not np.isclose(values[0], float(event["transition_round_accuracy"]), atol=1e-12):
                    raise ValueError("Handoff-round accuracy disagrees with source event.")
                for age, column in [(1, "accuracy_after_one_round"), (3, "accuracy_after_three_rounds")]:
                    if len(values) > age and not np.isclose(values[age], float(event[column]), atol=1e-12):
                        raise ValueError(f"Follow-up accuracy disagrees at +{age}.")
                if len(values) >= 3 and not np.isclose(np.mean(values[:3]), float(event["first_3_round_mean"]), atol=1e-12):
                    raise ValueError("Three-round mean disagrees with original log.")
                recovery = next((i for i, accuracy in enumerate(values) if accuracy >= before), None)
                complete3, complete5 = len(values) >= 4, len(values) >= 6
                event_rows.append(dict(
                    seed=seed, method=method, round=round_, agent_id=agent,
                    destination_context=context, pre_activation_accuracy=before,
                    post_activation_accuracy=after, last_observed_age=len(values) - 1,
                    recovery_rounds=recovery, unrecovered=recovery is None,
                    observation_end="run_end" if round_ + len(values) - 1 == horizon else "context_exit",
                    logged_recovery_rounds=event["recovery_rounds"],
                    complete_3_round_followup=complete3, complete_5_round_followup=complete5,
                    recovered_by_round_5=(recovery is not None and recovery <= 5) if complete5 else None,
                ))
                if complete3:
                    trajectory_keys[seed, method].add(key)
                    for stage, accuracy in enumerate([before, after, *values[:4]]):
                        trajectory_rows.append(dict(seed=seed, method=method, round=round_,
                            agent_id=agent, stage=stage, stage_label=STAGES[stage].replace("\n", " "),
                            accuracy_percent=accuracy * 100,
                            change_from_pre_activation_pp=(accuracy - before) * 100))
                if complete5:
                    cdf_keys[seed, method].add(key)

    for seed in seeds:
        for mapping in [keys_by_method, trajectory_keys, cdf_keys]:
            reference = mapping[seed, METHODS[0]]
            if not reference or any(mapping[seed, method] != reference for method in METHODS):
                raise ValueError(f"Methods do not have identical transition cohorts for seed {seed}.")
    out.mkdir(parents=True, exist_ok=True)
    events_df = pd.DataFrame(event_rows)
    trajectories = pd.DataFrame(trajectory_rows)
    events_df.to_csv(out / "recovery_events.csv", index=False)
    trajectories.to_csv(out / "recovery_trajectory_events.csv", index=False)
    seed_trajectories = trajectories.groupby(["seed", "method", "stage", "stage_label"], as_index=False).agg(
        accuracy_percent=("accuracy_percent", "mean"),
        change_from_pre_activation_pp=("change_from_pre_activation_pp", "mean"),
        n_transitions=("round", "size"))
    seed_trajectories.to_csv(out / "recovery_trajectory_by_seed.csv", index=False)

    # Resample whole seeds, identically for all methods and all trajectory points.
    boot = np.random.default_rng(20261015).integers(0, len(seeds), (10000, len(seeds)))
    def estimate(values):
        values = np.asarray(values, dtype=float)
        if len(values) != len(seeds) or not np.all(np.isfinite(values)):
            raise ValueError("Expected one finite value per seed.")
        samples = values[boot].mean(axis=1)
        low, high = np.percentile(samples, [2.5, 97.5], axis=0)
        return values.mean(axis=0), low, high

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 11,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white"})
    def save(fig, name, note):
        fig.text(0.5, 0.015, note, ha="center", va="bottom", fontsize=8)
        fig.tight_layout(rect=(0, 0.08, 1, 0.94))
        for suffix in ["png", "pdf"]:
            fig.savefig(out / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    aggregate_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1), sharey=True)
    for ax, pair, title in zip(axes, PAIRS, ["Without validation guards", "With validation guards"]):
        for method in pair:
            matrix = seed_trajectories[seed_trajectories.method == method].pivot(index="seed", columns="stage", values="accuracy_percent").reindex(seeds).to_numpy()
            mean, low, high = estimate(matrix)
            ax.plot(range(6), mean, marker="o" if method.startswith("cached") else "s", color=COLORS[method], label=LABELS[method], linewidth=2)
            ax.fill_between(range(6), low, high, color=COLORS[method], alpha=0.13)
            for stage in range(6):
                aggregate_rows.append(dict(graph="trajectory", method=method, stage=stage, mean=mean[stage], ci95_lower=low[stage], ci95_upper=high[stage]))
        ax.set(title=title, xticks=range(6), xticklabels=STAGES, xlabel="Evaluation stage around the vehicle transition")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="lower right", fontsize=9)
    axes[0].set_ylabel("Destination test accuracy (%)")
    fig.suptitle(f"Accuracy around handoff | {horizon} rounds, {len(seeds)} paired seeds", fontsize=14)
    counts3 = [len(trajectory_keys[seed, METHODS[0]]) for seed in seeds]
    save(fig, "transition_recovery_accuracy", "Equal weight per seed; shaded bands: pointwise 95% seed-bootstrap intervals.\nSame transitions for all methods; complete follow-up through +3 rounds; n per seed: " + ", ".join(map(str, counts3)) + ".")

    cdf_rows, summary_rows = [], []
    for seed in seeds:
        for method in METHODS:
            cohort = events_df[(events_df.seed == seed) & (events_df.method == method)]
            recovered = cohort[~cohort.unrecovered]
            summary_rows.append(dict(seed=seed, method=method, n_transitions=len(cohort),
                n_recovered=len(recovered), n_unrecovered=int(cohort.unrecovered.sum()),
                mean_recovery_rounds_recovered_only=recovered.recovery_rounds.mean(),
                unrecovered_percent=cohort.unrecovered.mean() * 100,
                n_complete_5_round_followup=int(cohort.complete_5_round_followup.sum())))
            eligible = cohort[cohort.complete_5_round_followup]
            for age in range(6):
                proportion = ((eligible.recovery_rounds <= age) & eligible.recovery_rounds.notna()).mean() * 100
                cdf_rows.append(dict(seed=seed, method=method, age=age, recovered_percent=proportion, n_transitions=len(eligible)))
    cdf = pd.DataFrame(cdf_rows)
    summary = pd.DataFrame(summary_rows)
    cdf.to_csv(out / "recovery_fraction_by_seed.csv", index=False)
    summary.to_csv(out / "recovery_summary_by_seed.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), sharey=True)
    for ax, pair, title in zip(axes, PAIRS, ["Without validation guards", "With validation guards"]):
        for method in pair:
            matrix = cdf[cdf.method == method].pivot(index="seed", columns="age", values="recovered_percent").reindex(seeds).to_numpy()
            mean, low, high = estimate(matrix)
            if np.any(np.diff(mean) < -1e-10):
                raise ValueError("Cumulative recovery fraction must not decrease.")
            ax.step(range(6), mean, where="post", color=COLORS[method], label=LABELS[method], linewidth=2)
            ax.plot(range(6), mean, "o" if method.startswith("cached") else "s", color=COLORS[method])
            ax.fill_between(range(6), low, high, step="post", color=COLORS[method], alpha=0.13)
            for age in range(6):
                aggregate_rows.append(dict(graph="cumulative_recovery", method=method, stage=age, mean=mean[age], ci95_lower=low[age], ci95_upper=high[age]))
        ax.set(title=title, xlabel="Rounds after handoff (0 = end of handoff round)", xticks=range(6), ylim=(0, 102))
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="lower right", fontsize=9)
    axes[0].set_ylabel("Transitions recovered by this round (%)")
    fig.suptitle("Recovery to each method's pre-activation destination accuracy", fontsize=14)
    counts5 = [len(cdf_keys[seed, METHODS[0]]) for seed in seeds]
    save(fig, "cumulative_recovery_fraction", "All transitions, including those without a cache activation; fixed cohort observed through +5 rounds.\nEqual weight per seed; pointwise 95% seed-bootstrap bands; n per seed: " + ", ".join(map(str, counts5)) + ".")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    short = ["Cached-DFL", "Cached-DFL\n+ guard", "Context-aware", "Context-aware\n+ guard"]
    for ax, metric, ylabel in zip(axes,
            ["mean_recovery_rounds_recovered_only", "unrecovered_percent"],
            ["Mean recovery rounds (recovered events only)", "Unrecovered transitions (%)"]):
        for x, method in enumerate(METHODS):
            values = summary[summary.method == method].set_index("seed").reindex(seeds)[metric].to_numpy()
            mean, low, high = estimate(values)
            ax.bar(x, mean, color=COLORS[method], alpha=0.68, hatch="//" if method.endswith("guard") else None, width=0.62)
            ax.errorbar(x, mean, yerr=np.array([[mean-low], [high-mean]]), color="black", capsize=4, fmt="none")
            ax.scatter(x + np.linspace(-0.16, 0.16, len(seeds)), values, c="black", s=18, zorder=3)
            aggregate_rows.append(dict(graph=metric, method=method, stage=None, mean=float(mean), ci95_lower=float(low), ci95_upper=float(high)))
        ax.set(xticks=range(4), xticklabels=short, ylabel=ylabel, ylim=(0, None))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_title("Time among recovered transitions")
    axes[1].set_title("Cases that did not recover during observation")
    fig.suptitle("Recovery time and unrecovered cases", fontsize=14)
    save(fig, "recovery_time_and_unrecovered", "Observation ends at the first exit from the destination condition or the end of the run.\nBars: mean of seed summaries; dots: individual seeds; whiskers: 95% seed-bootstrap intervals.")

    pd.DataFrame(aggregate_rows).to_csv(out / "recovery_graph_statistics.csv", index=False)
    sources = {str(path.relative_to(source)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}
    manifest = dict(results=str(source), seeds=seeds, rounds=horizon, bootstrap_repeats=10000,
        bootstrap_seed=20261015, uncertainty="Exploratory pointwise percentile intervals over five paired seeds; not simultaneous bands.",
        definition="First post-training/communication round attaining the event's own pre-activation destination test accuracy. Recovery is checked only during the uninterrupted stay in that destination condition; age zero is allowed.",
        caution="Different methods have different recovery thresholds. Recovery fractions are not comparisons against a shared absolute accuracy target. Duration means exclude unrecovered events and must be read with the unrecovered panel.",
        all_transitions_per_seed=[len(keys_by_method[seed, METHODS[0]]) for seed in seeds],
        trajectory_transitions_per_seed=counts3, cumulative_transitions_per_seed=counts5,
        source_sha256=sources)
    (out / "recovery_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    mismatches = events_df[(events_df.logged_recovery_rounds.notna() != events_df.recovery_rounds.notna()) |
        ((events_df.logged_recovery_rounds.fillna(-1) - events_df.recovery_rounds.fillna(-1)).abs() > 1e-10)]
    mismatches.to_csv(out / "recovery_definition_differences.csv", index=False)
    (out / "README.md").write_text(
        "# Recovery graphs for the completed 100-round experiment\n\n"
        "The three figures are saved as vector PDF and 300-DPI PNG. No training is run.\n\n"
        "- `transition_recovery_accuracy`: same destination examples before activation, after activation, and at the end of rounds 0, +1, +2, +3. Only common complete follow-up events are included.\n"
        "- `cumulative_recovery_fraction`: fraction attaining each event's own pre-activation destination accuracy by rounds 0 through +5. All methods use the same fully observed events, including events without activation.\n"
        "- `recovery_time_and_unrecovered`: conditional mean time for recovered events and unrecovered fraction side by side. Uses all transitions.\n\n"
        "Recovery stops being observed at the first exit from the destination condition or run end. The original experiment can continue checking an old transition upon a later revisit. This analysis deliberately does not count such later revisits; differences are listed in `recovery_definition_differences.csv`. No source logs or original summaries are modified.\n\n"
        "Every seed has equal weight. Bands/whiskers are exploratory pointwise 95% percentile bootstrap intervals from 10,000 whole-seed resamples; the same seed draws are used for every method. Five seeds give limited uncertainty resolution.\n\n"
        "A high recovery fraction does not imply higher absolute accuracy: each method has its own threshold. Do not compare conditional recovery times without the unrecovered fraction. Event data, per-seed summaries, graph statistics, and source hashes are included for audit.\n",
        encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"\nOriginal-log recovery definition differences: {len(mismatches)}")
    print(f"Saved figures and source tables to {out}")


if __name__ == "__main__":
    main()
