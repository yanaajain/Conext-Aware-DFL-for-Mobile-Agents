"""Generate two-method paper figures from the completed 100-round logs."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    workspace = Path(__file__).resolve().parents[2]
    source = workspace / "results/context_cache_next_100_rounds_5_seeds"
    out = source / "graphs/paper_100_rounds"
    recovery = source / "graphs/recovery"
    config = json.loads((source / "config.json").read_text())
    if json.loads((source / "status.json").read_text())["status"] != "complete":
        raise ValueError("Run is incomplete.")
    methods = ["cached_relay", "context_aware"]
    labels = ["Cached-DFL adaptation", "Context-aware DFL"]
    colors = ["#0072B2", "#D55E00"]
    seeds = config["seeds"]
    curves = pd.read_csv(source / "aggregate_accuracy_curves.csv")
    summary = pd.read_csv(source / "summary_by_seed.csv")
    paired = pd.read_csv(source / "paired_comparisons.csv")
    trajectories = pd.read_csv(recovery / "recovery_trajectory_by_seed.csv")
    recovery_summary = pd.read_csv(recovery / "recovery_summary_by_seed.csv")
    boot = np.random.default_rng(20261015).integers(0, len(seeds), (10000, len(seeds)))
    def interval(values):
        values = np.asarray(values, dtype=float)
        assert len(values) == len(seeds) and np.isfinite(values).all()
        lo, hi = np.percentile(values[boot].mean(axis=1), [2.5, 97.5], axis=0)
        return values.mean(axis=0), lo, hi
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 9, "legend.fontsize": 7,
        "pdf.fonttype": 42, "ps.fonttype": 42})
    def save(fig, name):
        fig.tight_layout()
        for extension in ["pdf", "png"]:
            fig.savefig(out / f"{name}.{extension}", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for method, label, color in zip(methods, labels, colors):
        rows = curves[curves.method == method]
        assert len(rows) == config["rounds"] and (rows.n_seeds == len(seeds)).all()
        ax.plot(rows["round"], rows.mean_accuracy * 100, label=label, color=color, linewidth=1.9)
        ax.fill_between(rows["round"], rows.ci95_lower * 100, rows.ci95_upper * 100, color=color, alpha=.13)
    ax.set(xlabel="Communication round", ylabel="Mean test accuracy (%)", xlim=(1,100), ylim=(0,100))
    ax.grid(alpha=.22)
    ax.legend(loc="lower right")
    save(fig, "accuracy_100_rounds")

    # Five paired-seed panels and one aggregate panel, using all logged rounds.
    seed_curves = []
    raw_curve_paths = []
    for seed in seeds:
        for method in methods:
            path = source / f"seed_{seed}" / method / "accuracy_by_round.csv"
            raw_curve_paths.append(path)
            raw = pd.read_csv(path)
            assert len(raw) == 100 * config["vehicles"]
            per_round = raw.groupby("round", as_index=False).test_accuracy.mean()
            assert len(per_round) == 100
            per_round["seed"], per_round["method"] = seed, method
            seed_curves.append(per_round)
    seed_curves = pd.concat(seed_curves, ignore_index=True)
    for method in methods:
        actual = seed_curves[seed_curves.method == method].groupby("round").test_accuracy.mean()
        expected = curves[curves.method == method].set_index("round").mean_accuracy
        assert np.allclose(actual.sort_index(), expected.sort_index(), rtol=0, atol=1e-12)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), sharex=True, sharey=True)
    for ax, seed in zip(axes.flat, seeds):
        for method, color in zip(methods, colors):
            rows = seed_curves[(seed_curves.seed == seed) & (seed_curves.method == method)]
            ax.plot(rows["round"], rows.test_accuracy * 100, color=color, linewidth=1.2)
        ax.set_title(f"Seed {seed}")
    for method, label, color in zip(methods, labels, colors):
        rows = curves[curves.method == method]
        axes.flat[5].plot(rows["round"], rows.mean_accuracy * 100, color=color, label=label, linewidth=1.5)
        axes.flat[5].fill_between(rows["round"], rows.ci95_lower * 100, rows.ci95_upper * 100, color=color, alpha=.13)
    axes.flat[5].set_title("Mean across five seeds")
    axes.flat[5].legend(loc="lower right", fontsize=6)
    for ax in axes.flat:
        ax.set(xlim=(1,100), ylim=(0,100))
        ax.grid(alpha=.22)
    for ax in axes[1]:
        ax.set_xlabel("Communication round")
    for ax in axes[:,0]:
        ax.set_ylabel("Mean test accuracy (%)")
    save(fig, "accuracy_across_seeds_100_rounds")
    seed_curves.to_csv(out / "accuracy_curves_by_seed.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for ax, metric, ylabel, title in zip(axes,
            ["final_accuracy", "mean_transition_first_3_round_accuracy"],
            ["Final test accuracy (%)", "First-three-round destination accuracy (%)"],
            ["Communication and final accuracy", "Communication and transition accuracy"]):
        for seed in seeds:
            rows = summary[(summary.seed == seed) & summary.method.isin(methods)].set_index("method").reindex(methods)
            ax.plot(rows.total_model_bytes / 1e6, rows[metric] * 100, color="0.65", linewidth=.8, zorder=1)
        for method, label, color, marker in zip(methods, labels, colors, ["o", "s"]):
            rows = summary[summary.method == method].sort_values("seed")
            ax.scatter(rows.total_model_bytes / 1e6, rows[metric] * 100, color=color, marker=marker, s=30, label=label, zorder=3)
            if method == "context_aware":
                for row in rows.itertuples():
                    offset = (4, -10) if row.seed in [42,45] and metric == "final_accuracy" else (4,5)
                    ax.annotate(str(row.seed), (row.total_model_bytes / 1e6, getattr(row,metric) * 100), xytext=offset, textcoords="offset points", fontsize=7)
        ax.set(xlabel="Transmitted model weights per seed (MB)", ylabel=ylabel, title=title)
        ax.margins(x=.08, y=.16)
        ax.grid(alpha=.22)
        ax.legend(loc="lower right", fontsize=6.5)
    save(fig, "communication_and_transition_tradeoffs_100_rounds")
    tradeoff_rows = []
    for seed in seeds:
        rows = summary[(summary.seed == seed) & summary.method.isin(methods)].set_index("method")
        baseline, aware = rows.loc[methods[0]], rows.loc[methods[1]]
        tradeoff_rows.append(dict(seed=seed,
            payload_reduction_percent=100*(1-aware.total_model_bytes/baseline.total_model_bytes),
            mean_accuracy_improvement_pp=100*(aware.mean_accuracy-baseline.mean_accuracy),
            transition_accuracy_improvement_pp=100*(aware.mean_transition_first_3_round_accuracy-baseline.mean_transition_first_3_round_accuracy),
            final_accuracy_difference_pp=100*(aware.final_accuracy-baseline.final_accuracy),
            harmful_aggregation_reduction_pp=100*(baseline.negative_aggregation_frequency-aware.negative_aggregation_frequency)))
    tradeoffs = pd.DataFrame(tradeoff_rows)
    assert (tradeoffs.payload_reduction_percent > 0).all()
    assert (tradeoffs.mean_accuracy_improvement_pp > 0).all()
    assert (tradeoffs.harmful_aggregation_reduction_pp > 0).all()
    assert (tradeoffs.transition_accuracy_improvement_pp > 0).sum() == 4
    tradeoffs.to_csv(out / "paired_seed_tradeoffs.csv", index=False)

    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    for method, label, color, marker in zip(methods, labels, colors, ["o", "s"]):
        matrix = trajectories[trajectories.method == method].pivot(index="seed", columns="stage", values="accuracy_percent").reindex(seeds).to_numpy()
        mean, lo, hi = interval(matrix)
        ax.plot(range(6), mean, marker=marker, color=color, label=label, linewidth=2)
        ax.fill_between(range(6), lo, hi, color=color, alpha=.13)
    ax.set(xticks=range(6), xticklabels=["Before\nswitch", "After\nswitch", "Round\n0", "+1", "+2", "+3"],
        xlabel="Stage around handoff / rounds after handoff", ylabel="Destination test accuracy (%)")
    ax.grid(axis="y", alpha=.22)
    ax.legend(loc="lower right")
    save(fig, "handoff_recovery_100_rounds")

    def bars(ax, frame, metric, scale, ylabel, title):
        for x, method, color in zip(range(2), methods, colors):
            values = frame[frame.method == method].set_index("seed").reindex(seeds)[metric].to_numpy() * scale
            mean, lo, hi = interval(values)
            ax.bar(x, mean, width=.52, color=color, alpha=.7)
            ax.errorbar(x, mean, yerr=np.array([[mean-lo], [hi-mean]]), fmt="none", color="black", capsize=4)
            ax.scatter(x + np.linspace(-.13,.13,len(seeds)), values, color="black", s=17, zorder=3)
        ax.set(xticks=[0,1], xticklabels=["Cached-DFL\nadaptation", "Context-aware\nDFL"], ylabel=ylabel, title=title, ylim=(0,None))
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
    fig, axes = plt.subplots(1,2,figsize=(7.2,3.1))
    bars(axes[0], summary, "total_model_bytes", 1e-6, "Model-weight data per seed (MB)", "Communication payload")
    bars(axes[1], summary, "negative_aggregation_frequency", 100, "Harmful aggregation frequency (%)", "Aggregation outcomes")
    save(fig, "communication_aggregation_100_rounds")
    fig, axes = plt.subplots(1,2,figsize=(7.2,3.1))
    bars(axes[0], recovery_summary, "mean_recovery_rounds_recovered_only", 1, "Mean rounds (recovered events only)", "Recovery time")
    bars(axes[1], recovery_summary, "unrecovered_percent", 1, "Unrecovered transitions (%)", "Unrecovered cases")
    save(fig, "recovery_outcomes_100_rounds")

    for frame, name in [(curves, "accuracy_data.csv"), (summary, "summary_by_seed.csv"),
            (trajectories,"handoff_data_by_seed.csv"), (recovery_summary,"recovery_data_by_seed.csv")]:
        frame[frame.method.isin(methods)].to_csv(out / name, index=False)
    paired[(paired.left_method == "context_aware") & (paired.right_method == "cached_relay")].to_csv(out / "paired_comparisons.csv", index=False)
    source_paths = [source / "aggregate_accuracy_curves.csv", source / "summary_by_seed.csv",
        source / "paired_comparisons.csv", recovery / "recovery_trajectory_by_seed.csv",
        recovery / "recovery_summary_by_seed.csv", recovery / "recovery_manifest.json", *raw_curve_paths]
    (out / "manifest.json").write_text(json.dumps(dict(methods=methods, seeds=seeds,
        source_sha256={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}), indent=2))
    readme = """# 100-round paper results

Only cached_relay and context_aware are included. Raw training outputs remain unchanged.
Upload the six figure PDFs alongside results_100_rounds.tex into Overleaf.
Use graphicx and tabularx. The tex file is a section fragment, not a standalone document.

The accuracy plot averages vehicles and then seeds; its pointwise seed-bootstrap bands
come from the original aggregate CSV. The handoff plot uses 187 transitions with complete
follow-up through +3 rounds, shared across methods. Each seed receives equal weight.
The primary three-round metric in the table uses rounds 0,+1,+2 and 188 complete windows;
it is distinct from the graph's +3 follow-up cohort.

accuracy_across_seeds_100_rounds contains all five seed curves and the aggregate curve;
its per-seed curves are recomputed directly from all four vehicles' logged accuracies.
communication_and_transition_tradeoffs_100_rounds shows model payload against final and
first-three-round transition accuracy. Gray links pair the two methods within the same
seed; labels next to context-aware points identify the seed. No checkpoints are selected.
paired_seed_tradeoffs.csv records the within-seed comparisons.

Bars are seed means, dots show all five seeds, and whiskers show exploratory 95% percentile
seed-bootstrap intervals. The handoff band uses the same whole-seed bootstrap procedure.
Recovery is measured relative to each method's own pre-activation destination accuracy,
ending observation at the first exit from that condition or run end. Mean recovery times
exclude unrecovered events, which are displayed separately. Later revisits do not count.

Communication is model-weight payload only. Harmful aggregation means a post-local-training
aggregate decreases test accuracy relative to the locally trained model; its frequency
denominator is all vehicle-rounds. Harmful cache activations are a separate measurement.
Five seeds limit uncertainty resolution. Final-accuracy superiority is not established.
"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    fragment = workspace / "output/paper/sections/07_results_100_rounds.tex"
    shutil.copy2(fragment, out / "results_100_rounds.tex")
    archive = workspace / "output/paper/results_100_rounds_overleaf.zip"
    files = [out / "results_100_rounds.tex", out / "README.md", *sorted(out.glob("*.pdf"))]
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, arcname=path.name)
    print(tradeoffs.to_string(index=False))
    print(f"Saved six figure pairs: {out}")
    print(f"Overleaf bundle: {archive}")


if __name__ == "__main__":
    main()
