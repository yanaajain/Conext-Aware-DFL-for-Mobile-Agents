"""Analyse and plot the saved 100-round routes without generating new routes."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    workspace = Path(__file__).resolve().parents[2]
    source = workspace / "results/context_cache_next_100_rounds_5_seeds"
    out = source / "graphs/route_analysis"
    config = json.loads((source / "config.json").read_text())
    if json.loads((source / "status.json").read_text())["status"] != "complete":
        raise ValueError("Expected a completed experiment.")
    horizon, seeds = int(config["rounds"]), config["seeds"]
    agents = [f"car{i+1}" for i in range(config["vehicles"])]
    frames, vehicle_stats, seed_stats, contact_rows, occupancy = [], [], [], [], []
    route_sequences, source_hashes = [], {}
    metadata = None
    for seed in seeds:
        directory = source / f"seed_{seed}"
        path = directory / "vehicle_routes.csv"
        source_hashes[str(path.relative_to(source))] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest = json.loads((directory / "route_manifest.json").read_text())
        if metadata is None:
            metadata = manifest
        assert manifest["graph"] == metadata["graph"] and manifest["adjacency"] == metadata["adjacency"]
        routes = pd.read_csv(path)
        routes = routes[routes["round"].between(1,horizon)].copy()
        assert len(routes) == horizon*len(agents)
        assert not routes.duplicated(["round","agent_id"]).any()
        routes["seed"] = seed
        frames.append(routes)
        transitions = 0
        for agent in agents:
            rows = routes[routes.agent_id == agent].sort_values("round")
            assert rows["round"].tolist() == list(range(1,horizon+1))
            sequence = rows.zone.astype(int).tolist()
            route_sequences.append(tuple(sequence))
            changes = 0
            for previous, current in zip(sequence,sequence[1:]):
                if previous != current:
                    assert current in metadata["adjacency"][str(previous)]
                    changes += 1
            assert changes == int((rows.route_event == "transition").sum())
            transitions += changes
            blocks = (rows.zone != rows.zone.shift()).cumsum()
            dwell_rows = rows.groupby(blocks).agg(start=("round","min"), end=("round","max"), zone=("zone","first"), length=("round","size"))
            complete = dwell_rows[dwell_rows.end < horizon]
            assert complete.length.between(config["min_dwell"], config["max_dwell"]).all()
            vehicle_stats.append(dict(seed=seed, agent_id=agent, transitions=changes,
                unique_zones=int(rows.zone.nunique()), unique_contexts=int(rows.environment.nunique()),
                revisits=int(len(dwell_rows)-rows.zone.nunique()),
                complete_stays=len(complete), complete_stay_min=int(complete.length.min()),
                complete_stay_max=int(complete.length.max()),
                final_stay_observed_rounds=int(dwell_rows.iloc[-1].length)))
            for zone in range(len(metadata["graph"])):
                occupancy.append(dict(seed=seed,agent_id=agent,zone=zone,
                    rounds=int((rows.zone == zone).sum())))
        for row in routes.itertuples():
            city, context, x, y = metadata["graph"][row.zone]
            assert (row.city,row.environment,row.x_position,row.y_position) == (city,context,x,y)
        pair_rounds, episodes = 0, 0
        for left,right in itertools.combinations(agents,2):
            a = routes[routes.agent_id == left].sort_values("round")
            b = routes[routes.agent_id == right].sort_values("round")
            distances = np.hypot(a.x_position.to_numpy()-b.x_position.to_numpy(),a.y_position.to_numpy()-b.y_position.to_numpy())
            contact = distances <= config["distance"] + 1e-12
            pair_rounds += int(contact.sum())
            episodes += int(np.sum(contact & ~np.r_[False,contact[:-1]]))
            for round_,distance,within in zip(range(1,horizon+1),distances,contact):
                contact_rows.append(dict(seed=seed,round=round_,vehicle_a=left,vehicle_b=right,
                    distance_graph_units=float(distance),contact=bool(within)))
        for method in ["cached_relay","context_aware"]:
            events = pd.read_csv(directory / method / "context_switch_accuracy.csv")
            assert len(events) == transitions
        seed_stats.append(dict(seed=seed,rounds=horizon,vehicle_transitions=transitions,
            distinct_zones=int(routes.zone.nunique()),distinct_contexts=int(routes.environment.nunique()),
            contact_pair_rounds=pair_rounds,contact_episodes=episodes))

    assert len(set(route_sequences)) == len(route_sequences)
    out.mkdir(parents=True,exist_ok=True)
    routes = pd.concat(frames,ignore_index=True)
    stats = pd.DataFrame(seed_stats)
    stats.to_csv(out / "route_summary_by_seed.csv",index=False)
    pd.DataFrame(vehicle_stats).to_csv(out / "route_summary_by_vehicle.csv",index=False)
    pd.DataFrame(contact_rows).to_csv(out / "contact_pair_rounds.csv",index=False)
    pd.DataFrame(occupancy).to_csv(out / "zone_occupancy.csv",index=False)
    routes.to_csv(out / "routes_first_100_rounds.csv",index=False)
    plt.rcParams.update({"font.size":8,"axes.labelsize":8,"axes.titlesize":9,
        "legend.fontsize":7,"pdf.fonttype":42,"ps.fonttype":42})
    colors = ["#0072B2","#D55E00","#009E73","#CC79A7"]
    styles = ["-","--","-.",":"]
    markers = ["o","s","^","D"]
    def save(fig,name,rect=None):
        fig.tight_layout(rect=rect or (0,0,1,1))
        for extension in ["pdf","png"]:
            fig.savefig(out/f"{name}.{extension}",dpi=300,bbox_inches="tight",facecolor="white")
        plt.close(fig)

    # Map topology is shown separately from the route timeline. Positions are
    # abstract graph coordinates, never geographic coordinates or road lengths.
    fig,axes = plt.subplots(2,1,figsize=(7.2,5.5),gridspec_kw={"height_ratios":[1.15,1]})
    ax = axes[0]
    for i,neighbors in metadata["adjacency"].items():
        for j in neighbors:
            if int(i)<j:
                l,r = metadata["graph"][int(i)],metadata["graph"][j]
                ax.plot([l[2],r[2]],[l[3],r[3]],color=".65",linewidth=1.4,zorder=1)
    for zone,(city,context,x,y) in enumerate(metadata["graph"]):
        ax.scatter(x,y,s=185,facecolor="white",edgecolor="black",zorder=2)
        ax.text(x,y,str(zone),ha="center",va="center",fontsize=8,zorder=3)
        ax.text(x,y+(.20 if y else -.20),f"{city}\n{context}",ha="center",va="bottom" if y else "top",fontsize=7)
    ax.set(xlim=(-.55,4.55),ylim=(-.7,1.7),title="(a) Recorded ten-zone road graph")
    ax.set_aspect("equal")
    ax.axis("off")
    example = routes[routes.seed == seeds[0]]
    ax = axes[1]
    for agent,color,style,marker in zip(agents,colors,styles,markers):
        rows = example[example.agent_id == agent].sort_values("round")
        ax.step(rows["round"],rows.zone,where="post",color=color,linestyle=style,linewidth=1.4,label=agent.replace("car","Vehicle "))
        changes = rows[rows.route_event == "transition"]
        ax.scatter(changes["round"],changes.zone,c=color,s=12,marker=marker,zorder=3)
    ax.set(xlim=(1,horizon),ylim=(-.45,9.45),yticks=range(10),
        xlabel="Communication round",ylabel="Zone ID",title=f"(b) Actual vehicle routes, seed {seeds[0]}")
    ax.grid(alpha=.2)
    ax.legend(ncol=4,loc="upper center",bbox_to_anchor=(.5,-.26))
    save(fig,"vehicle_route_graph_100_rounds")

    fig,axes = plt.subplots(3,2,figsize=(7.2,6.5),sharex=False,sharey=False)
    for ax,seed in zip(axes.flat,seeds):
        selected = routes[routes.seed == seed]
        for agent,color,style in zip(agents,colors,styles):
            rows = selected[selected.agent_id == agent].sort_values("round")
            ax.step(rows["round"],rows.zone,where="post",color=color,linestyle=style,linewidth=1.1)
        ax.set(xlim=(1,horizon),ylim=(-.45,9.45),yticks=[0,2,4,6,8,9],
            title=f"Seed {seed}",xlabel="Communication round",ylabel="Zone ID")
        ax.grid(alpha=.2)
    ax = axes.flat[5]
    by_vehicle = pd.DataFrame(vehicle_stats)
    x = np.arange(len(seeds))
    for i,(agent,color) in enumerate(zip(agents,colors)):
        values = by_vehicle[by_vehicle.agent_id == agent].set_index("seed").reindex(seeds).transitions.to_numpy()
        ax.bar(x+(i-1.5)*.18,values,width=.18,color=color,label=agent.replace("car","Vehicle "))
    ax.set(xticks=x,xticklabels=seeds,xlabel="Seed",ylabel="Vehicle transitions",title="Transitions per vehicle",ylim=(0,13))
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.2)
    handles = [plt.Line2D([0],[0],color=c,linestyle=s,label=a.replace("car","Vehicle ")) for a,c,s in zip(agents,colors,styles)]
    fig.legend(handles=handles,loc="lower center",ncol=4,bbox_to_anchor=(.5,0))
    save(fig,"vehicle_routes_all_seeds_100_rounds",rect=(0,.035,1,1))

    manifest = dict(rounds=horizon,seeds=seeds,source_sha256=source_hashes,
        route_rows_planned_per_seed=800,route_rows_analysed_per_seed=horizon*len(agents),
        total_transitions=int(stats.vehicle_transitions.sum()),
        total_contact_pair_rounds=int(stats.contact_pair_rounds.sum()),
        unique_vehicle_sequences=len(set(route_sequences)),
        encounter_distance_graph_units=config["distance"],
        contact_definition="One unordered vehicle pair within the configured graph-coordinate distance for one round; not a packet, model transfer or contact duration in seconds.",
        route_definition="Saved initial zones are fixed. Later neighbor choices and dwell times use independent vehicle RNGs; no forced mirroring or backtracking. Only the executed first 100 rounds are plotted.")
    (out/"route_analysis_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    (out/"README.md").write_text(
        "# Saved vehicle route analysis\n\n"
        "No routes were generated or training repeated. The figures use the first 100 executed rounds from the saved 200-round plans.\n\n"
        "vehicle_route_graph_100_rounds: graph topology and a labelled example using seed 42. Zone IDs are categorical graph nodes; vertical jumps are not physical travel distances.\n"
        "vehicle_routes_all_seeds_100_rounds: all five seeds and per-vehicle transition counts.\n\n"
        "Initial zones are fixed. Subsequent movements and dwell times are independently seeded per vehicle.\n"
        "Contact pair-rounds count an unordered pair once per round at distance <=1.1 graph units. They are not messages, model exchanges, meters, or seconds.\n"
        "Complete observed stays respect the configured 6--14 rounds. The final stay can be truncated by the 100-round observation window.\n"
        "CSV files provide seed summaries, vehicle summaries, all pair-round contacts, zone occupancy, and the exact plotted route rows. The manifest records source hashes and metric definitions.\n",encoding="utf-8")
    print(stats.to_string(index=False))
    print(f"Total transitions: {stats.vehicle_transitions.sum()}; contact pair-rounds: {stats.contact_pair_rounds.sum()}")
    print(f"Saved route figures and CSVs to {out}")


if __name__ == "__main__":
    main()
