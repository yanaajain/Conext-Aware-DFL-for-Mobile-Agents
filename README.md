# Context-Aware Decentralized Federated Learning for Mobile Agents

A connected-vehicle research prototype that explores how vehicles can reuse models as they travel between cities and encounter changing road conditions. Each vehicle trains on its own data, exchanges model updates with nearby peers, and caches specialist models for conditions it expects to encounter.

The PyTorch simulation uses non-IID MNIST partitions to represent differences in what each vehicle observes. Image transformations stand in for conditions such as rain and reduced visibility.

## System architecture

![System architecture showing local training in Zone A, intercity model handoff, and context-aware model activation in Zone B](./system%20architecture.png)

1. **Local training.** Each vehicle trains a CNN on its private data and caches models by city and environment.
2. **Peer exchange.** Nearby vehicles exchange weights and metadata when their contexts meet the similarity threshold.
3. **Roadside aggregation.** Roadside nodes group updates by context and combine them using sample-weighted federated averaging.
4. **Intercity handoff.** At the exit toll, the travelling vehicle uploads local models and prefetches destination models. On arrival, it activates a cached model based on the conditions it observes.

The main simulation follows `HYD_V1` from Hyderabad to Chennai. It prefetches Chennai models at the Hyderabad exit and activates the cached `Chennai-monsoon` model on arrival.

## Simulation results

| Metric | Recorded run |
| --- | ---: |
| Peak average local accuracy | 77.68% |
| Accepted vehicle-to-vehicle exchanges | 82 |
| Rejected vehicle-to-vehicle exchanges | 0 |
| Context models cached by `HYD_V1` at the end of the run | 8 |

Accuracy measures MNIST digit classification under simulated conditions. See the [round metrics](location_based_dfl_mobile_agents_draft/outputs/reports/round_metrics.csv) and [simulation summary](location_based_dfl_mobile_agents_draft/outputs/reports/simulation_summary.json).

## Run the simulation

From the repository root, run the following commands.

```bash
cd location_based_dfl_mobile_agents_draft
python -m pip install -r requirements.txt
python run_simulation.py
python -m pytest tests -v
```

The simulation writes checkpoints, logs, plots, and reports to `outputs/`. City profiles, vehicle routes, and simulation settings are in [`config/`](location_based_dfl_mobile_agents_draft/config/).

## Raspberry Pi prototype

The [Raspberry Pi 5 workflow](location_based_dfl_mobile_agents_draft/raspberry_pi/) verifies model checkpoints, continues local training on the CPU, and exports updated weights and metrics. The [proximity exchange prototype](location_based_dfl_mobile_agents_draft/v2v_proximity/) covers separate Raspberry Pi communication experiments.
