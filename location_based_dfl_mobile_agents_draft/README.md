# Location-based Decentralized FL for Mobile Agents

## Project motivation

This draft simulates **location-based decentralized federated learning** for mobile vehicles. Vehicles train local models on private data, keep multiple context-specific models in a cache, exchange **weights only** with nearby vehicles, and interact with **city-level aggregation points** at junctions and toll gates. The goal is a clear, runnable prototype for discussion with a project guide before a later Raspberry Pi vehicle-communication extension.

## Hyderabad-to-Chennai example

The main demo follows **HYD_V1** travelling from Hyderabad to Chennai:

1. Local driving and office-hour congestion in Hyderabad  
2. V2V exchange with HYD_V2  
3. Exit toll gate: upload Hyderabad models, discard stale cache entries, prefetch Chennai models  
4. Inter-city travel  
5. Chennai entry: activate the most relevant cached Chennai model (e.g. monsoon) and continue local training  

The travelling vehicle protects its complete Hyderabad cache snapshot at the
exit toll, including `normal_traffic` and `office_hour_congestion`. If Chennai
is dry/normal, or office congestion is observed later, the closest preloaded
context model is activated before that round's training instead of learning the
behavior again from scratch.

**HYD_V2** remains inside Hyderabad so the draft contrasts a travelling vehicle with a non-travelling peer.

## Why multiple models are required

Road conditions change by city and environment (rain, fog, congestion, narrow roads). A single global model mixes incompatible distributions. Each vehicle therefore keeps:

- one **active local model**
- several **cached context models** keyed by `(city, environment)`
- optional **city-aggregated context models** from roadside aggregation points

## Why only weights are exchanged

Vehicles never exchange raw MNIST images or dataset objects. Only `state_dict` weights and metadata move over V2V or city aggregation links. This matches federated-learning privacy and bandwidth constraints and prepares the design for constrained Raspberry Pi radios.

## Model roles

| Concept | Meaning |
|---|---|
| Local vehicle model | Active CNN currently used for training/inference on the vehicle |
| Cached model | Stored context-specific weights received or snapshotted for later use |
| City context model | Aggregated model for one city + one environment at a junction/RSU |
| City aggregation point | Simulated roadside federated aggregator (not one central cloud) |

## MNIST analogy (important)

MNIST does **not** contain real traffic, rain, fog, or GPS data. This project maps environments to image transforms and non-IID digit partitions as **analogies** for shifting local data distributions. See `docs/mnist_simulation_mapping.md`.

## Folder structure

```text
location_based_dfl_mobile_agents_draft/
├── README.md
├── requirements.txt
├── run_simulation.py
├── config/
├── src/
├── tests/
├── docs/
├── data/
└── outputs/
```

## Installation

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

## Run the simulation

```bash
python run_simulation.py
```

## Train individual road-condition vehicles

The two standalone local-training scripts use non-IID private partitions and
mix 15% abnormal-condition images into each vehicle's primary condition:

```bash
python train_normal_road_vehicle.py
python train_rain_waterlogging_vehicle.py
```

Both save independent checkpoints and JSON metrics under
`outputs/local_condition_models/`. Use `--abnormal-fraction` to change the
off-condition image share and `--minority-digit-fraction` to change the share
of non-dominant digit observations.

## Run tests

```bash
pytest tests -v
```

## Generated outputs

| Path | Contents |
|---|---|
| `outputs/data_partition_summary.csv` | Non-IID allocation summary |
| `outputs/weather_condition_image_manifest.csv` | One row per private MNIST image, mapped to its vehicle's initial slide-13 condition |
| `outputs/weather_condition_image_counts.csv` | Unique-image totals and round-aware image exposures for all six slide-13 conditions |
| `outputs/logs/simulation.log` | Guide-readable event log |
| `outputs/plots/*.png` | Basic metric plots |
| `outputs/reports/*.csv` | Numerical round metrics |
| `outputs/reports/simulation_summary.json` | Final summary |
| `outputs/checkpoints/*.pt` | Lightweight model checkpoints |

## Generate paper graphs

The paper graph script separates recorded results from analytical sensitivity
curves, so a formula-generated curve is not mistaken for a hardware
measurement:

```bash
python generate_paper_graphs.py
```

It writes publication-ready PNG and PDF figures, the plotted values, and a
source-classification manifest under `outputs/paper_graphs/`. The default
analytical parameters can be changed explicitly, for example:

```bash
python generate_paper_graphs.py --delta 0.9 --kappa 0.2 --relevance-threshold 0.55 --beta-cap 0.7
```

Figures 1-3 use the completed Zone A configuration or existing simulation
reports. Figures 4-7 are analytical sensitivity/trade-off plots for the new
mathematical algorithm and are labelled accordingly.

Measured two-Raspberry-Pi model-sharing and cache runs have a separate graph
pipeline under `v2v_proximity/`. Its launcher records graph-ready exchange
attempts, and `v2v_proximity/plot_model_sharing_results.py` converts combined
Pi summaries into a paper-style two-panel PNG/PDF without presenting analytical
or invented values as hardware results. See `v2v_proximity/README.md` for the
paired commands and trial procedure.

## Limitations of this draft

- GPS, toll gates, and V2V range are simulated, not measured from hardware  
- City contexts are metadata + MNIST transforms, not real sensor streams  
- Communication is in-process, not over a real radio stack  
- Training is intentionally lightweight (few rounds / epochs) for quick demos  

The formal project boundary, rare-observation analogy, hypotheses, experiment
matrix, and acceptance criteria are defined in
`docs/project_scope_and_experimental_analysis.md`.

## Future Raspberry Pi extension

The first hardware stage is now implemented in `raspberry_pi/`: one Pi 5 can
load an existing vehicle checkpoint, verify architecture compatibility,
continue local non-IID MNIST training on CPU, and save a portable updated
checkpoint plus timing and accuracy metrics. See `raspberry_pi/README.md`.

Later work can replace simulated links with Pi-to-Pi sockets or MQTT, keep the
same weight/metadata message format, and attach real GPS / toll-event inputs to
`LocationEventDetector` while retaining cache and context-similarity logic.
