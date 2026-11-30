# Next context-cache experiment

Run from the repository root with Python 3.10+ and the MNIST experiment dependencies:

    python -m pip install -r experiments/mnist_context_50/requirements.txt
    python experiments/context_cache_next/run_experiment.py --rounds 100 --seeds 42 43 44 45 46 --methods cached_relay context_aware --lr 0.001 --download --output results/context_cache_next_100_rounds_constant_lr_comparison

The script searches the repository's experiment and simulation data directories for MNIST. Use `--data-dir` for a dataset stored elsewhere. A nonempty output directory is rejected unless `--resume` is supplied with the same code and configuration.

## Learning rate

The learning rate stays constant at 0.001 throughout all 100 communication rounds for every vehicle and both comparison methods. Use `--lr` to choose a different constant rate.

The completed original results remain in `results/context_cache_next_100_rounds_5_seeds`. The command above runs a fresh two-method comparison in a separate directory.

## Experiment

The defaults run four vehicles, 100 communication rounds, one local epoch per round, 12,000 unique non-IID training images, 800 private held-out validation images divided among vehicles, and 500 held-out test images. The command above explicitly selects:

1. cached_relay: Cached-DFL mechanism adaptation.
2. context_aware: context gate, utility cache, context activation and metadata-only prefetch.

The original runner also supports guarded variants and selects all four policies if `--methods` is omitted. Always pass `--methods cached_relay context_aware` for the two-method comparison. The 50-round experiment code is unchanged.

Both cache families use the same CNN, sample-count-weighted aggregation, optimizer, initial weights, local sample ownership, minibatches, capacity and staleness limit. Context-aware aggregation includes at most one model per original source. The source-keyed baseline retains one newest model per source, while the context-aware bank can retain multiple source/city/context entries. Consequently, equal capacity does not imply equal actual occupancy; both observed occupancy and capacity are recorded.

The baseline implements the central mechanisms of Wang et al.'s Cached-DFL: source-timestamp retention, cache forwarding during encounters and aggregation over cached models. Its LRU rule orders snapshots by their original source training round, and relaying does not refresh that round. This is an adaptation to our Adam-based context-shift task, not a reproduction of the paper's SGD, regularization, 100-vehicle Manhattan setup or reported benchmarks.

Reference: https://ojs.aaai.org/index.php/AAAI/article/view/35429

## Independent routes

Vehicles move along a ten-zone graph containing branches and cycles. Each vehicle has an independent seeded random generator and its own random dwell intervals, normally 6--14 rounds. No symmetric partner, mirrored route or mandatory backtracking is imposed. Revisits can arise naturally. Routes are frozen before training and shared between methods within each seed. Extending a requested horizon leaves existing route prefixes unchanged.

Each seed saves a 200-round route plan by default even when the learning run is only 100 rounds. To compare longer runs, use a separate output directory and --rounds 200. The route seed and all route parameters must remain the same. The prefix invariant applies to routes; horizon-dependent checkpoint/summary timing is recorded separately.

Use --plan-only to inspect routes without loading PyTorch or training. To use a planned directory for training, repeat the same command without --plan-only and add --resume. Optional --routes-csv accepts a graph-route CSV containing round, agent_id, zone, next_zone and next_move_round; it must include every requested vehicle and round, with movement consistent with the declared next zone. A supplied schedule is shared across seeds. Coordinates are abstract, not meters or NetSim trajectories.

## Validation guards and information assumptions

The guard requires a candidate's private validation accuracy to improve on the active/local model by at least --guard-margin 0.005, or 0.5 percentage points. Ties retain the current model. The aggregation guard is available to both families; context-aware guarded activation also checks the handoff candidate.

Validation images are reserved before training allocation. They are private to each vehicle, disjoint across vehicles and excluded from every vehicle's training IDs. Explicit checks raise an error before transformations or training if a split leaks, repeats an ID, has invalid ownership or has an unexpected count; these checks remain active under Python's -O option. Each seed saves split_verification.json with counts, zero overlap, and hashes of the original image indices. All transformed views retain their original split ownership. Source validation accuracy is exchanged as metadata. The guard assumes that labeled local validation examples representing the currently observed context are available after arrival. All synthetic context tensors are prepared for reproducibility, but future-context validation is not used during prefetch. Test accuracy never drives selection or guarding.

Prefetch uses the known upcoming route zone and only previously trained snapshots at presently reachable peers. It filters compatible offers first, ranks them by tier and utility, and scores capacity eviction for the announced destination. This is a known-route assumption, not a tested context-prediction algorithm. Synchronous pre-exchange snapshots prevent instantaneous same-round multihop propagation.

## Outputs

Results are written to the specified new results directory:

- config.json, dependencies.json and status.json.
- seed_N/vehicle_routes.csv and route_manifest.json.
- seed_N/dataset_manifest.csv, dataset_distribution.csv, split_verification.json and evaluation.json.
- One directory per method with round metrics, context transitions, guard decisions, cache selection/eviction logs, direct/relay/prefetch messages, endpoint summaries and final weight/cache checkpoints.
- summary_by_seed.csv and aggregate_summary.csv.
- paired_comparisons.csv: per-seed differences and percentile-bootstrap intervals.
- aggregate_accuracy_curves.csv and graphs in PNG/PDF.

The prespecified primary metric is destination accuracy averaged over the transition round and the next two rounds. Incomplete windows near the final round are excluded and counted. Final accuracy, last-ten-round accuracy, communication, negative aggregation, recovery and runtime are also reported. Negative activation is a different measure: the baseline performs no forced cache activation, so its zero count must not be interpreted as an accuracy win over a context-selecting method.

Confidence intervals resample paired seed-level results rather than correlated individual rounds. Five seeds are an exploratory starting point. An interval with one seed is left unavailable. The script reports all outcomes; it does not stop when context-aware DFL first looks better, select a favorable test checkpoint, or manufacture a winning result.

Communication counts float32 weight payloads for accepted direct, relay and prefetch messages. Already-held or older versions do not retransmit their weights. Metadata probes, headers, serialization, packet loss and radio behavior are excluded. All guarded and unguarded methods use the same deduplication rule. Runtime includes extra validation and bookkeeping. This remains a Python learning simulation, separate from NetSim/SUMO and physical RPi measurements.

## Checks and small run

Standard-library route/cache/guard checks:

    python experiments/context_cache_next/run_experiment.py --self-test

Environment and CNN check:

    python experiments/context_cache_next/run_experiment.py --preflight

Small end-to-end run with existing dependencies:

    python experiments/context_cache_next/run_experiment.py --rounds 8 --seeds 42 43 --train-samples 400 --validation-samples 80 --test-samples 100 --min-dwell 4 --max-dwell 6 --route-horizon 16 --cache-capacity 2 --download --output results/context_cache_next_smoke

To recover from interruption, repeat the original full command and add --resume. Completed seeds are skipped; incomplete seeds restart from initialization. This is not continuation from optimizer state. Code changes invalidate resume to avoid mixing implementations.
