# Project scope and experimental analysis

## Research question

Can a resource-constrained mobile node load a context-specific federated model,
continue training on a private non-IID local data distribution, package the
updated weights and metadata, and make that contribution available for later
context-aware model selection or aggregation?

The first hardware experiment uses one Raspberry Pi 5. Multi-vehicle exchange
and city aggregation remain simulated until the single-node workflow is stable.

## In scope

1. A small fixed-architecture MNIST CNN running on a 64-bit Raspberry Pi 5 CPU.
2. Loading a desktop-generated vehicle checkpoint and verifying compatibility.
3. Local continuation training with a private non-IID MNIST partition.
4. Simulated environmental shifts through documented image transformations.
5. Simulated rare local knowledge through extra samples of an underrepresented
   MNIST digit.
6. Weight-only checkpoints with city, context, source, version, sample-count,
   accuracy, and training-time metadata.
7. Context-aware cache, selection, staleness, V2V, and city aggregation in the
   existing software simulation.
8. Accuracy, loss, per-digit accuracy, elapsed training time, model size, and
   checkpoint-integrity measurements.

## Out of scope

1. Literal animal detection, species discovery, object detection, or camera
   video processing.
2. Training geographic routes into the MNIST CNN, route planning, navigation,
   or HD-map construction.
3. Adding new output classes dynamically after deployment.
4. Production V2V radio protocols, live MQTT deployment, real GPS hardware, or
   toll-gate infrastructure in the first single-Pi experiment.
5. Safety-critical autonomous-driving decisions.
6. Formal privacy guarantees, secure aggregation, poisoning defense, or
   adversarial robustness.
7. Claims that MNIST transformations are equivalent to real road conditions.

## Correct interpretation of the examples

| Project idea | Bounded proof-of-concept representation |
|---|---|
| Vehicle sees a rare animal | Vehicle receives extra samples of a normally rare digit and locally fine-tunes |
| Vehicle contributes what it learned | Pi saves updated weights plus source/context/sample metadata |
| Vehicle learns a city route | Route, city, GPS stage, and destination remain selection metadata, not CNN labels |
| Another vehicle benefits | Later simulation or multi-Pi stage accepts and aggregates the compatible weights |

A real rare-animal extension would require a labeled image dataset, a vision
model designed for animals or object detection, and a defined class-update
policy. It is future work, not evidence produced by the MNIST experiment.

## Experimental hypotheses

- **H1 — portability:** the desktop checkpoint loads on Pi without missing or
  unexpected tensor keys and produces output shape `[1, 10]`.
- **H2 — local adaptation:** one epoch of Pi training reduces local loss or
  improves accuracy on the vehicle's dominant digits relative to the loaded
  checkpoint.
- **H3 — rare contribution:** injecting extra samples of one underrepresented
  digit improves that digit's accuracy compared with an otherwise identical
  baseline run.
- **H4 — bounded forgetting:** improvement on the rare digit may reduce accuracy
  on dominant or other digits; this trade-off must be reported rather than
  hidden by overall accuracy.
- **H5 — context shift:** a model evaluated under its matching simulated context
  performs at least as well as, or degrades less than, a mismatched context.
- **H6 — resource feasibility:** one local epoch on 600–700 samples completes on
  Pi CPU without an out-of-memory failure and produces a checkpoint of roughly
  the same size as the input.

## Experiment matrix

Use the same input checkpoint, batch size, learning rate, context, test subset,
and seed within each comparison.

| ID | Local data | Context | Purpose |
|---|---|---|---|
| E0 | None | Normal | Verify checksum, architecture, and forward pass only |
| E1 | 600-sample HYD_V1 non-IID partition | Normal | Standard local continuation baseline |
| E2 | E1 + 100 samples of rare digit 9 | Normal | Measure rare local contribution and forgetting |
| E3 | Same as E1 | Monsoon | Measure simulated context-shift cost |
| E4 | Same as E2 | Monsoon | Measure rare contribution under context shift |

Run E1–E4 with seeds 42, 43, and 44. Report mean and standard deviation rather
than relying on one run.

## Metrics and acceptance criteria

| Measure | Source | Initial acceptance criterion |
|---|---|---|
| Checkpoint compatibility | `verify_checkpoint.py` | PASS; output shape `(1, 10)` |
| Model size | verifier | Less than 1 MiB |
| Training completion | Pi console/metrics JSON | No crash or OOM |
| Elapsed time | metrics JSON | Recorded for every run; no universal speed claim |
| Overall accuracy before/after | metrics JSON | Report change, even when negative |
| Per-digit accuracy before/after | metrics JSON | Rare and dominant digits reported separately |
| Rare-digit gain | E2 minus E1 | Positive mean gain over three seeds |
| Forgetting | Non-rare accuracy, E2 minus E1 | Quantified and discussed |
| Reproducibility | Three seeds | Same commands and fixed configuration recorded |

## Experimental sequence

1. Verify the original checkpoint on the laptop and record its SHA-256 digest.
2. Transfer the project and checkpoint to the Pi.
3. Verify the Pi copy and confirm that its digest matches.
4. Run E1–E4 for three seeds, using distinct `--run-name` values.
5. Copy the metrics JSON and trained checkpoints back to the laptop.
6. Compare overall and per-digit changes, elapsed time, and checkpoint size.
7. Only after the single-Pi results are stable, introduce a second node or the
   simulated aggregation point and measure whether the rare contribution helps
   a receiver.

## Scope boundary for the final report

The defensible conclusion is that the project demonstrates portable,
context-tagged, weight-only local learning and contribution on a Pi-class mobile
node using a controlled MNIST analogy. It does not demonstrate perception or
navigation performance for real vehicles.
