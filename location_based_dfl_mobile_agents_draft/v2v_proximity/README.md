# Zone A / City A Raspberry Pi V2V experiment

For the separate two-Pi **802.11 mesh + ZeroMQ** implementation, see
[`README_ZEROMQ_MESH.md`](README_ZEROMQ_MESH.md). It preserves bilateral
sharing and leaves the Bluetooth/HTTP scripts below unchanged.

This bundle treats each Raspberry Pi as an independent vehicle. Classic
Bluetooth discovery RSSI triggers an encounter; the model moves over the
encrypted Tailscale link. Classic discovery is used because Raspberry Pi
kernel 6.18.34 has a known LE-advertisement registration failure.

For this two-Pi experiment, Car 1 is the encounter scanner and Car 2 stays
discoverable. This avoids simultaneous BR/EDR inquiries masking each other.
Once Car 1 confirms proximity, it downloads Car 2's model and sends an
encounter notice that makes Car 2 download Car 1's model. These
two cache pipelines start concurrently. Neither vehicle replaces its active
local model. Both directions carry the same exchange ID, and Car 1 reports
`BILATERAL SHARING COMPLETED` only after Car 2 has returned its completed cache
result—not merely after accepting the encounter notice.
The receiver validates the peer identity, architecture, tensor shapes, byte
count, and SHA-256 before atomically adding the model to its cache. The active
local model is never overwritten.

The supplied configurations match the two measured vehicles:

| Vehicle | Tailscale | Bluetooth | Active context |
|---|---|---|---|
| NORMAL_V1 | `100.115.187.93` | `2C:CF:67:F2:0D:77` | City A, normal traffic |
| CAR2 | `100.100.62.118` | `2C:CF:67:F2:0C:47` | City A, monsoon |

The scope is intentionally limited to Zone A. A weighted context-similarity
gate uses a threshold of `0.55`. The supplied normal/monsoon contexts score
`0.76`, so each raw peer model is cached and each vehicle creates its own
candidate using `0.7 * local + 0.3 * peer`. Candidate checkpoints live under
`runtime/blended/models`; they are not activated automatically.

The closed two-Pi lab does not require a shared application token. HTTP is
restricted to the peer's configured Tailscale IP, and transferred checkpoints
are verified by identity, architecture, tensor shape, size, and SHA-256.
Use a shared token before expanding beyond this isolated pair.

## Modes

- `--self-test`: validate the local config and checkpoint.
- `--scan-only`: advertise and display peer RSSI; never transfer.
- normal mode: advertise, detect proximity, gate, cache, blend, and log in parallel.
- `--exchange-now`: perform both cache directions without waiting for Bluetooth
  proximity; the peer must already be running in `--serve-only` or live mode.
- `--status`: show the unchanged active model and all cached models.

The calibrated demo entry threshold is `-84 dBm` and the exit threshold is
`-87 dBm`, based on the measured medians of approximately `-80` to `-83 dBm`
at the close position and `-88 dBm` at the separated position. Recalibrate if
the room, antenna orientation, power wiring, or vehicle mounting changes.

Proximity uses a five-sample rolling median, per-run baseline calibration, and
hysteresis rather than an individual RSSI value. Start each run with the cars
separated: five rolling medians establish and lock the far baseline. Entry then
requires three consecutive medians that are both at least 8 dB stronger than
that baseline and at least `-84 dBm`. Consecutive qualifying medians may be up
to 30 seconds apart because Classic Bluetooth discovery updates are irregular.
While close, the strongest median is retained;
exit requires at least four fresh median measurements representing an 8 dB
drop from that peak (or `-87 dBm`), sustained for five seconds. Missing RSSI
updates do not imply distance because classic Bluetooth reports intermittently.
The console and both Pi logs explicitly report `PROXIMITY ENTERED / SHARING
ENABLED` and `PROXIMITY EXITED / SHARING DISABLED`. Exiting never deletes the
peer model already cached during the encounter.

Each Pi writes the complete machine-readable run to
`<runtime_dir>/zone_a_simulation.jsonl`. `--status` reports the active model,
raw peer cache, and blended candidates.

Every uncached transfer record includes `model_bytes_transferred`,
`model_transfer_duration_seconds`, and `pipeline_duration_seconds`. The first
duration measures the checkpoint bytes over Tailscale; the second also includes
manifest validation, hashing, caching, and blending. A cached repeat reports
zero transferred model bytes because only the manifest is checked.

## Morning model-sharing run

Use `run_model_sharing.py` with the same virtual-environment Python that runs
`v2v_agent.py`. The launcher checks the checkpoint, agent configuration,
Bluetooth support, and Tailscale peer before it starts. It also records the
active checkpoint hash before and after the run and writes a complete console
log plus a JSON summary under `<runtime_dir>/run_logs`.

1. Power on both Raspberry Pis and keep the vehicles separated. Confirm that
   both Tailscale peers are online.
2. On Car 2, from the `v2v_proximity` directory, start the passive/discoverable
   endpoint first:

   ```bash
   sudo /path/to/venv/bin/python run_model_sharing.py --vehicle car2
   ```

3. On Car 1, start the encounter scanner:

   ```bash
   sudo /path/to/venv/bin/python run_model_sharing.py --vehicle car1
   ```

4. Keep the vehicles separated until the five far-baseline medians have been
   collected. Then move the vehicles together and wait for
   `PROXIMITY ENTERED / SHARING ENABLED` followed by successful cache and blend
   messages on both devices.
5. Press `Ctrl+C` once on each Pi when the trial is complete. The launcher
   prints the final cache status and verifies that the active checkpoint did
   not change.

To check everything without starting a sharing run, add `--preflight-only`.
For a deliberate proximity-bypass test, start Car 2 with `--mode serve-only`,
then invoke Car 1 once with `--mode exchange-now`. Car 1 starts its own model
server for the duration of the transaction, downloads Car 2, and waits for Car
2 to download Car 1. This retains the same validation, cache, and
no-auto-activation rules.

## Collect graph-ready two-Pi results

Home Wi-Fi is only the connectivity available to the configured peer network;
it does not replace the Bluetooth encounter trigger. The measured experiment
still follows this path:

```text
classic Bluetooth encounter -> context gate -> network checkpoint transfer
-> checksum/shape validation -> immutable cache -> separate blended candidate
```

Use the same experiment ID, scenario, and trial number on both Pis. For example,
start Car 2 first and then Car 1:

```bash
sudo /path/to/venv/bin/python run_model_sharing.py --vehicle car2 \
  --experiment-id zone-a-sept10 --scenario normal-vs-monsoon --trial 1
```

```bash
sudo /path/to/venv/bin/python run_model_sharing.py --vehicle car1 \
  --experiment-id zone-a-sept10 --scenario normal-vs-monsoon --trial 1
```

Wait for a line similar to:

```text
BILATERAL SHARING COMPLETED: ... CAR2->NORMAL_V1=model_received | NORMAL_V1->CAR2=model_received
```

This is the completion condition for the trial. After one enter/share/exit
cycle, press `Ctrl+C` once on each Pi. Repeat with
`--trial 2`, `--trial 3`, and so on. Do not remove the cache between repeats if
the purpose is to demonstrate cache reuse: the first uncached checkpoint is a
filled point in the graph and subsequent cache hits are hollow points. Every
summary now contains the individual attempts, transferred bytes, transfer and
pipeline duration, cache result, context score, RSSI, algorithm parameters,
and confirmation that the active checkpoint stayed unchanged.

Copy the resulting `*.summary.json` files from both Pi `run_logs` directories
to one laptop directory. From `v2v_proximity`, generate the reference-style
two-panel PNG/PDF plus its plotted CSV and provenance manifest:

```bash
python plot_model_sharing_results.py path/to/combined_summaries \
  --output-dir results/graphs
```

The left panel shows cumulative checkpoint bytes, which should plateau when the
same model is reused from cache. The right panel shows measured end-to-end cache
pipeline time. Curve labels include the configured `max_model_age_rounds`
(`tau_max`), scenario, and vehicle, so later parameter sweeps can be compared in
the same layout. These are two-Pi measurements, not accuracy curves and not
NetSim/VANET results. Accuracy should only be plotted after an evaluation pass
has actually been run on each candidate checkpoint.
