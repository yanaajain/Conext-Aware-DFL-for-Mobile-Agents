# Zone A / City A Raspberry Pi V2V experiment

This bundle treats each Raspberry Pi as an independent vehicle. Classic
Bluetooth discovery RSSI triggers an encounter; the model moves over the
encrypted Tailscale link. Classic discovery is used because Raspberry Pi
kernel 6.18.34 has a known LE-advertisement registration failure.

For this two-Pi experiment, Car 1 is the encounter scanner and Car 2 stays
discoverable. This avoids simultaneous BR/EDR inquiries masking each other.
Once Car 1 confirms proximity, it downloads Car 2's model and sends an
encounter notice that makes Car 2 download Car 1's model. These
two cache pipelines start concurrently. Neither vehicle replaces its active
local model.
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
- `--exchange-now`: receive the peer model without waiting for Bluetooth proximity.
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
