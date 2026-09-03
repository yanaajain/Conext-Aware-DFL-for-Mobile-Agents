# Single Raspberry Pi 5 training experiment

This folder implements the first hardware stage of **Location-based
Decentralized FL for Mobile Agents**. One Raspberry Pi 5 represents one
vehicle. It receives a trained `SmallMNISTCNN` checkpoint, verifies it, and
continues local training on a non-IID MNIST partition using CPU only.

This stage does not yet implement V2V networking, toll events, or city
aggregation. It does implement the single-Pi preparation needed before that
experiment: strict model loading, an active model slot, and a checksum-verified
exchange cache.

## What moves to the Pi

- model weights and checkpoint metadata (`*.pt`)
- the small CNN definition
- the context transformations
- the single-vehicle training and verification scripts

The checkpoint does not contain MNIST images. Public MNIST is downloaded
directly on the Pi, or the existing `data/MNIST` directory can be copied for an
offline experiment.

Create the minimal transfer ZIP on the laptop with:

```bash
python raspberry_pi/prepare_bundle.py
```

This writes `dist/NORMAL_V1_rpi5_bundle.zip` and excludes the laptop virtual
environment, plots, caches, and unrelated checkpoints.

## Recommended checkpoint

Use `outputs/local_condition_models/normal_road_vehicle_model.pt` for the first
single-Pi vehicle test. It is tagged as `NORMAL_V1`, Hyderabad,
`normal_traffic`. Use `outputs/checkpoints/HYD_V1_final.pt` later when testing
route-specific continuation.

## Pi prerequisites

- Raspberry Pi 5 with active cooling recommended for repeated training
- 64-bit Raspberry Pi OS
- network access for package and MNIST download, or copy the MNIST data folder
- SSH enabled if transferring from another computer

## Commands on the Pi

From the copied project directory:

```bash
sudo apt update
sudo apt install -y python3-full python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r raspberry_pi/requirements-rpi.txt
```

## Copy, load, and cache the normal-road model

On the laptop, copy the prepared bundle to the Pi (replace both placeholders):

```bash
scp dist/NORMAL_V1_rpi5_bundle.zip <PI_USERNAME>@<PI_IP>:~/
```

On the Pi:

```bash
mkdir -p ~/NORMAL_V1_rpi5
cd ~/NORMAL_V1_rpi5
sudo apt install -y unzip python3-full python3-venv
unzip ../NORMAL_V1_rpi5_bundle.zip
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r raspberry_pi/requirements-rpi.txt

python raspberry_pi/verify_checkpoint.py \
  outputs/local_condition_models/normal_road_vehicle_model.pt

python raspberry_pi/vehicle_model_store.py stage \
  outputs/local_condition_models/normal_road_vehicle_model.pt

python raspberry_pi/vehicle_model_store.py status
```

The stage command deliberately creates two copies:

```text
raspberry_pi_runtime/
  active/model.pt                 # model used by this vehicle
  active/manifest.json            # active model identity and checksum
  cache/index.json                # exchange-cache catalogue
  cache/models/<model_id>.pt      # immutable shareable model copy
```

The cache entry has `source_type: local` and `shareable: true`. A later Pi-to-Pi
sender should read `cache/index.json`, transmit the selected checkpoint plus its
metadata, and require the receiving Pi to match the recorded SHA-256 before
accepting it. The stage command copies rather than removes the source model so
a failed exchange cannot take the vehicle's active model offline.

Verify the transferred checkpoint:

```bash
python raspberry_pi/verify_checkpoint.py outputs/checkpoints/HYD_V1_final.pt
```

Continue one epoch of local HYD_V1 training:

```bash
python raspberry_pi/train_vehicle.py \
  --vehicle-id HYD_V1 \
  --input-checkpoint outputs/checkpoints/HYD_V1_final.pt \
  --context normal_traffic \
  --epochs 1 \
  --samples 600 \
  --batch-size 32 \
  --threads 4
```

The Pi writes:

```text
raspberry_pi_outputs/HYD_V1_pi_trained.pt
raspberry_pi_outputs/HYD_V1_pi_trained_metrics.json
```

Verify the newly trained model:

```bash
python raspberry_pi/verify_checkpoint.py \
  raspberry_pi_outputs/HYD_V1_pi_trained.pt
```

If MNIST has already been copied to `data/MNIST`, add `--no-download` to the
training command.

## Controlled rare-observation experiment

An exotic animal is not represented by MNIST. For this proof of concept, an
extra batch of an otherwise underrepresented digit represents a rare local
observation. The script reports that digit's test accuracy separately.

Keep a baseline and rare-observation run separate:

```bash
python raspberry_pi/train_vehicle.py \
  --run-name baseline --vehicle-id HYD_V1 --epochs 1 --samples 600

python raspberry_pi/train_vehicle.py \
  --run-name rare9 --vehicle-id HYD_V1 --epochs 1 --samples 600 \
  --rare-digit 9 --rare-samples 100
```

Compare the two generated metrics JSON files. This demonstrates the mechanism
of a vehicle learning and packaging a local contribution. It does not
demonstrate real animal recognition.
