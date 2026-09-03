# Car 2 monsoon model

This is a self-contained Raspberry Pi 5 bundle for the Car 2 model. It uses
MNIST image transformations as an analogy for a monsoon context; it is not a
classifier for real road-camera photographs.

## Laptop: train and verify

From this directory:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py
python inference.py
```

The training command creates `models/monsoon_model.pth` and a metrics JSON.
The checkpoint contains model weights and DFL metadata (`CAR2`, `Chennai`,
`monsoon`, and `shareable=true`), but no private training images.

## Copy to Raspberry Pi

Run this on the Windows laptop, replacing the local path if needed:

```powershell
scp -r "car2_monsoon" yana@100.100.62.118:/home/yana/
```

Then on Car 2:

```bash
ssh yana@100.100.62.118
cd ~/car2_monsoon
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python inference.py
```

`python inference.py` performs an offline health check and needs no MNIST
download. For a 28x28-style digit image:

```bash
python inference.py --image sample.png
python inference.py --image dark_digit_on_white.png --invert
python inference.py --json
```

The printed SHA-256 can later be used to verify the model during Car 2 to Car
1 or Car 2 to RSU transfer.
