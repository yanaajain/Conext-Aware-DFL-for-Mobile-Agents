# Two-Raspberry-Pi 802.11 mesh + ZeroMQ experiment

This is the Bluetooth-free version of the existing two-Pi experiment. It uses
`zmq_mesh_agent.py`; the earlier `v2v_agent.py` and its Bluetooth/HTTP flow are
unchanged.

The application transport is ZeroMQ REQ/REP over TCP. The network underneath
can be either a real 802.11s mesh or the same ordinary Wi-Fi access point. The
model-sharing behavior is identical in both cases. An ordinary access point is
802.11 infrastructure mode, not 802.11s; do not label it 802.11s in the report
unless the interfaces actually joined a mesh point.

## 1. Install the added dependency

Run on both Pis inside the same virtual environment used by the existing
project:

```bash
cd /path/to/location_based_dfl_mobile_agents_draft/v2v_proximity
python -m pip install -r requirements-zmq.txt
```

No Bluetooth or `dbus-next` package is required by this script. PyTorch is
still required for checkpoint validation and model blending.

## 2. Configure the network

### Option A: both Pis already use the same Wi-Fi router

Keep the existing Wi-Fi connection. Give both Pis DHCP reservations or static
addresses and put those addresses in:

- `configs/zmq_car1.json` → `peer.mesh_ip` is Car 2's address.
- `configs/zmq_car2.json` → `peer.mesh_ip` is Car 1's address.

The supplied files assume `10.42.0.11` for Car 1 and `10.42.0.12` for Car 2.
Replace them if the router uses another subnet. ZeroMQ works without any other
network change.

### Option B: create a real 802.11s mesh

First verify that the Wi-Fi adapter/driver reports mesh-point support:

```bash
iw list | grep -A 12 "Supported interface modes"
```

Continue only if `mesh point` appears. If the built-in adapter does not expose
it, use an 802.11s-capable USB Wi-Fi adapter or use Option A. Creating the mesh
on `wlan0` disconnects that interface from the college access point; use
Ethernet or a second adapter if the Pi must retain internet access.

On Car 1:

```bash
sudo nmcli connection add type wifi ifname wlan0 con-name dfl-mesh ssid dfl-mesh
sudo nmcli connection modify dfl-mesh \
  802-11-wireless.mode mesh \
  802-11-wireless.band bg \
  802-11-wireless.channel 6 \
  ipv4.method manual ipv4.addresses 10.42.0.11/24 \
  ipv6.method disabled
sudo nmcli connection up dfl-mesh
```

On Car 2, use the same commands but assign `10.42.0.12/24`:

```bash
sudo nmcli connection add type wifi ifname wlan0 con-name dfl-mesh ssid dfl-mesh
sudo nmcli connection modify dfl-mesh \
  802-11-wireless.mode mesh \
  802-11-wireless.band bg \
  802-11-wireless.channel 6 \
  ipv4.method manual ipv4.addresses 10.42.0.12/24 \
  ipv6.method disabled
sudo nmcli connection up dfl-mesh
```

Verify both directions before starting the models:

```bash
# Car 1
ping -c 3 10.42.0.12

# Car 2
ping -c 3 10.42.0.11
```

## 3. Validate each Pi

Car 2:

```bash
python -u zmq_mesh_agent.py --config configs/zmq_car2.json --self-test
```

Car 1:

```bash
python -u zmq_mesh_agent.py --config configs/zmq_car1.json --self-test
```

If the model or runtime paths on your Pis differ, edit only the matching JSON
configuration. The included paths are the same paths used by the previous
two-Pi experiment.

## 4. Run the bilateral exchange

Start Car 2 first and leave this terminal open:

```bash
python -u zmq_mesh_agent.py \
  --config configs/zmq_car2.json \
  --serve-only \
  --experiment-id college-zmq-demo \
  --scenario normal-vs-monsoon-80211s \
  --trial 1
```

Then run Car 1:

```bash
python -u zmq_mesh_agent.py \
  --config configs/zmq_car1.json \
  --exchange-now \
  --experiment-id college-zmq-demo \
  --scenario normal-vs-monsoon-80211s \
  --trial 1
```

Car 1 reports success only after it sees both directions:

```text
BILATERAL SHARING COMPLETED: CAR2->NORMAL_V1 | NORMAL_V1->CAR2
```

After that line appears, press `Ctrl+C` once in the Car 2 terminal.

## 5. Logs for the panel

Each Pi writes both formats under its configured runtime directory:

```text
zmq_mesh_events.jsonl      # complete structured diagnostic history
zmq_model_sharing.csv      # panel-readable evidence table
```

The first uncached run contains `zmq_model_sent`, `zmq_model_received`, and
`zmq_bilateral_model_exchange_completed`. A repeated run records
`zmq_model_already_cached` with zero transferred model bytes. Every receive row
includes the model ID, SHA-256, exact byte count, transfer duration, context
score, and confirmation that the active checkpoint was unchanged.

Inspect either Pi after the run:

```bash
python -u zmq_mesh_agent.py --config configs/zmq_car1.json --status
python -u zmq_mesh_agent.py --config configs/zmq_car2.json --status
```

The supplied configuration disables the token only for an isolated two-Pi lab
network. On a shared network, set `require_shared_token` to `true` in both
files and export the same 32-character-or-longer secret on both Pis before
running the agent.
