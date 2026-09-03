# Input / Output Data Structures

**Project:** Location-based Decentralized FL for Mobile Agents

This document lists the major simulation steps with inputs, outputs, types, and storage.

---

## 1. Configuration load

| Field | Value |
|---|---|
| Step name | Load simulation configuration |
| Function / class | `SimulationEngine._load_json` |
| Input | Path to JSON file |
| Input Python type | `pathlib.Path` |
| Input structure | UTF-8 JSON object |
| Processing | `json.load` |
| Output | Configuration dictionary |
| Output Python type | `Dict[str, Any]` |
| Where stored | `SimulationEngine.config` / `city_profiles` / `vehicle_routes` |
| Next use | Seeds, training hyper-parameters, city GPS, vehicle routes |

Example keys in `simulation_config.json`:

```json
{
  "project_title": "Location-based Decentralized FL for Mobile Agents",
  "random_seed": 42,
  "number_of_rounds": 8,
  "maximum_cache_size": 6
}
```

---

## 2. MNIST download and partition

| Field | Value |
|---|---|
| Step name | Non-IID partition creation |
| Function / class | `MNISTPartitionManager.create_partitions` |
| Input | Vehicle specs + MNIST train set |
| Input Python type | `List[Dict]`, `torchvision.datasets.MNIST` |
| Processing | Dominant-digit sampling with minority mix |
| Output | Per-vehicle `MNISTContextDataset` |
| Output Python type | `Dict[str, MNISTContextDataset]` |
| Where stored | `Vehicle.local_dataset`; summary CSV at `outputs/data_partition_summary.csv` |

CSV columns: `vehicle_id, city, total_samples, samples_per_digit, dominant_digits, initial_context`.

---

## 3. Local training

| Field | Value |
|---|---|
| Step name | Local vehicle training |
| Function / class | `Vehicle.train_local` |
| Input | Local DataLoader batches |
| Input Python type | `DataLoader` yielding `Tuple[Tensor, Tensor]` |
| Image tensor | shape `[batch_size, 1, 28, 28]`, dtype `torch.float32` |
| Label tensor | shape `[batch_size]`, dtype `torch.int64` |
| Model output | shape `[batch_size, 10]`, dtype `torch.float32` |
| Processing | Adam + CrossEntropy for `local_epochs` |
| Output | Updated weights, loss, accuracy, sample count |
| Output Python type | `Dict[str, float]` + in-place `state_dict` |
| Where stored | `Vehicle.model`, `Vehicle.metadata`, metrics tracker |

---

## 4. Context key and cached entry

```python
@dataclass(frozen=True)
class ModelContextKey:
    city: str
    environment: str

@dataclass
class CachedModelEntry:
    context_key: ModelContextKey
    state_dict: Dict[str, torch.Tensor]
    source_id: str
    source_type: str  # local | v2v | city_aggregation
    model_version: int
    received_round: int
    last_used_round: int
    training_sample_count: int
    validation_accuracy: float
    context_similarity: float
    staleness_score: float
    destination_relevance: float
    is_pinned: bool  # protected reusable fallback
```

Cache container:

```python
Dict[ModelContextKey, CachedModelEntry]
```

Tensors in cache are **CPU clones**.

For the Hyderabad-to-Chennai route, every Hyderabad cache entry carried at the
exit toll is pinned before departure, including the important `normal_traffic`
and `office_hour_congestion` fallbacks. Chennai `normal_traffic` and `monsoon`
prefetch entries are also pinned. Pinned entries survive ordinary staleness
purging and cannot be selected as cache-eviction victims. At the exit handoff,
the cache reserves enough capacity for the protected departure snapshot plus
the requested Chennai prefetch contexts.

Context lookup order is:

1. exact destination city + observed environment;
2. exact observed environment from another city;
3. highest-utility model from the destination city;
4. highest-utility model anywhere in the cache.

This permits a Hyderabad congestion model to warm-start the vehicle immediately
when congestion is observed in Chennai, without discarding destination-specific
models or starting training from random weights.

---

## 5. V2V communication message (logical)

```python
{
  "sender_id": "HYD_V2",
  "receiver_id": "HYD_V1",
  "state_dict": {"conv1.weight": Tensor(...), ...},
  "city": "Hyderabad",
  "environment": "office_hour_congestion",
  "model_version": 3,
  "sample_count": 600,
  "accuracy": 0.72,
  "similarity": 0.81
}
```

**Never sent:** raw MNIST images, `Dataset` objects, full DataLoaders.

---

## 6. City aggregation

| Field | Value |
|---|---|
| Step name | Context-specific FedAvg |
| Function / class | `CityAggregationPoint.aggregate` |
| Input | List of `{vehicle_id, state_dict, sample_count, accuracy}` |
| Processing | `W = sum(n_i * W_i) / sum(n_i)` per parameter tensor |
| Output | `CityModelRecord` stored in city registry |
| Next use | Prefetch to vehicles / checkpoint export |

---

## 7. Context similarity

| Field | Value |
|---|---|
| Step name | Similarity scoring |
| Function / class | `ContextSimilarityCalculator.score` |
| Input | Receiver/sender city, env, GPS, age, destination |
| Output | `SimilarityBreakdown` with components and `total ∈ [0, 1]` |
| Weights | location 0.30, environment 0.30, time 0.10, freshness 0.15, destination 0.15 |

---

## 8. GPS / location events

```python
@dataclass
class LocationEvent:
    event_type: str  # INSIDE_CITY | APPROACHING_EXIT | AT_EXIT_TOLL | ...
    source_city: str
    destination_city: str
    nearest_aggregation_point: str
    distance_from_aggregation_km: float
    lat: float
    lon: float
```

---

## 9. Vehicle record (conceptual)

```python
{
  "vehicle_id": "HYD_V1",
  "current_city": "Hyderabad",
  "lat": 17.385,
  "lon": 78.4867,
  "environment": "office_hour_congestion",
  "model_version": 4,
  "last_update_round": 2,
  "communication_available": true,
  "destination_city": "Chennai",
  "cache_size": 4,
  "last_accuracy": 0.71
}
```

---

## 10. Metrics and checkpoints

**Metric record (per round):**

```python
{
  "round": 3,
  "avg_local_loss": 0.85,
  "avg_local_accuracy": 0.74,
  "city_agg_accuracy": 0.70,
  "v2v_exchanges": 4,
  "hyd_v1_cache_size": 5
}
```

**Checkpoint payload:**

```python
{
  "project_title": "Location-based Decentralized FL for Mobile Agents",
  "model_state_dict": Dict[str, Tensor],
  "model_version": int,
  "source_id": str,
  "city": str,
  "context": str,
  "training_round": int,
  "sample_count": int,
  "validation_accuracy": float
}
```

Stored under `outputs/checkpoints/`.

---

## 11. Simulation events

Human-readable strings logged and printed, for example:

```text
[Round 3] HYD_V1 detected Hyderabad exit toll gate.
[Round 3] Cached model Chennai-monsoon accepted with similarity 0.84.
[Round 6] HYD_V1 entered Chennai.
```

Stored in `MetricsTracker.events` and `outputs/logs/simulation.log`.
