# Guide Explanation

**Project title:** Location-based Decentralized FL for Mobile Agents

This note explains the draft in continuous language suitable for a project-guide discussion.

## What problem are we demonstrating?

Vehicles move between cities and face different environments (rain, fog, congestion). Instead of one shared cloud model, each vehicle trains locally, keeps several context-specific models, and shares only neural-network weights with nearby vehicles and city roadside aggregation points.

## Compact flow

```text
MNIST data
→ non-IID vehicle partition
→ context transformation
→ local vehicle training
→ V2V weight exchange
→ city-level context aggregation
→ cache insertion
→ GPS or toll transition
→ cache filtering
→ destination model prefetch
→ destination model activation
→ continued local training
```

## Stage-by-stage answers

### What is the input at each stage?

- **Init:** JSON configs, random seed, MNIST download path.  
- **Partition:** full MNIST training set + dominant-digit rules per vehicle.  
- **Local training:** local DataLoader images/labels only.  
- **V2V:** sender `state_dict` + metadata + GPS/context.  
- **City aggregation:** eligible nearby vehicles’ weights and sample counts.  
- **Transition:** simulated GPS / route stage / toll event.  

### What operation is performed?

Local SGD/Adam training, similarity scoring, optional weighted blending, FedAvg per context, cache insert/evict, and destination model activation.

### What is the output?

Updated weights, losses/accuracies, communication logs, city registry models, cache contents, plots, CSV/JSON reports, and checkpoints.

### Which data structure stores it?

- Local model → `Vehicle.model`  
- Cache → `ModelCache.entries: Dict[ModelContextKey, CachedModelEntry]`  
- City models → `CityAggregationPoint.registry`  
- Metrics → `MetricsTracker`  
- Events → log file + `MetricsTracker.events`

### Which vehicle sends what information?

Vehicles send **model weights and metadata** (city, environment, version, sample count, accuracy). HYD_V1 additionally uploads Hyderabad models at the exit toll and later interacts with Chennai aggregation.

### Which information is never sent?

Raw MNIST images, dataset objects, and full local sample collections are never exchanged.

### When is local training performed?

Every simulation round, after mobility/location updates, each vehicle trains on its private partition with the active context transform.

### When does V2V communication happen?

Each round, after local training, among vehicles in the same city that are allowed to communicate and pass the similarity threshold.

### When does city aggregation happen?

Each round after V2V, at each city’s aggregation point, separately for each environmental context present among eligible vehicles.

### How is a model selected from the cache?

`ModelCache.best_for_context` prefers an exact `(city, environment)` match; otherwise it chooses the highest utility city match using similarity, accuracy, freshness, and destination relevance.

### Why are multiple context-specific models required?

Different environments imply different data distributions. Keeping separate models avoids forcing rain, fog, and congestion into one incompatible representation.

### How is Hyderabad-to-Chennai movement detected?

`LocationEventDetector` uses route-stage hints and simulated GPS geofences to emit events such as `AT_EXIT_TOLL`, `INTERCITY`, `APPROACHING_DESTINATION`, and `ENTERED_CITY`.

### What happens at an exit toll gate?

HYD_V1 uploads useful Hyderabad models, purges stale/irrelevant cache entries, and prefetches Chennai normal / monsoon / narrow-road models into its cache.

### What happens at an entry toll gate / city entry?

Context similarity is recomputed, the best Chennai cached model is activated (blended into the local model), and training continues under the Chennai context.

### How is model staleness calculated?

`staleness = current_round - received_round`. Models with staleness above `maximum_staleness_rounds` are discarded.

### Why is MNIST being used?

It is a small, standard CPU-friendly dataset that lets us demonstrate federated training, non-IID partitions, and context transforms without needing real road-sensor corpora for this draft.

### What will later be replaced for Raspberry Pi?

Simulated V2V/aggregation links, fake GPS, and in-process message passing will be replaced by Pi networking and real location events. The small CNN, cache logic, similarity scoring, and weight-only messages are designed to carry forward.

## Demo narrative to present

HYD_V1 starts in Hyderabad with a local model and grows a cache through training and V2V with HYD_V2. At the Hyderabad exit toll it cleans its cache and receives Chennai models from the Chennai aggregation registry. After inter-city travel it enters Chennai, activates a monsoon (or best-matching) model, and keeps learning—without ever sending raw images.
