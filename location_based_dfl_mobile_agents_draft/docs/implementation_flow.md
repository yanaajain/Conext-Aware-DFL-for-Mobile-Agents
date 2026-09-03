# Implementation Flow

**Project:** Location-based Decentralized FL for Mobile Agents

## End-to-end flowchart

```mermaid
flowchart TD
    A[Initialize cities and vehicles] --> B[Download MNIST]
    B --> C[Create non-IID vehicle datasets]
    C --> D[Apply context transformations]
    D --> E[Train local vehicle models]
    E --> F[Check V2V proximity]
    F --> G[Compute context similarity]
    G --> H{Exchange accepted?}
    H -->|Yes| I[Exchange weights / update cache]
    H -->|No| J[Log rejection]
    I --> K[Reach city aggregation point]
    J --> K
    K --> L[Aggregate context-specific city weights]
    L --> M[Store models in vehicle cache]
    M --> N[Detect Hyderabad exit]
    N --> O[Pin reusable source models; remove only unprotected stale models]
    O --> P[Prefetch Chennai models]
    P --> Q[Detect Chennai entry]
    Q --> R[Activate exact observed-context model; allow cross-city fallback]
    R --> S[Continue local training]
    S --> T[Generate metrics and reports]
```

## Sequence: HYD_V1 Hyderabad → Chennai

```mermaid
sequenceDiagram
    participant V1 as HYD_V1
    participant V2 as HYD_V2
    participant HYD as Hyderabad aggregation point
    participant EXIT as Hyderabad exit toll gate
    participant ENTRY as Chennai entry toll gate
    participant CHE as Chennai aggregation point

    V1->>V1: Local train (Hyderabad contexts)
    V1->>V2: V2V weight exchange
    V2->>V1: V2V weight exchange
    V1->>HYD: Upload context models near junction
    HYD->>V1: Return city context models
    V1->>EXIT: Arrive / detect AT_EXIT_TOLL
    EXIT->>V1: Trigger cache filter + destination prefetch
    CHE-->>V1: Prefetch Chennai normal / monsoon / narrow-road models
    V1->>V1: Inter-city travel (retain destination cache)
    V1->>ENTRY: Arrive / detect entry
    ENTRY->>V1: Trigger destination activation
    V1->>V1: Activate Chennai monsoon (or best match)
    V1->>CHE: Upload / refresh after entry training
```

## Phase summary

1. **Initialization** — load JSON configs, create 10 vehicles, partition MNIST, empty caches.  
2. **Local training** — each vehicle updates only its private DataLoader.  
3. **V2V** — same-city peers blend weights if similarity ≥ threshold.  
4. **City aggregation** — FedAvg per `(city, environment)` at roadside points.  
5. **Mobility** — HYD_V1 route stages drive GPS events and cache actions; its complete Hyderabad departure cache remains protected, including normal/congestion fallbacks.  
6. **Context switching** — in Chennai, an exact Chennai context is preferred; otherwise an exact-environment Hyderabad model is activated before local training.  
7. **Reporting** — CSV, JSON, PNG, checkpoints, and console summary.
