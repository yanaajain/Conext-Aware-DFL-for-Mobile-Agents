"""Hyderabad-to-Chennai transition scenario helpers."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from src.context.context_similarity import ContextSimilarityCalculator
from src.context.location_detector import LocationEvent, LocationEventDetector
from src.entities.city_aggregation_point import CityAggregationPoint
from src.entities.model_cache import CachedModelEntry, ModelContextKey
from src.entities.vehicle import Vehicle
from src.utils.logging_utils import get_logger
from src.utils.metrics import MetricsTracker


CHENNAI_PREFETCH_ENVIRONMENTS = [
    "normal_traffic",
    "monsoon",
    "narrow_roads",
]

# Keep the most likely destination conditions available alongside the source
# fallbacks. Other cached models may still be evicted by the utility policy.
PINNED_DESTINATION_ENVIRONMENTS = {
    "normal_traffic",
    "monsoon",
}


def _activation_reason(
    entry: CachedModelEntry,
    target_city: str,
    target_environment: str,
) -> str:
    """Explain whether selection was destination-specific or cross-city reuse."""
    if (
        entry.context_key.city == target_city
        and entry.context_key.environment == target_environment
    ):
        return "Exact destination-city and environment match from the preloaded cache."
    if entry.context_key.environment == target_environment:
        return (
            f"Exact {target_environment} environment match reused from "
            f"{entry.context_key.city}; no from-scratch retraining was required."
        )
    return (
        "No exact environment model was available; selected the highest-utility "
        "destination-relevant cached model."
    )


def _activate_for_observed_context(
    vehicle: Vehicle,
    target_city: str,
    observed_environment: str,
    round_idx: int,
    blend_alpha: float = 0.3,
) -> Optional[Tuple[str, str]]:
    """Warm-start the vehicle from the best preloaded model for what it observes."""
    best = vehicle.cache.best_for_context(
        target_city,
        observed_environment,
        round_idx,
    )
    if best is None:
        return None

    vehicle.activate_cached_model(best, blend_alpha=blend_alpha)
    # Environment describes current observations, while the selected weights
    # may legitimately have been learned in another city.
    vehicle.environment = observed_environment
    vehicle.local_dataset.set_environment(observed_environment)
    return (
        best.context_key.as_str(),
        _activation_reason(best, target_city, observed_environment),
    )


def ensure_seed_city_models(
    aggregation_points: Dict[str, CityAggregationPoint],
    vehicles: Dict[str, Vehicle],
    round_idx: int,
) -> None:
    """Ensure destination cities have at least the models needed for prefetch.

    Uses resident vehicle weights as seed contributors when a context registry
    entry is missing so toll-gate prefetch always has something to offer.
    """
    che = aggregation_points["Chennai"]
    che_vehicles = [v for v in vehicles.values() if v.home_city == "Chennai"]
    for env in CHENNAI_PREFETCH_ENVIRONMENTS:
        key = ModelContextKey(city="Chennai", environment=env)
        if key in che.registry:
            continue
        # Prefer a vehicle currently in that environment; else any Chennai vehicle.
        contributors = [v for v in che_vehicles if v.environment == env] or che_vehicles
        if not contributors:
            continue
        contributions = [
            {
                "vehicle_id": v.vehicle_id,
                "state_dict": v.export_weights(),
                "sample_count": v.samples_used_last_round or len(v.local_dataset),
                "accuracy": v.last_accuracy,
            }
            for v in contributors[:2]
        ]
        che.aggregate(contributions, key, round_idx)

    hyd = aggregation_points["Hyderabad"]
    hyd_vehicles = [v for v in vehicles.values() if v.home_city == "Hyderabad"]
    for env in ["normal_traffic", "office_hour_congestion", "occasional_rain"]:
        key = ModelContextKey(city="Hyderabad", environment=env)
        if key in hyd.registry:
            continue
        contributors = [v for v in hyd_vehicles if v.environment == env] or hyd_vehicles
        if not contributors:
            continue
        contributions = [
            {
                "vehicle_id": v.vehicle_id,
                "state_dict": v.export_weights(),
                "sample_count": v.samples_used_last_round or len(v.local_dataset),
                "accuracy": v.last_accuracy,
            }
            for v in contributors[:2]
        ]
        hyd.aggregate(contributions, key, round_idx)


def handle_hyd_v1_transition(
    vehicle: Vehicle,
    event: LocationEvent,
    round_idx: int,
    aggregation_points: Dict[str, CityAggregationPoint],
    vehicles: Dict[str, Vehicle],
    similarity_calculator: ContextSimilarityCalculator,
    metrics: MetricsTracker,
    number_of_rounds: int,
) -> Optional[Tuple[str, str]]:
    """Process HYD_V1 toll / city-entry events.

    Returns (activated_model_label, reason) when a destination model is activated.
    """
    log = get_logger()
    activated: Optional[Tuple[str, str]] = None

    if vehicle.vehicle_id != "HYD_V1":
        return None

    ensure_seed_city_models(aggregation_points, vehicles, round_idx)

    if event.event_type == "AT_EXIT_TOLL":
        msg = f"[Round {round_idx}] HYD_V1 detected Hyderabad exit toll gate."
        print(msg)
        log.info(msg)
        metrics.log_event(msg)

        # Upload relevant Hyderabad models.
        hyd = aggregation_points["Hyderabad"]
        for key, entry in list(vehicle.cache.entries.items()):
            if key.city != "Hyderabad":
                continue
            contributions = [
                {
                    "vehicle_id": vehicle.vehicle_id,
                    "state_dict": entry.state_dict,
                    "sample_count": entry.training_sample_count,
                    "accuracy": entry.validation_accuracy,
                }
            ]
            hyd.aggregate(contributions, key, round_idx)
            upload_msg = (
                f"[Round {round_idx}] HYD_V1 uploaded {key.as_str()} model."
            )
            print(upload_msg)
            log.info(upload_msg)
            metrics.log_event(upload_msg)

        # Also upload current local model.
        local_key = ModelContextKey(
            city="Hyderabad", environment=vehicle.environment
        )
        hyd.aggregate(
            [
                {
                    "vehicle_id": vehicle.vehicle_id,
                    "state_dict": vehicle.export_weights(),
                    "sample_count": vehicle.samples_used_last_round
                    or len(vehicle.local_dataset),
                    "accuracy": vehicle.last_accuracy,
                }
            ],
            local_key,
            round_idx,
        )

        # Preserve the complete source-city model bank carried at departure.
        # Normal-driving and office-congestion entries can then be reused as
        # cross-city fallbacks. Refreshes inherit the pin in ModelCache.insert.
        for key, entry in vehicle.cache.entries.items():
            if key.city == "Hyderabad":
                entry.is_pinned = True

        # A full protected source cache must not prevent destination prefetch.
        missing_destination_slots = sum(
            ModelContextKey(city="Chennai", environment=environment)
            not in vehicle.cache.entries
            for environment in CHENNAI_PREFETCH_ENVIRONMENTS
        )
        vehicle.cache.maximum_cache_size = max(
            vehicle.cache.maximum_cache_size,
            len(vehicle.cache.entries) + missing_destination_slots,
        )

        # Discard stale / low-relevance models.
        removed = vehicle.cache.purge_stale_and_irrelevant(round_idx)
        # Force at least one illustrative discard for the guide demo if needed.
        if not removed and len(vehicle.cache.entries) > 0:
            # Insert an intentionally stale dummy then purge.
            stale_key = ModelContextKey(city="Hyderabad", environment="old_city_narrow_roads")
            if stale_key not in vehicle.cache.entries:
                donor = next(iter(vehicle.cache.entries.values()))
                stale_entry = CachedModelEntry(
                    context_key=stale_key,
                    state_dict=donor.state_dict,
                    source_id="demo_stale",
                    source_type="v2v",
                    model_version=1,
                    received_round=max(0, round_idx - 10),
                    last_used_round=0,
                    training_sample_count=10,
                    validation_accuracy=0.1,
                    context_similarity=0.1,
                    staleness_score=10.0,
                    destination_relevance=0.05,
                )
                vehicle.cache.entries[stale_key] = stale_entry
            removed = vehicle.cache.purge_stale_and_irrelevant(round_idx)

        for msg in removed:
            full = f"[Round {round_idx}] {msg}."
            # Avoid double period if message already ends with period logic
            if not full.endswith(".."):
                pass
            print(full.replace("..", "."))
            log.info(full)
            metrics.log_event(full)
            metrics.hyd_v1_discarded.append(msg)

        # Prefetch Chennai models.
        che = aggregation_points["Chennai"]
        prefetched = che.get_models_for_prefetch(CHENNAI_PREFETCH_ENVIRONMENTS)
        phase = round_idx / max(number_of_rounds - 1, 1)
        for key, record in prefetched:
            breakdown = similarity_calculator.score(
                receiver_city="Hyderabad",
                receiver_environment=vehicle.environment,
                receiver_lat=vehicle.lat,
                receiver_lon=vehicle.lon,
                receiver_destination="Chennai",
                sender_city="Chennai",
                sender_environment=key.environment,
                sender_lat=che.lat,
                sender_lon=che.lon,
                model_age_rounds=0,
                max_age=number_of_rounds,
                receiver_round_phase=phase,
                sender_round_phase=phase,
            )
            entry = che.to_cached_entry(
                record,
                round_idx=round_idx,
                similarity=breakdown.total,
                destination_relevance=breakdown.destination_similarity,
            )
            if key.environment in PINNED_DESTINATION_ENVIRONMENTS:
                entry.is_pinned = True
            accepted, reason = vehicle.cache.insert(entry, round_idx)
            if accepted:
                accept_msg = (
                    f"[Round {round_idx}] Cached model {key.as_str()} "
                    f"accepted with similarity {breakdown.total:.2f}."
                )
                print(accept_msg)
                log.info(accept_msg)
                metrics.log_event(accept_msg)

    if event.event_type == "APPROACHING_DESTINATION":
        msg = f"[Round {round_idx}] HYD_V1 approaching Chennai."
        print(msg)
        log.info(msg)
        metrics.log_event(msg)
        # Refresh destination models before entry.
        che = aggregation_points["Chennai"]
        for key, record in che.get_models_for_prefetch(CHENNAI_PREFETCH_ENVIRONMENTS):
            entry = che.to_cached_entry(
                record,
                round_idx=round_idx,
                similarity=0.9,
                destination_relevance=1.0,
            )
            if key.environment in PINNED_DESTINATION_ENVIRONMENTS:
                entry.is_pinned = True
            vehicle.cache.insert(entry, round_idx)

    if event.event_type in {"AT_ENTRY_TOLL", "ENTERED_CITY"}:
        if event.event_type == "AT_ENTRY_TOLL":
            msg = f"[Round {round_idx}] HYD_V1 detected Chennai entry toll gate."
            print(msg)
            log.info(msg)
            metrics.log_event(msg)

        if metrics.activated_model is None:
            if metrics.hyd_v1_accuracy_before_chennai is None:
                metrics.hyd_v1_accuracy_before_chennai = vehicle.last_accuracy

            enter_msg = f"[Round {round_idx}] HYD_V1 entered Chennai."
            print(enter_msg)
            log.info(enter_msg)
            metrics.log_event(enter_msg)

            vehicle.current_city = "Chennai"
            observed_environment = vehicle.environment
            selection = _activate_for_observed_context(
                vehicle,
                target_city="Chennai",
                observed_environment=observed_environment,
                round_idx=round_idx,
            )

            if selection is not None:
                label, reason = selection
                act_msg = (
                    f"[Round {round_idx}] {label} cached model activated."
                )
                print(act_msg)
                log.info(act_msg)
                metrics.log_event(act_msg)
                metrics.activated_model = label
                metrics.activation_reason = reason
                activated = (label, reason)

    # After entry, react to every observed context change before local training.
    # An exact environment match from Hyderabad is deliberately allowed when a
    # Chennai-specific model is unavailable.
    if (
        vehicle.current_city == "Chennai"
        and metrics.activated_model is not None
        and event.event_type == "INSIDE_CITY"
        and vehicle.metadata is not None
        and vehicle.metadata.environment != vehicle.environment
    ):
        observed_environment = vehicle.environment
        selection = _activate_for_observed_context(
            vehicle,
            target_city="Chennai",
            observed_environment=observed_environment,
            round_idx=round_idx,
        )
        if selection is not None:
            label, reason = selection
            msg = (
                f"[Round {round_idx}] Context changed to {observed_environment}; "
                f"preloaded {label} model activated before local training."
            )
            print(msg)
            log.info(msg)
            metrics.log_event(msg)
            activated = (label, reason)

    return activated
