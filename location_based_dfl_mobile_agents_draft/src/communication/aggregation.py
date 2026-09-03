"""City aggregation orchestration helpers."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

from src.entities.city_aggregation_point import CityAggregationPoint
from src.entities.model_cache import ModelContextKey
from src.entities.vehicle import Vehicle
from src.context.location_detector import LocationEventDetector
from src.utils.logging_utils import get_logger


def run_city_aggregation(
    vehicles: Dict[str, Vehicle],
    aggregation_points: Dict[str, CityAggregationPoint],
    location_detector: LocationEventDetector,
    round_idx: int,
    eval_loader=None,
    device=None,
) -> Dict[str, float]:
    """Aggregate nearby vehicle models per city and context.

    Returns a mapping of city -> average aggregated accuracy for the round.
    """
    log = get_logger()
    city_accuracies: Dict[str, float] = {}

    for city, agg_point in aggregation_points.items():
        # Group eligible vehicles by current environment.
        by_context: Dict[str, List[Dict]] = defaultdict(list)
        for vehicle in vehicles.values():
            if vehicle.current_city != city:
                continue
            if not vehicle.communication_available:
                continue
            near = location_detector.near_aggregation_point(
                vehicle.lat, vehicle.lon, city
            )
            # Same-city vehicles are eligible in this draft even if slightly outside
            # the tight aggregation radius, to keep the demo reliable.
            if not near and vehicle.home_city != city:
                continue

            by_context[vehicle.environment].append(
                {
                    "vehicle_id": vehicle.vehicle_id,
                    "state_dict": vehicle.export_weights(),
                    "sample_count": vehicle.samples_used_last_round
                    or len(vehicle.local_dataset),
                    "accuracy": vehicle.last_accuracy,
                }
            )

        context_accs: List[float] = []
        for environment, contributions in by_context.items():
            if len(contributions) < 1:
                continue
            key = ModelContextKey(city=city, environment=environment)
            record = agg_point.aggregate(contributions, key, round_idx)
            if record is None:
                continue
            if eval_loader is not None and device is not None:
                acc = agg_point.evaluate_record(record, eval_loader, device)
            else:
                acc = record.validation_accuracy
            context_accs.append(acc)

            # Distribute aggregated model back to eligible vehicles as cache entries.
            for vehicle in vehicles.values():
                if vehicle.current_city != city:
                    continue
                entry = agg_point.to_cached_entry(
                    record,
                    round_idx=round_idx,
                    similarity=0.9,
                    destination_relevance=1.0
                    if city == vehicle.destination_city
                    else 0.6,
                )
                accepted, reason = vehicle.cache.insert(entry, round_idx)
                log.info(
                    "[Round %s] %s city model %s -> %s (%s).",
                    round_idx,
                    city,
                    key.as_str(),
                    vehicle.vehicle_id,
                    reason if accepted else f"not cached: {reason}",
                )

            log.info(
                "[Round %s] %s aggregated context=%s from %s vehicles (acc=%.3f).",
                round_idx,
                agg_point.name,
                environment,
                len(contributions),
                acc,
            )

        city_accuracies[city] = (
            sum(context_accs) / len(context_accs) if context_accs else 0.0
        )

    return city_accuracies
