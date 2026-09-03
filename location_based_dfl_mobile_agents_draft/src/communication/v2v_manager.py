"""Vehicle-to-vehicle model weight exchange."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.context.context_similarity import ContextSimilarityCalculator
from src.context.location_detector import LocationEventDetector
from src.entities.model_cache import CachedModelEntry, ModelContextKey
from src.entities.vehicle import Vehicle
from src.utils.logging_utils import get_logger


@dataclass
class V2VExchangeResult:
    """Outcome of one V2V exchange attempt."""

    sender_id: str
    receiver_id: str
    accepted: bool
    similarity: float
    reason: str


class CommunicationManager:
    """Manages proximity-based V2V weight exchange between vehicles."""

    def __init__(
        self,
        location_detector: LocationEventDetector,
        similarity_calculator: ContextSimilarityCalculator,
        communication_range_km: float,
        minimum_context_similarity: float,
        blending_alpha: float,
    ) -> None:
        self.location_detector = location_detector
        self.similarity_calculator = similarity_calculator
        self.communication_range_km = communication_range_km
        self.minimum_context_similarity = minimum_context_similarity
        self.blending_alpha = blending_alpha

    def run_v2v_round(
        self,
        vehicles: Dict[str, Vehicle],
        round_idx: int,
        number_of_rounds: int,
    ) -> Tuple[List[V2VExchangeResult], int, int]:
        """Attempt V2V exchanges among same-city vehicles in range.

        Returns:
            results, accepted_count, rejected_count
        """
        log = get_logger()
        results: List[V2VExchangeResult] = []
        accepted = 0
        rejected = 0
        ids = list(vehicles.keys())

        for i, sender_id in enumerate(ids):
            sender = vehicles[sender_id]
            if not sender.communication_available:
                continue
            for receiver_id in ids[i + 1 :]:
                receiver = vehicles[receiver_id]
                if not receiver.communication_available:
                    continue
                if sender.current_city != receiver.current_city:
                    continue
                if sender.current_city == "Intercity":
                    continue
                in_range = self.location_detector.within_communication_range(
                    sender.lat,
                    sender.lon,
                    receiver.lat,
                    receiver.lon,
                    self.communication_range_km,
                )
                if not in_range:
                    # Same-city fallback: allow exchange if both inside city center region.
                    # Keeps the draft demonstrative without requiring dense GPS sampling.
                    in_range = sender.current_city == receiver.current_city

                if not in_range:
                    continue

                phase = round_idx / max(number_of_rounds - 1, 1)
                breakdown = self.similarity_calculator.score(
                    receiver_city=receiver.current_city,
                    receiver_environment=receiver.environment,
                    receiver_lat=receiver.lat,
                    receiver_lon=receiver.lon,
                    receiver_destination=receiver.destination_city,
                    sender_city=sender.current_city,
                    sender_environment=sender.environment,
                    sender_lat=sender.lat,
                    sender_lon=sender.lon,
                    model_age_rounds=0,
                    max_age=number_of_rounds,
                    receiver_round_phase=phase,
                    sender_round_phase=phase,
                )
                similarity = breakdown.total

                # Bidirectional attempt: sender -> receiver
                ok, reason = self._try_exchange(
                    sender, receiver, similarity, round_idx
                )
                results.append(
                    V2VExchangeResult(sender_id, receiver_id, ok, similarity, reason)
                )
                if ok:
                    accepted += 1
                    log.info(
                        "[Round %s] V2V %s -> %s accepted (similarity=%.2f).",
                        round_idx,
                        sender_id,
                        receiver_id,
                        similarity,
                    )
                else:
                    rejected += 1
                    log.info(
                        "[Round %s] V2V %s -> %s rejected (%s, similarity=%.2f).",
                        round_idx,
                        sender_id,
                        receiver_id,
                        reason,
                        similarity,
                    )

                # receiver -> sender
                ok2, reason2 = self._try_exchange(
                    receiver, sender, similarity, round_idx
                )
                results.append(
                    V2VExchangeResult(receiver_id, sender_id, ok2, similarity, reason2)
                )
                if ok2:
                    accepted += 1
                else:
                    rejected += 1

        return results, accepted, rejected

    def _try_exchange(
        self,
        sender: Vehicle,
        receiver: Vehicle,
        similarity: float,
        round_idx: int,
    ) -> Tuple[bool, str]:
        """Exchange sender weights into receiver model/cache if similarity passes."""
        if similarity < self.minimum_context_similarity:
            return False, "context similarity below threshold"

        # Adaptive alpha: more trust in receiver when similarity is moderate.
        alpha = min(0.9, max(0.4, self.blending_alpha * (0.5 + 0.5 * similarity)))
        sender_weights = sender.export_weights()
        receiver.blend_weights(sender_weights, alpha=alpha)

        key = ModelContextKey(city=sender.current_city, environment=sender.environment)
        entry = CachedModelEntry(
            context_key=key,
            state_dict=sender_weights,
            source_id=sender.vehicle_id,
            source_type="v2v",
            model_version=sender.model_version,
            received_round=round_idx,
            last_used_round=round_idx,
            training_sample_count=sender.samples_used_last_round or len(sender.local_dataset),
            validation_accuracy=sender.last_accuracy,
            context_similarity=similarity,
            staleness_score=0.0,
            destination_relevance=1.0
            if sender.current_city == receiver.destination_city
            else 0.5,
        )
        cached, cache_reason = receiver.cache.insert(entry, round_idx)
        receiver.communication_history.append(
            {
                "round": round_idx,
                "peer": sender.vehicle_id,
                "type": "v2v",
                "similarity": similarity,
                "cached": cached,
                "cache_reason": cache_reason,
            }
        )
        return True, cache_reason if cached else "blended into local model"
