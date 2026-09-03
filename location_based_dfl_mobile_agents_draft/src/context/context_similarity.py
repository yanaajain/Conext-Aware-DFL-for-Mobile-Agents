"""Interpretable weighted context-similarity scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class SimilarityBreakdown:
    """Component-wise explanation of a context similarity score."""

    location_similarity: float
    environment_similarity: float
    time_similarity: float
    freshness_similarity: float
    destination_similarity: float
    total: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "location": self.location_similarity,
            "environment": self.environment_similarity,
            "time": self.time_similarity,
            "freshness": self.freshness_similarity,
            "destination": self.destination_similarity,
            "total": self.total,
        }


class ContextSimilarityCalculator:
    """Compute interpretable context similarity in [0, 1].

    Default weights (must sum to 1):
        location=0.30, environment=0.30, time=0.10,
        freshness=0.15, destination=0.15

    Component meanings:
        - location: same city / nearby GPS region
        - environment: matching environmental context labels
        - time: approximate time-of-day / round-phase alignment
        - freshness: younger models score higher
        - destination: relevance of the model city to the receiver destination
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None) -> None:
        self.weights = weights or {
            "location": 0.30,
            "environment": 0.30,
            "time": 0.10,
            "freshness": 0.15,
            "destination": 0.15,
        }
        total_w = sum(self.weights.values())
        if abs(total_w - 1.0) > 1e-6:
            raise ValueError(f"Context similarity weights must sum to 1, got {total_w}")

    @staticmethod
    def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Approximate great-circle distance in kilometers."""
        from math import asin, cos, radians, sin, sqrt

        r = 6371.0
        dlat = radians(lat2 - lat1)
        dlon = radians(lon2 - lon1)
        a = (
            sin(dlat / 2) ** 2
            + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
        )
        return 2 * r * asin(sqrt(a))

    def score(
        self,
        receiver_city: str,
        receiver_environment: str,
        receiver_lat: float,
        receiver_lon: float,
        receiver_destination: str,
        sender_city: str,
        sender_environment: str,
        sender_lat: float,
        sender_lon: float,
        model_age_rounds: int,
        max_age: int = 8,
        receiver_round_phase: float = 0.5,
        sender_round_phase: float = 0.5,
    ) -> SimilarityBreakdown:
        """Compute weighted context similarity with component breakdown."""
        # Location similarity
        if receiver_city == sender_city and receiver_city != "Intercity":
            location_sim = 1.0
        else:
            distance = self._haversine_km(
                receiver_lat, receiver_lon, sender_lat, sender_lon
            )
            location_sim = max(0.0, 1.0 - distance / 1500.0)

        # Environment similarity
        if receiver_environment == sender_environment:
            environment_sim = 1.0
        elif self._related_environments(receiver_environment, sender_environment):
            environment_sim = 0.6
        else:
            environment_sim = 0.2

        # Time-of-day / phase similarity (simulated via round phase in [0, 1])
        time_sim = 1.0 - abs(receiver_round_phase - sender_round_phase)

        # Freshness
        freshness_sim = 1.0 - min(1.0, max(0, model_age_rounds) / max(max_age, 1))

        # Destination relevance
        if sender_city == receiver_destination:
            destination_sim = 1.0
        elif sender_city == receiver_city:
            destination_sim = 0.7
        else:
            destination_sim = 0.2

        total = (
            self.weights["location"] * location_sim
            + self.weights["environment"] * environment_sim
            + self.weights["time"] * time_sim
            + self.weights["freshness"] * freshness_sim
            + self.weights["destination"] * destination_sim
        )
        total = float(max(0.0, min(1.0, total)))

        return SimilarityBreakdown(
            location_similarity=location_sim,
            environment_similarity=environment_sim,
            time_similarity=time_sim,
            freshness_similarity=freshness_sim,
            destination_similarity=destination_sim,
            total=total,
        )

    @staticmethod
    def _related_environments(a: str, b: str) -> bool:
        """Return True if two environments belong to a related family."""
        rain = {"occasional_rain", "frequent_rain", "moderate_rain", "monsoon", "monsoon_rain", "waterlogging"}
        fog = {"fog", "reduced_visibility", "pollution_low_visibility"}
        congestion = {
            "office_hour_congestion",
            "dense_traffic",
            "slow_moving_traffic",
            "hitech_city_traffic",
            "normal_traffic",
        }
        narrow = {"narrow_roads", "old_city_narrow_roads"}
        construction = {"frequent_diversions", "urban_road_construction"}
        families = [rain, fog, congestion, narrow, construction]
        return any(a in family and b in family for family in families)
