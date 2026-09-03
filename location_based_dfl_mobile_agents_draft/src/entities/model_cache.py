"""Model cache structures for context-specific weight storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from src.utils.serialization import clone_state_dict_to_cpu


@dataclass(frozen=True)
class ModelContextKey:
    """Immutable key identifying a city and environmental context."""

    city: str
    environment: str

    def as_str(self) -> str:
        """Human-readable context label."""
        return f"{self.city}-{self.environment}"


@dataclass
class CachedModelEntry:
    """One cached context-specific model with exchange metadata."""

    context_key: ModelContextKey
    state_dict: Dict[str, torch.Tensor]
    source_id: str
    source_type: str
    model_version: int
    received_round: int
    last_used_round: int
    training_sample_count: int
    validation_accuracy: float
    context_similarity: float
    staleness_score: float
    destination_relevance: float = 0.0
    is_pinned: bool = False

    def utility(
        self,
        current_round: int,
        max_staleness: int,
        weights: Optional[Dict[str, float]] = None,
    ) -> float:
        """Compute cache utility used for eviction decisions."""
        weights = weights or {
            "context_similarity": 0.35,
            "normalized_accuracy": 0.25,
            "freshness": 0.20,
            "destination_relevance": 0.20,
        }
        staleness = max(0, current_round - self.received_round)
        freshness = 1.0 - min(1.0, staleness / max(max_staleness, 1))
        return (
            weights["context_similarity"] * self.context_similarity
            + weights["normalized_accuracy"] * min(1.0, max(0.0, self.validation_accuracy))
            + weights["freshness"] * freshness
            + weights["destination_relevance"] * self.destination_relevance
        )


@dataclass
class ModelCache:
    """Bounded cache of context-specific models for one vehicle."""

    maximum_cache_size: int = 6
    maximum_staleness_rounds: int = 4
    minimum_relevance: float = 0.30
    utility_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "context_similarity": 0.35,
            "normalized_accuracy": 0.25,
            "freshness": 0.20,
            "destination_relevance": 0.20,
        }
    )
    entries: Dict[ModelContextKey, CachedModelEntry] = field(default_factory=dict)
    discarded_log: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.entries)

    def insert(self, entry: CachedModelEntry, current_round: int) -> Tuple[bool, str]:
        """Insert or replace a cached model, evicting low-utility entries if needed."""
        key = entry.context_key
        entry.state_dict = clone_state_dict_to_cpu(entry.state_dict)

        if key in self.entries:
            existing = self.entries[key]
            if entry.validation_accuracy >= existing.validation_accuracy or entry.model_version >= existing.model_version:
                # A refreshed copy of a protected fallback must remain protected.
                entry.is_pinned = entry.is_pinned or existing.is_pinned
                self.entries[key] = entry
                return True, f"replaced existing {key.as_str()}"
            return False, f"kept existing {key.as_str()} (higher quality)"

        if len(self.entries) >= self.maximum_cache_size:
            eviction_candidates = [
                key for key, cached in self.entries.items() if not cached.is_pinned
            ]
            if not eviction_candidates:
                return False, f"rejected {key.as_str()} (cache contains only pinned models)"
            victim_key = min(
                eviction_candidates,
                key=lambda k: self.entries[k].utility(
                    current_round, self.maximum_staleness_rounds, self.utility_weights
                ),
            )
            victim = self.entries[victim_key]
            new_util = entry.utility(
                current_round, self.maximum_staleness_rounds, self.utility_weights
            )
            old_util = victim.utility(
                current_round, self.maximum_staleness_rounds, self.utility_weights
            )
            if new_util <= old_util:
                return False, f"rejected {key.as_str()} (lower utility than cache victims)"
            del self.entries[victim_key]
            self.discarded_log.append(
                f"{victim_key.as_str()} discarded because cache full and lower utility"
            )

        self.entries[key] = entry
        return True, f"cached {key.as_str()}"

    def purge_stale_and_irrelevant(self, current_round: int) -> List[str]:
        """Remove models that exceed staleness or fall below relevance."""
        removed: List[str] = []
        for key, entry in list(self.entries.items()):
            if entry.is_pinned:
                continue
            staleness = current_round - entry.received_round
            entry.staleness_score = float(staleness)
            if staleness > self.maximum_staleness_rounds:
                del self.entries[key]
                msg = f"{key.as_str()} discarded because staleness exceeded threshold"
                removed.append(msg)
                self.discarded_log.append(msg)
            elif entry.context_similarity < self.minimum_relevance and entry.destination_relevance < self.minimum_relevance:
                del self.entries[key]
                msg = f"{key.as_str()} discarded because relevance below threshold"
                removed.append(msg)
                self.discarded_log.append(msg)
        return removed

    def best_for_context(
        self,
        city: str,
        environment: str,
        current_round: int,
    ) -> Optional[CachedModelEntry]:
        """Select the highest-utility model matching city/environment preference."""
        if not self.entries:
            return None

        preferred = ModelContextKey(city=city, environment=environment)
        if preferred in self.entries:
            entry = self.entries[preferred]
            entry.last_used_round = current_round
            return entry

        # Environmental behavior is reusable across cities. For example, a
        # Hyderabad office-congestion model is a better Chennai congestion
        # fallback than an unrelated Chennai monsoon model.
        environment_matches = [
            e
            for e in self.entries.values()
            if e.context_key.environment == environment
        ]
        if environment_matches:
            best = max(
                environment_matches,
                key=lambda e: e.utility(
                    current_round, self.maximum_staleness_rounds, self.utility_weights
                ),
            )
            best.last_used_round = current_round
            return best

        city_matches = [e for e in self.entries.values() if e.context_key.city == city]
        pool = city_matches if city_matches else list(self.entries.values())
        best = max(
            pool,
            key=lambda e: e.utility(
                current_round, self.maximum_staleness_rounds, self.utility_weights
            ),
        )
        best.last_used_round = current_round
        return best

    def list_labels(self) -> List[str]:
        """Return human-readable labels for all cached models."""
        return [key.as_str() for key in self.entries.keys()]
