"""City-level aggregation points for context-specific FedAvg."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from src.entities.model_cache import CachedModelEntry, ModelContextKey
from src.models.mnist_cnn import SmallMNISTCNN
from src.utils.serialization import clone_state_dict_to_cpu


@dataclass
class CityModelRecord:
    """One context-specific aggregated city model."""

    context_key: ModelContextKey
    state_dict: Dict[str, torch.Tensor]
    model_version: int
    sample_count: int
    validation_accuracy: float
    updated_round: int
    contributors: List[str] = field(default_factory=list)


@dataclass
class CityAggregationPoint:
    """Simulated roadside / junction aggregation point for one city."""

    city: str
    name: str
    lat: float
    lon: float
    registry: Dict[ModelContextKey, CityModelRecord] = field(default_factory=dict)

    def aggregate(
        self,
        contributions: List[Dict],
        context_key: ModelContextKey,
        round_idx: int,
        eval_fn=None,
    ) -> Optional[CityModelRecord]:
        """Weighted FedAvg over eligible vehicle contributions for one context.

        Each contribution dict must contain:
            - vehicle_id: str
            - state_dict: Dict[str, Tensor]
            - sample_count: int
            - accuracy: float
        """
        if not contributions:
            return None

        total_n = sum(max(int(c["sample_count"]), 1) for c in contributions)
        keys = contributions[0]["state_dict"].keys()
        aggregated: Dict[str, torch.Tensor] = {}
        for key in keys:
            weighted_sum = None
            for contrib in contributions:
                weight = max(int(contrib["sample_count"]), 1) / total_n
                tensor = contrib["state_dict"][key].float().cpu()
                term = weight * tensor
                weighted_sum = term if weighted_sum is None else weighted_sum + term
            aggregated[key] = weighted_sum  # type: ignore[assignment]

        aggregated = clone_state_dict_to_cpu(aggregated)
        avg_acc = sum(float(c["accuracy"]) for c in contributions) / len(contributions)
        version = 1
        if context_key in self.registry:
            version = self.registry[context_key].model_version + 1

        record = CityModelRecord(
            context_key=context_key,
            state_dict=aggregated,
            model_version=version,
            sample_count=total_n,
            validation_accuracy=avg_acc,
            updated_round=round_idx,
            contributors=[str(c["vehicle_id"]) for c in contributions],
        )
        self.registry[context_key] = record
        return record

    def get_models_for_prefetch(
        self,
        environments: List[str],
    ) -> List[Tuple[ModelContextKey, CityModelRecord]]:
        """Return city models matching requested destination environments."""
        results: List[Tuple[ModelContextKey, CityModelRecord]] = []
        for env in environments:
            key = ModelContextKey(city=self.city, environment=env)
            if key in self.registry:
                results.append((key, self.registry[key]))
        # Fallback: any registered models for this city.
        if not results:
            results = [(k, v) for k, v in self.registry.items() if k.city == self.city]
        return results

    def to_cached_entry(
        self,
        record: CityModelRecord,
        round_idx: int,
        similarity: float,
        destination_relevance: float,
    ) -> CachedModelEntry:
        """Convert a city model record into a vehicle cache entry."""
        return CachedModelEntry(
            context_key=record.context_key,
            state_dict=clone_state_dict_to_cpu(record.state_dict),
            source_id=self.name,
            source_type="city_aggregation",
            model_version=record.model_version,
            received_round=round_idx,
            last_used_round=round_idx,
            training_sample_count=record.sample_count,
            validation_accuracy=record.validation_accuracy,
            context_similarity=similarity,
            staleness_score=0.0,
            destination_relevance=destination_relevance,
        )

    def evaluate_record(self, record: CityModelRecord, eval_loader, device: torch.device) -> float:
        """Evaluate a city model on an eval loader."""
        model = SmallMNISTCNN().to(device)
        model.load_state_dict(record.state_dict)
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in eval_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                preds = outputs.argmax(dim=1)
                correct += int((preds == labels).sum().item())
                total += int(images.size(0))
        acc = correct / max(total, 1)
        record.validation_accuracy = acc
        return acc
