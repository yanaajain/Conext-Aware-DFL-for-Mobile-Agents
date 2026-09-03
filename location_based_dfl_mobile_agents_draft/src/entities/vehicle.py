"""Simulated vehicle agent with local training and model cache."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.mnist_partition import MNISTContextDataset
from src.entities.model_cache import CachedModelEntry, ModelCache, ModelContextKey
from src.models.mnist_cnn import SmallMNISTCNN
from src.utils.serialization import clone_state_dict_to_cpu


@dataclass
class ModelMetadata:
    """Metadata describing the vehicle's current local model."""

    city: str
    environment: str
    model_version: int
    training_sample_count: int
    validation_accuracy: float
    last_update_round: int
    source_id: str


@dataclass
class Vehicle:
    """One simulated mobile agent participating in decentralized FL."""

    vehicle_id: str
    home_city: str
    current_city: str
    destination_city: str
    lat: float
    lon: float
    environment: str
    travelling: bool
    communication_available: bool
    local_dataset: MNISTContextDataset
    device: torch.device
    model: SmallMNISTCNN = field(init=False)
    model_version: int = 1
    last_update_round: int = 0
    cache: ModelCache = field(default_factory=ModelCache)
    communication_history: List[Dict[str, Any]] = field(default_factory=list)
    route_stages: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Optional[ModelMetadata] = None
    previous_lat: float = 0.0
    previous_lon: float = 0.0
    last_loss: float = 0.0
    last_accuracy: float = 0.0
    samples_used_last_round: int = 0

    def __post_init__(self) -> None:
        self.model = SmallMNISTCNN().to(self.device)
        self.previous_lat = self.lat
        self.previous_lon = self.lon
        self.metadata = ModelMetadata(
            city=self.current_city,
            environment=self.environment,
            model_version=self.model_version,
            training_sample_count=len(self.local_dataset),
            validation_accuracy=0.0,
            last_update_round=0,
            source_id=self.vehicle_id,
        )

    def update_position(self, lat: float, lon: float, city: str, environment: str) -> None:
        """Update GPS coordinates, city, and environmental context."""
        self.previous_lat = self.lat
        self.previous_lon = self.lon
        self.lat = lat
        self.lon = lon
        self.current_city = city
        self.environment = environment
        self.local_dataset.set_environment(environment)

    def apply_route_stage(self, round_idx: int) -> Optional[Dict[str, Any]]:
        """Apply configured route stage for the given round, if any."""
        for stage in self.route_stages:
            if int(stage.get("round", -1)) == round_idx:
                self.update_position(
                    lat=float(stage["lat"]),
                    lon=float(stage["lon"]),
                    city=str(stage["city"]),
                    environment=str(stage["context"]),
                )
                return stage
        return None

    def train_local(
        self,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        round_idx: int,
    ) -> Dict[str, float]:
        """Train the local CNN on the vehicle's private MNIST partition."""
        self.model.train()
        loader = DataLoader(self.local_dataset, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        correct = 0
        total = 0
        for _ in range(epochs):
            for images, labels in loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                total_loss += float(loss.item()) * images.size(0)
                preds = outputs.argmax(dim=1)
                correct += int((preds == labels).sum().item())
                total += int(images.size(0))

        avg_loss = total_loss / max(total, 1)
        accuracy = correct / max(total, 1)
        self.model_version += 1
        self.last_update_round = round_idx
        self.last_loss = avg_loss
        self.last_accuracy = accuracy
        self.samples_used_last_round = total
        self.metadata = ModelMetadata(
            city=self.current_city,
            environment=self.environment,
            model_version=self.model_version,
            training_sample_count=total,
            validation_accuracy=accuracy,
            last_update_round=round_idx,
            source_id=self.vehicle_id,
        )
        return {"loss": avg_loss, "accuracy": accuracy, "samples": float(total)}

    def evaluate(self, eval_loader: DataLoader) -> float:
        """Evaluate the active local model on a shared eval loader."""
        self.model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in eval_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                outputs = self.model(images)
                preds = outputs.argmax(dim=1)
                correct += int((preds == labels).sum().item())
                total += int(images.size(0))
        return correct / max(total, 1)

    def export_weights(self) -> Dict[str, torch.Tensor]:
        """Export a CPU clone of the local model weights."""
        return clone_state_dict_to_cpu(self.model.state_dict())

    def load_weights(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """Load weights onto the local model (device-aware)."""
        self.model.load_state_dict(clone_state_dict_to_cpu(state_dict))
        self.model.to(self.device)

    def blend_weights(
        self,
        sender_weights: Dict[str, torch.Tensor],
        alpha: float,
    ) -> None:
        """Weighted average of receiver (self) and sender weights."""
        local = self.export_weights()
        blended: Dict[str, torch.Tensor] = {}
        for key in local:
            blended[key] = alpha * local[key] + (1.0 - alpha) * sender_weights[key].cpu()
        self.load_weights(blended)
        self.model_version += 1

    def cache_own_context_model(self, round_idx: int, similarity: float = 1.0) -> None:
        """Store a snapshot of the current local model in the cache."""
        key = ModelContextKey(city=self.current_city, environment=self.environment)
        entry = CachedModelEntry(
            context_key=key,
            state_dict=self.export_weights(),
            source_id=self.vehicle_id,
            source_type="local",
            model_version=self.model_version,
            received_round=round_idx,
            last_used_round=round_idx,
            training_sample_count=self.samples_used_last_round or len(self.local_dataset),
            validation_accuracy=self.last_accuracy,
            context_similarity=similarity,
            staleness_score=0.0,
            destination_relevance=1.0 if self.current_city == self.destination_city else 0.5,
        )
        self.cache.insert(entry, round_idx)

    def activate_cached_model(
        self,
        entry: CachedModelEntry,
        blend_alpha: float = 0.5,
    ) -> None:
        """Activate a cached model by blending into or replacing local weights."""
        self.blend_weights(entry.state_dict, alpha=blend_alpha)
        self.environment = entry.context_key.environment
        if entry.context_key.city != "Intercity":
            # Keep current_city under mobility control; only sync env from cache.
            pass
        entry.last_used_round = self.last_update_round
