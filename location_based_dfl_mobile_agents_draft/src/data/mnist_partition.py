"""Non-IID MNIST partitioning for simulated vehicles."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms

from .context_transforms import get_context_transform


class MNISTContextDataset(Dataset):
    """MNIST subset that applies a context-specific image transform at read time."""

    def __init__(
        self,
        base_dataset: Dataset,
        indices: Sequence[int],
        environment: str = "normal_traffic",
    ) -> None:
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.environment = environment
        self.context_transform = get_context_transform(environment)

    def set_environment(self, environment: str) -> None:
        """Update the active environmental transform."""
        self.environment = environment
        self.context_transform = get_context_transform(environment)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image, label = self.base_dataset[self.indices[idx]]
        # torchvision MNIST with ToTensor yields [1, 28, 28] float tensor.
        image = self.context_transform(image)
        return image, label


class MNISTPartitionManager:
    """Creates non-IID digit partitions for all vehicles."""

    DOMINANT_DIGITS: Dict[str, List[int]] = {
        "HYD_V1": [0, 1],
        "HYD_V2": [1, 2],
        "CHE_V1": [2, 3],
        "CHE_V2": [3, 4],
        "DEL_V1": [4, 5],
        "DEL_V2": [5, 6],
        "BLR_V1": [6, 7],
        "BLR_V2": [7, 8],
        "KOL_V1": [8, 9],
        "KOL_V2": [9, 0],
    }

    def __init__(
        self,
        data_dir: Path,
        samples_per_vehicle: int = 600,
        minority_class_fraction: float = 0.15,
        seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.samples_per_vehicle = samples_per_vehicle
        self.minority_class_fraction = minority_class_fraction
        self.seed = seed
        self.generator = torch.Generator().manual_seed(seed)
        self.train_dataset: Optional[datasets.MNIST] = None
        self.test_dataset: Optional[datasets.MNIST] = None
        self.partitions: Dict[str, List[int]] = {}
        self.summary_rows: List[Dict] = []

    def download_and_load(self) -> None:
        """Download MNIST if needed and load train/test sets."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tensor_transform = transforms.ToTensor()
        self.train_dataset = datasets.MNIST(
            root=str(self.data_dir),
            train=True,
            download=True,
            transform=tensor_transform,
        )
        self.test_dataset = datasets.MNIST(
            root=str(self.data_dir),
            train=False,
            download=True,
            transform=tensor_transform,
        )

    def create_partitions(
        self,
        vehicle_specs: List[Dict],
    ) -> Dict[str, MNISTContextDataset]:
        """Create non-IID partitions and return context datasets per vehicle."""
        if self.train_dataset is None:
            self.download_and_load()
        assert self.train_dataset is not None

        labels = self.train_dataset.targets
        if not torch.is_tensor(labels):
            labels = torch.tensor(labels)
        else:
            labels = labels.detach().clone()
        digit_pools: Dict[int, List[int]] = {
            d: torch.where(labels == d)[0].tolist() for d in range(10)
        }
        for d in digit_pools:
            perm = torch.randperm(len(digit_pools[d]), generator=self.generator)
            digit_pools[d] = [digit_pools[d][i] for i in perm.tolist()]

        datasets_by_vehicle: Dict[str, MNISTContextDataset] = {}
        self.partitions = {}
        self.summary_rows = []

        for spec in vehicle_specs:
            vehicle_id = spec["vehicle_id"]
            city = spec["home_city"]
            dominant = list(spec.get("dominant_digits", self.DOMINANT_DIGITS[vehicle_id]))
            context = spec.get("initial_context", "normal_traffic")

            n_total = self.samples_per_vehicle
            n_minority = int(n_total * self.minority_class_fraction)
            n_dominant = n_total - n_minority
            per_dom = n_dominant // max(len(dominant), 1)

            selected: List[int] = []
            for digit in dominant:
                take = min(per_dom, len(digit_pools[digit]))
                selected.extend(digit_pools[digit][:take])
                digit_pools[digit] = digit_pools[digit][take:]

            remaining_needed = n_total - len(selected)
            other_digits = [d for d in range(10) if d not in dominant]
            per_other = max(1, remaining_needed // max(len(other_digits), 1))
            for digit in other_digits:
                if len(selected) >= n_total:
                    break
                take = min(per_other, len(digit_pools[digit]), n_total - len(selected))
                selected.extend(digit_pools[digit][:take])
                digit_pools[digit] = digit_pools[digit][take:]

            # Trim or top-up if needed.
            if len(selected) > n_total:
                selected = selected[:n_total]
            while len(selected) < n_total:
                for digit in range(10):
                    if digit_pools[digit]:
                        selected.append(digit_pools[digit].pop(0))
                        if len(selected) >= n_total:
                            break

            self.partitions[vehicle_id] = selected
            subset_labels = [int(labels[i].item()) for i in selected]
            counts = Counter(subset_labels)
            samples_per_digit = {str(d): counts.get(d, 0) for d in range(10)}

            self.summary_rows.append(
                {
                    "vehicle_id": vehicle_id,
                    "city": city,
                    "total_samples": len(selected),
                    "samples_per_digit": str(samples_per_digit),
                    "dominant_digits": str(dominant),
                    "initial_context": context,
                }
            )

            datasets_by_vehicle[vehicle_id] = MNISTContextDataset(
                self.train_dataset,
                selected,
                environment=context,
            )

        return datasets_by_vehicle

    def save_partition_summary(self, path: Path) -> None:
        """Write the data allocation summary CSV."""
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.summary_rows).to_csv(path, index=False)

    def get_eval_loader(
        self,
        batch_size: int = 256,
        max_samples: int = 2000,
    ) -> torch.utils.data.DataLoader:
        """Return a small evaluation loader from the MNIST test set."""
        if self.test_dataset is None:
            self.download_and_load()
        assert self.test_dataset is not None
        indices = list(range(min(max_samples, len(self.test_dataset))))
        subset = Subset(self.test_dataset, indices)
        return torch.utils.data.DataLoader(subset, batch_size=batch_size, shuffle=False)
