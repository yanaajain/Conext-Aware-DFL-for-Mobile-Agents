"""Organise MNIST partitions by the six simulation conditions from slide 13.

The conditions are distribution-shift analogies, not labels contained in
MNIST.  Raw images stay in the shared MNIST dataset; this module writes a
manifest of image indices and counts how many images are used under each
configured condition, without copying image files.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import pandas as pd


# Canonical categories used by the Review 2, slide 13 MNIST analogy.
WEATHER_CONDITIONS = (
    "normal_dry",
    "rain_waterlogging",
    "fog_pollution",
    "congestion",
    "narrow_roads",
    "diversions_construction",
)

# Detailed route/profile contexts are folded into the six slide categories.
CONTEXT_TO_WEATHER_CONDITION: Dict[str, str] = {
    "normal_traffic": "normal_dry",
    "dry_visibility": "normal_dry",
    "dry_conditions": "normal_dry",
    "mixed_urban_traffic": "normal_dry",
    "occasional_rain": "rain_waterlogging",
    "frequent_rain": "rain_waterlogging",
    "moderate_rain": "rain_waterlogging",
    "monsoon": "rain_waterlogging",
    "monsoon_rain": "rain_waterlogging",
    "waterlogging": "rain_waterlogging",
    "fog": "fog_pollution",
    "reduced_visibility": "fog_pollution",
    "pollution_low_visibility": "fog_pollution",
    "office_hour_congestion": "congestion",
    "dense_traffic": "congestion",
    "slow_moving_traffic": "congestion",
    "hitech_city_traffic": "congestion",
    "narrow_roads": "narrow_roads",
    "old_city_narrow_roads": "narrow_roads",
    "frequent_diversions": "diversions_construction",
    "urban_road_construction": "diversions_construction",
}


def weather_condition_for(context: str) -> str:
    """Return the canonical slide-13 condition for a configured context."""
    key = str(context).strip().lower()
    try:
        return CONTEXT_TO_WEATHER_CONDITION[key]
    except KeyError as exc:
        known = ", ".join(sorted(CONTEXT_TO_WEATHER_CONDITION))
        raise ValueError(
            f"Context {context!r} has no weather-condition mapping. Known: {known}"
        ) from exc


class WeatherConditionTracker:
    """Build image manifests and condition counts from simulation inputs.

    ``unique_image_count`` assigns every private image to the vehicle's
    initial condition exactly once. ``simulation_image_exposures`` counts the
    images processed under each active route condition across all rounds.
    Therefore exposure counts can exceed the number of unique images.
    """

    def __init__(
        self,
        partitions: Mapping[str, Sequence[int]],
        vehicle_specs: Sequence[Mapping[str, Any]],
        labels: Sequence[Any],
        number_of_rounds: int,
    ) -> None:
        self.partitions = partitions
        self.vehicle_specs = list(vehicle_specs)
        self.labels = labels
        self.number_of_rounds = int(number_of_rounds)
        if self.number_of_rounds <= 0:
            raise ValueError("number_of_rounds must be positive")
        self._validate_inputs()

    def _validate_inputs(self) -> None:
        spec_ids = [str(spec["vehicle_id"]) for spec in self.vehicle_specs]
        if len(spec_ids) != len(set(spec_ids)):
            raise ValueError("vehicle_specs contains duplicate vehicle_id values")

        missing = sorted(set(spec_ids) - set(self.partitions))
        extra = sorted(set(self.partitions) - set(spec_ids))
        if missing or extra:
            raise ValueError(
                f"Partition/spec mismatch: missing partitions={missing}, extra={extra}"
            )

        # Fail before simulation if a configured context is not categorised.
        for spec in self.vehicle_specs:
            weather_condition_for(str(spec.get("initial_context", "normal_traffic")))
            for stage in spec.get("route_stages") or []:
                weather_condition_for(str(stage["context"]))

        all_indices = [int(index) for values in self.partitions.values() for index in values]
        if len(all_indices) != len(set(all_indices)):
            raise ValueError("MNIST image indices overlap between vehicle partitions")
        if all_indices and (min(all_indices) < 0 or max(all_indices) >= len(self.labels)):
            raise ValueError("A partition contains an out-of-range MNIST image index")

    def build_image_manifest(self) -> pd.DataFrame:
        """Return one row per unique image in the private vehicle partitions."""
        rows = []
        for spec in self.vehicle_specs:
            vehicle_id = str(spec["vehicle_id"])
            context = str(spec.get("initial_context", "normal_traffic"))
            condition = weather_condition_for(context)
            for image_index in self.partitions[vehicle_id]:
                label = self.labels[int(image_index)]
                digit = int(label.item()) if hasattr(label, "item") else int(label)
                rows.append(
                    {
                        "mnist_image_index": int(image_index),
                        "digit_label": digit,
                        "vehicle_id": vehicle_id,
                        "city": str(spec["home_city"]),
                        "source_context": context,
                        "weather_condition": condition,
                    }
                )

        return pd.DataFrame(
            rows,
            columns=[
                "mnist_image_index",
                "digit_label",
                "vehicle_id",
                "city",
                "source_context",
                "weather_condition",
            ],
        ).sort_values(["weather_condition", "vehicle_id", "mnist_image_index"])

    def _contexts_by_round(self, spec: Mapping[str, Any]) -> list[str]:
        current = str(spec.get("initial_context", "normal_traffic"))
        stages_by_round: Dict[int, str] = {}
        for stage in spec.get("route_stages") or []:
            round_idx = int(stage["round"])
            if round_idx < 0 or round_idx >= self.number_of_rounds:
                raise ValueError(
                    f"Vehicle {spec['vehicle_id']} has route stage outside the simulation: "
                    f"round={round_idx}"
                )
            if round_idx in stages_by_round:
                raise ValueError(
                    f"Vehicle {spec['vehicle_id']} has multiple route stages for round "
                    f"{round_idx}"
                )
            stages_by_round[round_idx] = str(stage["context"])

        contexts = []
        for round_idx in range(self.number_of_rounds):
            current = stages_by_round.get(round_idx, current)
            contexts.append(current)
        return contexts

    def build_condition_counts(self) -> pd.DataFrame:
        """Return unique-image and round-aware exposure counts per condition."""
        unique_counts: Counter[str] = Counter()
        exposure_counts: Counter[str] = Counter()
        vehicle_ids: Dict[str, set[str]] = defaultdict(set)
        context_names: Dict[str, set[str]] = defaultdict(set)

        for spec in self.vehicle_specs:
            vehicle_id = str(spec["vehicle_id"])
            image_count = len(self.partitions[vehicle_id])
            initial_context = str(spec.get("initial_context", "normal_traffic"))
            initial_condition = weather_condition_for(initial_context)
            unique_counts[initial_condition] += image_count
            vehicle_ids[initial_condition].add(vehicle_id)
            context_names[initial_condition].add(initial_context)

            for context in self._contexts_by_round(spec):
                condition = weather_condition_for(context)
                exposure_counts[condition] += image_count
                vehicle_ids[condition].add(vehicle_id)
                context_names[condition].add(context)

        rows = []
        for condition in WEATHER_CONDITIONS:
            rows.append(
                {
                    "weather_condition": condition,
                    "unique_image_count": unique_counts[condition],
                    "simulation_image_exposures": exposure_counts[condition],
                    "vehicle_count": len(vehicle_ids[condition]),
                    "vehicles": ";".join(sorted(vehicle_ids[condition])),
                    "configured_contexts": ";".join(sorted(context_names[condition])),
                }
            )
        return pd.DataFrame(rows)

    def save_reports(self, output_dir: Path) -> tuple[Path, Path]:
        """Write the dataset manifest and compact condition-count report."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = output_dir / "weather_condition_image_manifest.csv"
        counts_path = output_dir / "weather_condition_image_counts.csv"
        self.build_image_manifest().to_csv(manifest_path, index=False)
        self.build_condition_counts().to_csv(counts_path, index=False)
        return manifest_path, counts_path
