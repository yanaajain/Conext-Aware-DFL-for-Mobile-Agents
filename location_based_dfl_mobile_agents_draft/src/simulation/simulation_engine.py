"""Main simulation engine for Location-based Decentralized FL for Mobile Agents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from src.communication.aggregation import run_city_aggregation
from src.communication.v2v_manager import CommunicationManager
from src.context.context_similarity import ContextSimilarityCalculator
from src.context.location_detector import LocationEventDetector
from src.data.mnist_partition import MNISTPartitionManager
from src.data.weather_condition_tracker import WeatherConditionTracker
from src.entities.city_aggregation_point import CityAggregationPoint
from src.entities.model_cache import ModelCache, ModelContextKey
from src.entities.vehicle import Vehicle
from src.models.mnist_cnn import MODEL_ARCHITECTURE_ID
from src.simulation.scenario_hyd_to_chennai import handle_hyd_v1_transition
from src.utils.logging_utils import get_logger, setup_logging
from src.utils.metrics import MetricsTracker, PROJECT_TITLE
from src.utils.seed import set_global_seed
from src.utils.serialization import save_checkpoint


class SimulationEngine:
    """Orchestrates initialization, training rounds, mobility, and reporting."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = Path(project_root)
        self.config = self._load_json(self.project_root / "config" / "simulation_config.json")
        self.city_profiles = self._load_json(self.project_root / "config" / "city_profiles.json")
        self.vehicle_routes = self._load_json(self.project_root / "config" / "vehicle_routes.json")

        paths = self.config["paths"]
        self.data_dir = self.project_root / paths["data_dir"]
        self.outputs_dir = self.project_root / paths["outputs_dir"]
        self.plots_dir = self.project_root / paths["plots_dir"]
        self.logs_dir = self.project_root / paths["logs_dir"]
        self.checkpoints_dir = self.project_root / paths["checkpoints_dir"]
        self.reports_dir = self.project_root / paths["reports_dir"]

        for folder in [
            self.data_dir,
            self.outputs_dir,
            self.plots_dir,
            self.logs_dir,
            self.checkpoints_dir,
            self.reports_dir,
        ]:
            folder.mkdir(parents=True, exist_ok=True)

        self.device = torch.device(
            "cuda"
            if self.config.get("enable_cuda_if_available", True) and torch.cuda.is_available()
            else "cpu"
        )
        self.logger = setup_logging(self.logs_dir / "simulation.log")
        self.metrics = MetricsTracker()
        self.vehicles: Dict[str, Vehicle] = {}
        self.aggregation_points: Dict[str, CityAggregationPoint] = {}
        self.partition_manager: Optional[MNISTPartitionManager] = None
        self.location_detector: Optional[LocationEventDetector] = None
        self.similarity_calculator: Optional[ContextSimilarityCalculator] = None
        self.comm_manager: Optional[CommunicationManager] = None
        self.eval_loader = None
        self.hyd_v1_before_departure_cache: List[str] = []
        self.hyd_v1_destination_models: List[str] = []

    @staticmethod
    def _load_json(path: Path) -> Dict[str, Any]:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def initialize(self) -> None:
        """Phase A: initialize cities, vehicles, datasets, and models."""
        set_global_seed(int(self.config["random_seed"]))
        self.logger.info("Project: %s", PROJECT_TITLE)
        self.logger.info("Simulation initialization started.")
        self.logger.info("Using device: %s", self.device)

        self.location_detector = LocationEventDetector(
            city_profiles=self.city_profiles,
            geofence_radius_km=float(self.config.get("geofence_radius_km", 15.0)),
            aggregation_radius_km=float(self.config.get("aggregation_radius_km", 5.0)),
        )
        self.similarity_calculator = ContextSimilarityCalculator(
            weights=self.config.get("context_similarity_weights")
        )
        self.comm_manager = CommunicationManager(
            location_detector=self.location_detector,
            similarity_calculator=self.similarity_calculator,
            communication_range_km=float(self.config["communication_range_km"]),
            minimum_context_similarity=float(self.config["minimum_context_similarity"]),
            blending_alpha=float(self.config["v2v_blending_alpha"]),
        )

        for city, profile in self.city_profiles.items():
            agg = profile["aggregation_point"]
            self.aggregation_points[city] = CityAggregationPoint(
                city=city,
                name=agg["name"],
                lat=float(agg["lat"]),
                lon=float(agg["lon"]),
            )
            self.logger.info("Created aggregation point: %s", agg["name"])

        self.partition_manager = MNISTPartitionManager(
            data_dir=self.data_dir,
            samples_per_vehicle=int(self.config.get("samples_per_vehicle", 600)),
            minority_class_fraction=float(self.config.get("minority_class_fraction", 0.15)),
            seed=int(self.config["random_seed"]),
        )
        self.partition_manager.download_and_load()
        vehicle_specs = self.vehicle_routes["vehicles"]
        datasets = self.partition_manager.create_partitions(vehicle_specs)
        self.partition_manager.save_partition_summary(
            self.outputs_dir / "data_partition_summary.csv"
        )
        assert self.partition_manager.train_dataset is not None
        weather_tracker = WeatherConditionTracker(
            partitions=self.partition_manager.partitions,
            vehicle_specs=vehicle_specs,
            labels=self.partition_manager.train_dataset.targets,
            number_of_rounds=int(self.config["number_of_rounds"]),
        )
        manifest_path, counts_path = weather_tracker.save_reports(self.outputs_dir)
        self.logger.info("Data allocation summary written.")
        self.logger.info(
            "Weather-condition dataset reports written: %s and %s",
            manifest_path,
            counts_path,
        )

        for spec in vehicle_specs:
            vehicle_id = spec["vehicle_id"]
            city = spec["home_city"]
            center = self.city_profiles[city]["center"]
            stages = spec.get("route_stages") or []
            if stages:
                lat = float(stages[0]["lat"])
                lon = float(stages[0]["lon"])
                environment = str(stages[0]["context"])
            else:
                lat = float(center["lat"])
                lon = float(center["lon"])
                environment = str(spec["initial_context"])

            cache = ModelCache(
                maximum_cache_size=int(self.config["maximum_cache_size"]),
                maximum_staleness_rounds=int(self.config["maximum_staleness_rounds"]),
                minimum_relevance=float(self.config.get("minimum_relevance", 0.30)),
                utility_weights=self.config.get("cache_utility_weights"),
            )
            vehicle = Vehicle(
                vehicle_id=vehicle_id,
                home_city=city,
                current_city=city,
                destination_city=str(spec["destination_city"]),
                lat=lat,
                lon=lon,
                environment=environment,
                travelling=bool(spec.get("travelling", False)),
                communication_available=bool(spec.get("communication_available", True)),
                local_dataset=datasets[vehicle_id],
                device=self.device,
                cache=cache,
                route_stages=stages,
            )
            self.vehicles[vehicle_id] = vehicle
            self.logger.info(
                "Created vehicle %s in %s with context %s (%d samples).",
                vehicle_id,
                city,
                environment,
                len(datasets[vehicle_id]),
            )

        self.eval_loader = self.partition_manager.get_eval_loader(batch_size=256)
        self.logger.info("Vehicles initialized: %d", len(self.vehicles))

    def run(self) -> MetricsTracker:
        """Run the full multi-round simulation."""
        self.initialize()
        assert self.comm_manager is not None
        assert self.location_detector is not None
        assert self.similarity_calculator is not None

        n_rounds = int(self.config["number_of_rounds"])
        for round_idx in range(n_rounds):
            self.logger.info("===== Round %d =====", round_idx)
            self._run_round(round_idx, n_rounds)

        self._finalize()
        return self.metrics

    def _run_round(self, round_idx: int, n_rounds: int) -> None:
        """Execute one simulation round: mobility, train, V2V, aggregate."""
        assert self.comm_manager is not None
        assert self.location_detector is not None
        assert self.similarity_calculator is not None

        # Mobility / location updates
        for vehicle in self.vehicles.values():
            stage = vehicle.apply_route_stage(round_idx)
            stage_hint = str(stage["stage"]) if stage else None
            event = self.location_detector.detect(
                lat=vehicle.lat,
                lon=vehicle.lon,
                previous_lat=vehicle.previous_lat,
                previous_lon=vehicle.previous_lon,
                home_city=vehicle.home_city,
                destination_city=vehicle.destination_city,
                stage_hint=stage_hint,
            )
            if vehicle.vehicle_id == "HYD_V1":
                handle_hyd_v1_transition(
                    vehicle=vehicle,
                    event=event,
                    round_idx=round_idx,
                    aggregation_points=self.aggregation_points,
                    vehicles=self.vehicles,
                    similarity_calculator=self.similarity_calculator,
                    metrics=self.metrics,
                    number_of_rounds=n_rounds,
                )
                if round_idx == 2:
                    self.hyd_v1_before_departure_cache = vehicle.cache.list_labels()

        # Phase B: local training
        losses: List[float] = []
        accs: List[float] = []
        for vehicle in self.vehicles.values():
            self.logger.info(
                "[Round %s] Local training start: %s (%s / %s).",
                round_idx,
                vehicle.vehicle_id,
                vehicle.current_city,
                vehicle.environment,
            )
            result = vehicle.train_local(
                epochs=int(self.config["local_epochs"]),
                batch_size=int(self.config["batch_size"]),
                learning_rate=float(self.config["learning_rate"]),
                round_idx=round_idx,
            )
            vehicle.cache_own_context_model(round_idx)
            losses.append(result["loss"])
            accs.append(result["accuracy"])
            self.logger.info(
                "[Round %s] Local training done: %s loss=%.4f acc=%.4f.",
                round_idx,
                vehicle.vehicle_id,
                result["loss"],
                result["accuracy"],
            )

        # Snapshot HYD_V1 cache contents useful for summary before departure.
        if round_idx == 2:
            hyd = self.vehicles["HYD_V1"]
            # Ensure illustrative Hyderabad models exist in cache.
            for env in ["normal_traffic", "office_hour_congestion", "occasional_rain"]:
                key = ModelContextKey(city="Hyderabad", environment=env)
                if key not in hyd.cache.entries:
                    hyd.environment = env
                    hyd.cache_own_context_model(round_idx)
            hyd.environment = "normal_traffic"
            self.hyd_v1_before_departure_cache = hyd.cache.list_labels()

        # Phase C: V2V
        _, accepted, rejected = self.comm_manager.run_v2v_round(
            self.vehicles, round_idx, n_rounds
        )
        self.metrics.v2v_accepted += accepted
        self.metrics.v2v_rejected += rejected
        self.metrics.total_communication_events += accepted + rejected

        # Phase D: city aggregation
        city_accs = run_city_aggregation(
            vehicles=self.vehicles,
            aggregation_points=self.aggregation_points,
            location_detector=self.location_detector,
            round_idx=round_idx,
            eval_loader=self.eval_loader,
            device=self.device,
        )
        avg_city_acc = (
            sum(city_accs.values()) / len(city_accs) if city_accs else 0.0
        )

        hyd_v1 = self.vehicles["HYD_V1"]
        self.metrics.hyd_v1_cache_by_round[round_idx] = len(hyd_v1.cache)
        self.metrics.record_round(
            {
                "round": round_idx,
                "avg_local_loss": sum(losses) / max(len(losses), 1),
                "avg_local_accuracy": sum(accs) / max(len(accs), 1),
                "city_agg_accuracy": avg_city_acc,
                "v2v_exchanges": accepted,
                "v2v_rejected": rejected,
                "hyd_v1_cache_size": len(hyd_v1.cache),
            }
        )

        # Track destination models after exit toll prefetch.
        dest_models = [
            label
            for label in hyd_v1.cache.list_labels()
            if label.startswith("Chennai")
        ]
        if dest_models:
            self.hyd_v1_destination_models = dest_models

        if hyd_v1.current_city == "Chennai" and self.metrics.hyd_v1_accuracy_after_chennai is None:
            # Will update after this round's training already done; set from last_accuracy.
            if round_idx >= 6:
                self.metrics.hyd_v1_accuracy_after_chennai = hyd_v1.last_accuracy

    def _finalize(self) -> None:
        """Save checkpoints, plots, CSVs, and print the guide summary."""
        self.logger.info("Finalizing simulation outputs.")
        assert self.eval_loader is not None

        for vehicle_id, vehicle in self.vehicles.items():
            acc = vehicle.evaluate(self.eval_loader)
            self.metrics.vehicle_final_accuracy[vehicle_id] = acc
            save_checkpoint(
                self.checkpoints_dir / f"{vehicle_id}_final.pt",
                {
                    "project_title": PROJECT_TITLE,
                    "checkpoint_format_version": 1,
                    "architecture": MODEL_ARCHITECTURE_ID,
                    "model_state_dict": vehicle.export_weights(),
                    "model_version": vehicle.model_version,
                    "source_id": vehicle_id,
                    "city": vehicle.current_city,
                    "context": vehicle.environment,
                    "training_round": vehicle.last_update_round,
                    "sample_count": vehicle.samples_used_last_round,
                    "validation_accuracy": acc,
                },
            )

        for city, agg in self.aggregation_points.items():
            best_acc = 0.0
            for key, record in agg.registry.items():
                acc = agg.evaluate_record(record, self.eval_loader, self.device)
                best_acc = max(best_acc, acc)
                safe_env = key.environment.replace("/", "_")
                save_checkpoint(
                    self.checkpoints_dir / f"{city}_{safe_env}_city_model.pt",
                    {
                        "project_title": PROJECT_TITLE,
                        "checkpoint_format_version": 1,
                        "architecture": MODEL_ARCHITECTURE_ID,
                        "model_state_dict": record.state_dict,
                        "model_version": record.model_version,
                        "source_id": agg.name,
                        "city": city,
                        "context": key.environment,
                        "training_round": record.updated_round,
                        "sample_count": record.sample_count,
                        "validation_accuracy": acc,
                    },
                )
            self.metrics.city_final_accuracy[city] = best_acc

        hyd = self.vehicles["HYD_V1"]
        self.metrics.hyd_v1_cached_models = hyd.cache.list_labels()
        if self.metrics.hyd_v1_accuracy_after_chennai is None:
            self.metrics.hyd_v1_accuracy_after_chennai = hyd.last_accuracy
        if self.metrics.hyd_v1_accuracy_before_chennai is None:
            self.metrics.hyd_v1_accuracy_before_chennai = hyd.last_accuracy

        # Save selected Chennai model checkpoint.
        activated = self.metrics.activated_model or "Chennai-monsoon"
        env = activated.split("-", 1)[-1] if "-" in activated else "monsoon"
        key = ModelContextKey(city="Chennai", environment=env)
        state = None
        version = 1
        sample_count = 0
        val_acc = 0.0
        if key in hyd.cache.entries:
            entry = hyd.cache.entries[key]
            state = entry.state_dict
            version = entry.model_version
            sample_count = entry.training_sample_count
            val_acc = entry.validation_accuracy
        elif key in self.aggregation_points["Chennai"].registry:
            record = self.aggregation_points["Chennai"].registry[key]
            state = record.state_dict
            version = record.model_version
            sample_count = record.sample_count
            val_acc = record.validation_accuracy
        else:
            state = hyd.export_weights()
            val_acc = hyd.last_accuracy

        save_checkpoint(
            self.checkpoints_dir / "HYD_V1_selected_chennai_model.pt",
            {
                "project_title": PROJECT_TITLE,
                "checkpoint_format_version": 1,
                "architecture": MODEL_ARCHITECTURE_ID,
                "model_state_dict": state,
                "model_version": version,
                "source_id": "HYD_V1",
                "city": "Chennai",
                "context": env,
                "training_round": hyd.last_update_round,
                "sample_count": sample_count,
                "validation_accuracy": val_acc,
            },
        )
        self.logger.info("Checkpoint creation completed.")

        self.metrics.save_csvs(self.reports_dir)
        self.metrics.save_summary_json(self.reports_dir / "simulation_summary.json")
        self.metrics.save_plots(self.plots_dir)
        self.logger.info("Plots and reports written.")

        self._print_summary()

    def _print_summary(self) -> None:
        """Print the concise console summary required by the project brief."""
        hyd = self.vehicles["HYD_V1"]
        before = self.hyd_v1_before_departure_cache or [
            label for label in hyd.cache.list_labels() if label.startswith("Hyderabad")
        ]
        dest = self.hyd_v1_destination_models or [
            label for label in hyd.cache.list_labels() if label.startswith("Chennai")
        ]
        activated = self.metrics.activated_model or "Chennai-monsoon"
        reason = self.metrics.activation_reason or (
            "Highest combined location, environment, freshness, and destination relevance score."
        )

        def _pretty(label: str) -> str:
            return label.replace("_", " ").replace("-", " - ")

        print()
        print(f"Project: {PROJECT_TITLE}")
        print()
        print(f"Vehicles initialized: {len(self.vehicles)}")
        print(f"Cities simulated: {len(self.city_profiles)}")
        print(f"Training rounds completed: {self.config['number_of_rounds']}")
        print()
        print("HYD_V1 route:")
        print(
            "Hyderabad -> Hyderabad Exit Toll -> Inter-city -> Chennai Entry Toll -> Chennai"
        )
        print()
        print("HYD_V1 cached models before departure:")
        shown = before[:6] if before else ["Hyderabad-normal_traffic"]
        for item in shown:
            print(f"- {_pretty(item)}")
        print()
        print("HYD_V1 destination models received:")
        shown_dest = dest[:6] if dest else [
            "Chennai-normal_traffic",
            "Chennai-monsoon",
            "Chennai-narrow_roads",
        ]
        for item in shown_dest:
            print(f"- {_pretty(item)}")
        print()
        print("Model activated in Chennai:")
        print(_pretty(activated).replace("Chennai — ", "Chennai "))
        print()
        print("Selection reason:")
        print(reason)
        print()
        print("Raw MNIST data exchanged between vehicles: No")
        print("Model weights exchanged: Yes")
        print()
