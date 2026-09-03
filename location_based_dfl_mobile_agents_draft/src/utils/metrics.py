"""Basic metrics tracking and plotting for the draft simulation."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_TITLE = "Location-based Decentralized FL for Mobile Agents"


class MetricsTracker:
    """Collects round-level and vehicle-level metrics for reports and plots."""

    def __init__(self) -> None:
        self.round_records: List[Dict[str, Any]] = []
        self.vehicle_final_accuracy: Dict[str, float] = {}
        self.city_final_accuracy: Dict[str, float] = {}
        self.v2v_accepted: int = 0
        self.v2v_rejected: int = 0
        self.total_communication_events: int = 0
        self.hyd_v1_cache_by_round: Dict[int, int] = {}
        self.hyd_v1_discarded: List[str] = []
        self.hyd_v1_cached_models: List[str] = []
        self.activated_model: Optional[str] = None
        self.activation_reason: Optional[str] = None
        self.hyd_v1_accuracy_before_chennai: Optional[float] = None
        self.hyd_v1_accuracy_after_chennai: Optional[float] = None
        self.events: List[str] = []

    def log_event(self, message: str) -> None:
        """Record a human-readable simulation event."""
        self.events.append(message)

    def record_round(self, record: Dict[str, Any]) -> None:
        """Append one round summary record."""
        self.round_records.append(record)

    def to_round_dataframe(self) -> pd.DataFrame:
        """Convert round records to a pandas DataFrame."""
        return pd.DataFrame(self.round_records)

    def save_csvs(self, reports_dir: Path) -> None:
        """Persist numerical reports as CSV files."""
        reports_dir.mkdir(parents=True, exist_ok=True)
        df = self.to_round_dataframe()
        if not df.empty:
            df.to_csv(reports_dir / "round_metrics.csv", index=False)

        accept_reject = pd.DataFrame(
            [
                {"metric": "accepted_v2v", "value": self.v2v_accepted},
                {"metric": "rejected_v2v", "value": self.v2v_rejected},
            ]
        )
        accept_reject.to_csv(reports_dir / "v2v_accept_reject.csv", index=False)

        if self.hyd_v1_accuracy_before_chennai is not None:
            transition = pd.DataFrame(
                [
                    {
                        "phase": "before_chennai",
                        "accuracy": self.hyd_v1_accuracy_before_chennai,
                    },
                    {
                        "phase": "after_chennai",
                        "accuracy": self.hyd_v1_accuracy_after_chennai,
                    },
                ]
            )
            transition.to_csv(reports_dir / "hyd_v1_chennai_transition.csv", index=False)

    def save_summary_json(self, path: Path) -> None:
        """Write the final simulation summary JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "project_title": PROJECT_TITLE,
            "final_local_accuracy": self.vehicle_final_accuracy,
            "final_city_model_accuracy": self.city_final_accuracy,
            "total_communication_events": self.total_communication_events,
            "accepted_v2v_exchanges": self.v2v_accepted,
            "rejected_v2v_exchanges": self.v2v_rejected,
            "models_cached_by_HYD_V1": self.hyd_v1_cached_models,
            "models_discarded_by_HYD_V1": self.hyd_v1_discarded,
            "model_activated_when_HYD_V1_entered_Chennai": self.activated_model,
            "reason_for_selecting_that_model": self.activation_reason,
            "events": self.events,
        }
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def save_plots(self, plots_dir: Path) -> None:
        """Generate and save the required basic metric plots."""
        plots_dir.mkdir(parents=True, exist_ok=True)
        df = self.to_round_dataframe()
        if df.empty:
            return

        def _save_line(y_col: str, ylabel: str, filename: str) -> None:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.plot(df["round"], df[y_col], marker="o", linewidth=2)
            ax.set_title(f"{PROJECT_TITLE}\n{ylabel}")
            ax.set_xlabel("Round")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(plots_dir / filename, dpi=120)
            plt.close(fig)

        _save_line("avg_local_loss", "Average Local Training Loss", "avg_local_loss.png")
        _save_line("avg_local_accuracy", "Average Local Accuracy", "avg_local_accuracy.png")
        _save_line(
            "city_agg_accuracy",
            "City Aggregated Model Accuracy",
            "city_agg_accuracy.png",
        )
        _save_line("v2v_exchanges", "Number of V2V Exchanges", "v2v_exchanges.png")
        _save_line("hyd_v1_cache_size", "HYD_V1 Cache Size", "hyd_v1_cache_size.png")

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.bar(
            ["Accepted", "Rejected"],
            [self.v2v_accepted, self.v2v_rejected],
            color=["#2a9d8f", "#e76f51"],
        )
        ax.set_title(f"{PROJECT_TITLE}\nAccepted vs Rejected Model Exchanges")
        ax.set_ylabel("Count")
        fig.tight_layout()
        fig.savefig(plots_dir / "accepted_rejected_exchanges.png", dpi=120)
        plt.close(fig)

        if self.hyd_v1_accuracy_before_chennai is not None:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.bar(
                ["Before Chennai", "After Chennai"],
                [
                    self.hyd_v1_accuracy_before_chennai,
                    self.hyd_v1_accuracy_after_chennai or 0.0,
                ],
                color=["#264653", "#e9c46a"],
            )
            ax.set_ylim(0, 1.0)
            ax.set_title(f"{PROJECT_TITLE}\nHYD_V1 Accuracy Before/After Chennai")
            ax.set_ylabel("Accuracy")
            fig.tight_layout()
            fig.savefig(plots_dir / "hyd_v1_before_after_chennai.png", dpi=120)
            plt.close(fig)
