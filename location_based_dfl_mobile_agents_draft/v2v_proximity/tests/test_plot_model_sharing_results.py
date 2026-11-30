from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plot_model_sharing_results as graphs  # noqa: E402


def write_summary(path: Path, vehicle: str, trial: int) -> None:
    path.write_text(
        json.dumps(
            {
                "source_class": "measured_two_raspberry_pi_run",
                "experiment_id": "zone-a-demo",
                "scenario": "normal-vs-monsoon",
                "trial": trial,
                "vehicle": vehicle,
                "started_at": f"2026-09-10T10:0{trial}:00+00:00",
                "algorithm": {"max_model_age_rounds": 8},
                "measurements": {
                    "exchange_attempts": [
                        {
                            "event": "model_received" if trial == 1 else "model_already_cached",
                            "cache_hit": trial > 1,
                            "accepted": True,
                            "context_score": 0.76,
                            "model_bytes_transferred": 2048 if trial == 1 else 0,
                            "pipeline_duration_seconds": 0.4 if trial == 1 else 0.05,
                        }
                    ]
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )


def test_summary_discovery_and_rows_preserve_measured_values(tmp_path: Path) -> None:
    write_summary(tmp_path / "car1_trial1.summary.json", "NORMAL_V1", 1)
    write_summary(tmp_path / "car1_trial2.summary.json", "NORMAL_V1", 2)

    paths = graphs.discover_summaries([tmp_path])
    rows = graphs.build_rows(graphs.load_summary(path) for path in paths)

    assert len(rows) == 2
    assert [row["attempt"] for row in rows] == [1, 2]
    assert [row["cache_hit"] for row in rows] == [False, True]
    assert sum(row["model_bytes_transferred"] for row in rows) == 2048
    assert rows[0]["tau_max_rounds"] == "8"


def test_graph_exports_png_pdf_csv_and_manifest(tmp_path: Path) -> None:
    summaries = tmp_path / "summaries"
    summaries.mkdir()
    for trial in range(1, 5):
        write_summary(summaries / f"trial{trial}.summary.json", "NORMAL_V1", trial)
    rows = graphs.build_rows(
        graphs.load_summary(path) for path in graphs.discover_summaries([summaries])
    )

    manifest = graphs.generate_graph(rows, tmp_path / "graphs")

    assert manifest["source_class"] == "measured_two_raspberry_pi_runs"
    assert manifest["attempt_count"] == 4
    assert all(Path(path).is_file() for path in manifest["files"])
    assert Path(manifest["data_file"]).is_file()
    assert Path(manifest["manifest_file"]).is_file()
