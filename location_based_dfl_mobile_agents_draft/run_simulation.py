#!/usr/bin/env python3
"""Run the Location-based Decentralized FL for Mobile Agents draft simulation.

Usage:
    python run_simulation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path so `src.*` imports resolve.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.simulation.simulation_engine import SimulationEngine


def main() -> None:
    """Entry point for the draft simulation."""
    engine = SimulationEngine(project_root=PROJECT_ROOT)
    engine.run()


if __name__ == "__main__":
    main()
