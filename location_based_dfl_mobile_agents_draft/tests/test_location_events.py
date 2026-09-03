"""Unit tests for simulated location event detection."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.context.location_detector import LocationEventDetector


def _detector() -> LocationEventDetector:
    profiles = json.loads(
        (PROJECT_ROOT / "config" / "city_profiles.json").read_text(encoding="utf-8")
    )
    return LocationEventDetector(city_profiles=profiles)


def test_hyderabad_exit_detected():
    detector = _detector()
    event = detector.detect(
        lat=17.18,
        lon=78.54,
        previous_lat=17.22,
        previous_lon=78.51,
        home_city="Hyderabad",
        destination_city="Chennai",
        stage_hint="hyd_exit_toll",
    )
    assert event.event_type == "AT_EXIT_TOLL"


def test_intercity_travel_detected():
    detector = _detector()
    event = detector.detect(
        lat=15.0,
        lon=79.5,
        previous_lat=16.5,
        previous_lon=79.0,
        home_city="Hyderabad",
        destination_city="Chennai",
        stage_hint="intercity_travel",
    )
    assert event.event_type == "INTERCITY"


def test_chennai_entry_detected():
    detector = _detector()
    event = detector.detect(
        lat=13.22,
        lon=80.18,
        previous_lat=13.25,
        previous_lon=80.15,
        home_city="Hyderabad",
        destination_city="Chennai",
        stage_hint="chennai_entry_and_monsoon",
    )
    assert event.event_type == "ENTERED_CITY"
    assert event.destination_city == "Chennai"


def test_toll_gate_events_generated():
    detector = _detector()
    exit_event = detector.detect(
        17.18, 78.54, 17.2, 78.52, "Hyderabad", "Chennai", "hyd_exit_toll"
    )
    entry_event = detector.detect(
        13.22, 80.18, 13.25, 80.15, "Hyderabad", "Chennai", "approaching_chennai"
    )
    assert exit_event.event_type == "AT_EXIT_TOLL"
    assert entry_event.event_type == "APPROACHING_DESTINATION"
