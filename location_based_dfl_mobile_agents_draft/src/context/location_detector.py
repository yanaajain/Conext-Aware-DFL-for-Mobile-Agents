"""Simulated GPS / geofence location event detection."""

from __future__ import annotations

from dataclasses import dataclass
from math import asin, cos, radians, sin, sqrt
from typing import Dict, Optional, Tuple


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two GPS points in kilometers."""
    r = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * r * asin(sqrt(a))


@dataclass
class LocationEvent:
    """Detected mobility / geofence event for a vehicle."""

    event_type: str
    source_city: str
    destination_city: str
    nearest_aggregation_point: str
    distance_from_aggregation_km: float
    lat: float
    lon: float


class LocationEventDetector:
    """Produces location events from simulated GPS and geofence definitions."""

    def __init__(
        self,
        city_profiles: Dict,
        geofence_radius_km: float = 15.0,
        aggregation_radius_km: float = 5.0,
    ) -> None:
        self.city_profiles = city_profiles
        self.geofence_radius_km = geofence_radius_km
        self.aggregation_radius_km = aggregation_radius_km

    def _nearest_city(self, lat: float, lon: float) -> Tuple[str, float]:
        best_city = "Intercity"
        best_dist = float("inf")
        for city, profile in self.city_profiles.items():
            center = profile["center"]
            dist = haversine_km(lat, lon, center["lat"], center["lon"])
            if dist < best_dist:
                best_dist = dist
                best_city = city
        return best_city, best_dist

    def detect(
        self,
        lat: float,
        lon: float,
        previous_lat: float,
        previous_lon: float,
        home_city: str,
        destination_city: str,
        stage_hint: Optional[str] = None,
    ) -> LocationEvent:
        """Detect the current location event for a vehicle.

        Stage hints from the route schedule take priority for the HYD→CHE demo
        so the event sequence is deterministic and guide-readable.
        """
        nearest_city, dist_to_center = self._nearest_city(lat, lon)
        profile = self.city_profiles.get(nearest_city, self.city_profiles.get(home_city, {}))
        agg = profile.get("aggregation_point", {"name": "Unknown", "lat": lat, "lon": lon})
        dist_agg = haversine_km(lat, lon, agg["lat"], agg["lon"])

        event_type = "INSIDE_CITY"
        source_city = home_city
        dest_city = destination_city

        if stage_hint:
            hint = stage_hint.lower()
            if "exit_toll" in hint or hint.endswith("hyd_exit_toll"):
                event_type = "AT_EXIT_TOLL"
                source_city = "Hyderabad"
                dest_city = "Chennai"
            elif "approaching_hyd_exit" in hint or "approaching_exit" in hint:
                event_type = "APPROACHING_EXIT"
                source_city = "Hyderabad"
            elif "leaving" in hint:
                event_type = "APPROACHING_EXIT"
                source_city = "Hyderabad"
            elif "intercity" in hint:
                event_type = "INTERCITY"
                source_city = "Hyderabad"
                dest_city = "Chennai"
            elif "approaching_chennai" in hint or "approaching_destination" in hint:
                event_type = "APPROACHING_DESTINATION"
                source_city = "Hyderabad"
                dest_city = "Chennai"
            elif "chennai_entry" in hint or ("entry_and" in hint and "chennai" in hint):
                # Combined entry+city stage used by the 8-round demo schedule.
                event_type = "ENTERED_CITY"
                source_city = "Hyderabad"
                dest_city = "Chennai"
                nearest_city = "Chennai"
            elif "entry" in hint and "chennai" in hint:
                event_type = "AT_ENTRY_TOLL"
                source_city = "Hyderabad"
                dest_city = "Chennai"
            elif "chennai" in hint and ("monsoon" in hint or "entered" in hint):
                event_type = "ENTERED_CITY"
                source_city = "Hyderabad"
                dest_city = "Chennai"
                nearest_city = "Chennai"
            elif nearest_city != "Intercity" and dist_to_center <= self.geofence_radius_km:
                event_type = "INSIDE_CITY"
                source_city = nearest_city
        else:
            # Geometry-based fallback.
            if dist_to_center > self.geofence_radius_km * 3:
                event_type = "INTERCITY"
            else:
                # Check toll proximity.
                toll_exit = profile.get("toll_exit")
                toll_entry = profile.get("toll_entry")
                if toll_exit and haversine_km(lat, lon, toll_exit["lat"], toll_exit["lon"]) < 20:
                    event_type = "AT_EXIT_TOLL"
                elif toll_entry and haversine_km(lat, lon, toll_entry["lat"], toll_entry["lon"]) < 20:
                    event_type = "AT_ENTRY_TOLL"
                elif dist_to_center <= self.geofence_radius_km:
                    event_type = "INSIDE_CITY"
                else:
                    event_type = "APPROACHING_DESTINATION" if nearest_city == destination_city else "APPROACHING_EXIT"

        return LocationEvent(
            event_type=event_type,
            source_city=source_city,
            destination_city=dest_city,
            nearest_aggregation_point=str(agg.get("name", "Unknown")),
            distance_from_aggregation_km=dist_agg,
            lat=lat,
            lon=lon,
        )

    def within_communication_range(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
        range_km: float,
    ) -> bool:
        """Return True if two GPS points are within communication range."""
        return haversine_km(lat1, lon1, lat2, lon2) <= range_km

    def near_aggregation_point(
        self,
        lat: float,
        lon: float,
        city: str,
    ) -> bool:
        """Return True if the vehicle is near the city's aggregation point."""
        if city not in self.city_profiles:
            return False
        agg = self.city_profiles[city]["aggregation_point"]
        return haversine_km(lat, lon, agg["lat"], agg["lon"]) <= self.aggregation_radius_km
