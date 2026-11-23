"""Trips (sessions) as the server defines them in the export.

A trip is a server session of type `trip`, taken as it is: pauses and stops inside it stay in it. `stop` sessions
are parked heartbeats (no movement) and are ignored. The pipeline gives each trip an integer session_id (the API's
type), numbered by start time, so ids stay the same when later exports add newer trips.
"""

import numpy as np
import pandas as pd

from config import SessionConfig

EARTH_RADIUS_M = 6_371_000
TRIP_TYPE = "trip"


def haversine_steps_m(latitude: pd.Series, longitude: pd.Series) -> pd.Series:
    """Distance from each point to the previous row, in metres (the first row gets NaN)."""
    lat, lon = np.radians(latitude), np.radians(longitude)
    a = np.sin(lat.diff() / 2) ** 2 + np.cos(lat.shift()) * np.cos(lat) * np.sin(lon.diff() / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def has_gps_fix(records: pd.DataFrame) -> pd.Series:
    """0 / 0 is the tracker's 'no fix' position (and its speed is then 0, not a real stop)."""
    return (records["latitude"] != 0) & (records["longitude"] != 0)


def trip_records(raw: pd.DataFrame) -> pd.DataFrame:
    """Every record of every trip, with an integer session_id and its time, sorted by trip and time."""
    trips = raw[raw["session_type"] == TRIP_TYPE].rename(columns={"session_id": "server_session_id"})
    starts = trips.groupby("server_session_id")["timestamp_ms"].min().sort_values(kind="stable")
    numbers = pd.Series(np.arange(1, len(starts) + 1), index=starts.index)
    trips = trips.assign(session_id=trips["server_session_id"].map(numbers),
                         time=pd.to_datetime(trips["timestamp_ms"], unit="ms", utc=True))
    return trips.sort_values(["session_id", "timestamp_ms"]).reset_index(drop=True)


def moving_points(trips: pd.DataFrame, cfg: SessionConfig) -> pd.DataFrame:
    """Trip records with a GPS fix and the car moving, with the time and distance from the previous one.

    A pause longer than max_pause_s inside a trip (a 20-minute stop at a shop, say) starts a new stretch: the
    distance across it is not driven distance, and no window spans it."""
    moving = trips[has_gps_fix(trips) & (trips["speed_kmh"] > cfg.stopped_kmh)].reset_index(drop=True)
    gap_s = moving.groupby("session_id")["timestamp_ms"].diff() / 1000
    moving["new_stretch"] = gap_s.isna() | (gap_s > cfg.max_pause_s)
    steps = haversine_steps_m(moving["latitude"], moving["longitude"])
    moving["dist_m"] = steps.where(~moving["new_stretch"], 0.0)
    print(f"trips: {moving['session_id'].nunique()} with movement ({trips['session_id'].nunique()} in the export), "
          f"{len(moving):,} moving points")
    return moving


def stopped_points(trips: pd.DataFrame, cfg: SessionConfig) -> pd.DataFrame:
    """Trip records with a GPS fix and the car stopped (traffic lights, queues, idling)."""
    return trips[has_gps_fix(trips) & (trips["speed_kmh"] <= cfg.stopped_kmh)].reset_index(drop=True)
