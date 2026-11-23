import pandas as pd

from config import SessionConfig
from sessions.trips import moving_points, stopped_points, trip_records


def raw(rows):
    return pd.DataFrame(rows, columns=["imei", "timestamp_ms", "latitude", "longitude", "speed_kmh", "session_id",
                                       "session_type"])


def test_only_trip_sessions_are_trips_numbered_by_start_time():
    records = raw([(1, 5_000, 40.0, -8.0, 50, "late", "trip"), (1, 1_000, 40.0, -8.0, 50, "early", "trip"),
                   (1, 9_000, 40.0, -8.0, 0, "parked", "stop")])
    trips = trip_records(records)
    assert set(trips["server_session_id"]) == {"early", "late"}
    assert trips.set_index("server_session_id")["session_id"].to_dict() == {"early": 1, "late": 2}


def test_a_long_pause_inside_a_trip_starts_a_new_stretch_without_distance():
    records = raw([(1, 0, 40.0, -8.0, 50, "t", "trip"), (1, 1_000, 40.0001, -8.0, 50, "t", "trip"),
                   (1, 1_000 + 1_200_000, 40.01, -8.0, 50, "t", "trip")])      # 20 minutes later, 1 km away
    moving = moving_points(trip_records(records), SessionConfig(max_pause_s=300))
    assert moving["session_id"].nunique() == 1                                # still one trip (server's rule)
    assert list(moving["new_stretch"]) == [True, False, True]
    assert moving["dist_m"].iloc[2] == 0


def test_stops_inside_a_trip_are_stopped_points_and_no_fix_is_not_a_stop():
    records = raw([(1, 0, 40.0, -8.0, 50, "t", "trip"), (1, 1_000, 40.0, -8.0, 0, "t", "trip"),
                   (1, 2_000, 0.0, 0.0, 0, "t", "trip")])                     # tunnel: no fix, speed 0
    stopped = stopped_points(trip_records(records), SessionConfig())
    assert list(stopped["timestamp_ms"]) == [1_000]
