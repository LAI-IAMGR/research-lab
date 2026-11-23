"""Traffic sequences: fixed time windows on a 1 s grid, with the stops.

Each session becomes a 1 s grid; holes up to max_interpolated_gap_s are interpolated, longer ones stay masked.
Windows of window_s seconds start every step_s seconds and need min_valid_fraction of real seconds.
Time windows (not the distance windows of the API) because a 100 m urban window is ~10 s: too short to see
stop-and-go. The accelerometer never enters: it is the road condition signal (the professor's requirement).
"""

import numpy as np
import pandas as pd

from cleaning.sequence_set import SequenceSet
from cleaning.split import TRAIN
from config import TrafficCleaning

CHANNELS = ["speed_kmh", "limit_ratio", "has_limit", "accel_long_ms2", "stopped",
            "rpm", "engine_load_pct", "speed_obd_kmh", "has_obd"]
NORMALISED_CHANNELS = ["speed_kmh", "accel_long_ms2", "rpm", "engine_load_pct", "speed_obd_kmh"]
OBD_SIGNALS = ["rpm", "engine_load_pct", "speed_obd_kmh"]
LOCAL_TIMEZONE = "Europe/Lisbon"


def session_grid(session_points: pd.DataFrame, cfg: TrafficCleaning) -> pd.DataFrame:
    """Points of one session -> 1 s grid with the traffic channels and a validity flag."""
    session = (session_points.assign(t=(session_points["timestamp_ms"] // 1000).astype(np.int64))
               .drop_duplicates("t", keep="last").set_index("t"))
    seconds = np.arange(session.index.min(), session.index.max() + 1)
    grid = session[["speed_kmh", "speed_limit_kmh", *OBD_SIGNALS]].reindex(seconds)
    real = grid["speed_kmh"].notna().to_numpy()
    ## A HOLE IS FILLED ONLY WHEN THE WHOLE HOLE IS SHORT ENOUGH
    hole_size = pd.Series(~real).groupby(np.cumsum(real)).transform("sum").to_numpy()
    filled = ~real & (hole_size <= cfg.max_interpolated_gap_s)
    grid = grid.interpolate(limit_area="inside")
    grid.loc[~(real | filled)] = np.nan

    out = pd.DataFrame(index=seconds)
    out["speed_kmh"] = grid["speed_kmh"]
    ## 40 KM/H IS NORMAL IN A CITY STREET AND A JAM ON A MOTORWAY: THE RATIO TELLS THEM APART
    out["limit_ratio"] = (grid["speed_kmh"] / grid["speed_limit_kmh"]).clip(0, cfg.max_limit_ratio)
    out["has_limit"] = grid["speed_limit_kmh"].notna().astype(np.float32)
    out["accel_long_ms2"] = (grid["speed_kmh"].diff() / 3.6).clip(-cfg.max_longitudinal_acceleration_ms2,
                                                                  cfg.max_longitudinal_acceleration_ms2)
    out["stopped"] = (grid["speed_kmh"] <= cfg.stopped_kmh).astype(np.float32)
    out["has_obd"] = grid["rpm"].notna().astype(np.float32)
    out[OBD_SIGNALS] = grid[OBD_SIGNALS]
    out["valid"] = grid["speed_kmh"].notna()
    return out


def window_summary(grid: pd.DataFrame, cfg: TrafficCleaning) -> dict:
    """Readable summary of one window, to name the clusters afterwards (NOT a model input)."""
    speed = grid.loc[grid["valid"], "speed_kmh"]
    stopped = grid.loc[grid["valid"], "stopped"].to_numpy()
    acceleration = grid["accel_long_ms2"]
    return {"mean_speed_kmh": speed.mean(), "speed_std_kmh": speed.std(), "stopped_fraction": stopped.mean(),
            "n_stops": int(((stopped[1:] == 1) & (stopped[:-1] == 0)).sum()),
            "n_starts": int((acceleration > cfg.event_acceleration_ms2).sum()),
            "n_brakes": int((acceleration < -cfg.event_acceleration_ms2).sum()),
            "mean_limit_ratio": grid["limit_ratio"].mean(), "mean_rpm": grid["rpm"].mean(),
            "idle_fraction": ((grid["stopped"] == 1) & (grid["rpm"] > 0)).sum() / max(1, grid["rpm"].notna().sum()),
            "mean_engine_load": grid["engine_load_pct"].mean()}


def day_type(weekday: pd.Series) -> pd.Series:
    """weekday / saturday / sunday: the time slot of the road's usual traffic (Monday = 0)."""
    return weekday.map(lambda d: "weekday" if d < 5 else ("saturday" if d == 5 else "sunday"))


def _most_common(values: pd.Series):
    return values.mode().iat[0] if values.notna().any() else None


def build_traffic_sequences(points: pd.DataFrame, cfg: TrafficCleaning,
                            mean_std: dict | None = None) -> tuple[SequenceSet, dict]:
    """Sequences + metadata; mean_std of the continuous channels is fitted on training sessions unless given."""
    points = points.copy()
    ## STOPPED POINTS HAVE NO ROAD: THEY KEEP THE LAST ROAD (AND LIMIT, AND SEGMENT) OF THEIR SESSION
    for column in ["speed_limit_kmh", "osm_highway", "segment_id"]:
        points[column] = points.groupby("session_id")[column].transform(lambda s: s.ffill().bfill())

    points_by_session = dict(tuple(points.groupby("session_id")))
    grids = {sid: session_grid(p, cfg) for sid, p in points_by_session.items()}
    session_info = points.groupby("session_id").agg(imei=("imei", "first"), vehicle_id=("vehicle_id", "first"),
                                                    split=("split", "first"))
    if mean_std is None:
        train_grids = pd.concat([grids[s] for s in session_info.index[session_info["split"] == TRAIN]])
        mean_std = {c: (float(train_grids[c].mean()), float(train_grids[c].std())) for c in NORMALISED_CHANNELS}
        del train_grids

    values, masks, rows = [], [], []
    for session_id, grid in grids.items():
        n_windows = (len(grid) - cfg.window_s) // cfg.step_s + 1
        if n_windows <= 0:
            continue
        channels = grid[CHANNELS].copy()
        for channel, (mean, std) in mean_std.items():
            channels[channel] = ((channels[channel] - mean) / (std or 1.0)).clip(-cfg.max_abs_z, cfg.max_abs_z)
        channels = channels.fillna(0.0).to_numpy(np.float32)
        valid = grid["valid"].to_numpy()
        session_points = points_by_session[session_id]
        point_seconds = (session_points["timestamp_ms"] // 1000).to_numpy()
        info = session_info.loc[session_id]
        for k in range(n_windows):
            start, end = k * cfg.step_s, k * cfg.step_s + cfg.window_s
            if valid[start:end].mean() < cfg.min_valid_fraction:
                continue
            t0 = int(grid.index[start])
            inside = session_points[(point_seconds >= t0) & (point_seconds < t0 + cfg.window_s)]
            values.append(channels[start:end])
            masks.append(valid[start:end])
            rows.append({"window_key": f"{info['imei']}_{t0 * 1000}", "session_id": session_id,
                         "imei": info["imei"], "vehicle_id": info["vehicle_id"], "split": info["split"],
                         "start": pd.Timestamp(t0, unit="s", tz="UTC"),
                         "lat_mean": inside["latitude"].mean(), "lon_mean": inside["longitude"].mean(),
                         "osm_highway": _most_common(inside["osm_highway"]),
                         "segment_id": _most_common(inside["segment_id"]),
                         "valid_fraction": valid[start:end].mean(), **window_summary(grid.iloc[start:end], cfg)})

    meta = pd.DataFrame(rows)
    local_start = meta["start"].dt.tz_convert(LOCAL_TIMEZONE)
    meta["hour"], meta["weekday"] = local_start.dt.hour, local_start.dt.dayofweek
    meta["day_type"] = day_type(meta["weekday"])
    sequences = SequenceSet(np.stack(values), np.stack(masks), CHANNELS, meta)
    print(f"traffic: {sequences.values.shape} sequences from {sum(len(g) for g in grids.values()) / 3600:,.0f} h "
          f"of driving | with OBD {meta['mean_rpm'].notna().mean():.0%}")
    return sequences, mean_std
