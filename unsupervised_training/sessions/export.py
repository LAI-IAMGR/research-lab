"""Files the sessions step writes to shared/datasets/janelas.

- janelas_dataset.csv: one row per window (measurements, OSM road, rule labels, median of every raw feature).
  Read by the API loader (through the predictions file) and by the supervised approach.
- sessoes_refs.csv: one row per (session, road ref), for the dashboard's road filter.
- trajetos.csv: the GPS points of each window, for the map.
- pontos.parquet: one row per record of each session, moving AND stopped, for this approach's sequences.
"""

import json

import pandas as pd

from sessions.rule_labels import expand_io, signed_16bit

RAW_FEATURES = ["priority", "latitude", "longitude", "altitude_m", "angle_deg", "satellites", "speed_kmh",
                "event_io_id"]
POINT_COLUMNS = ["session_id", "imei", "timestamp_ms", "latitude", "longitude", "angle_deg", "speed_kmh"]
POINT_ROAD_COLUMNS = ["osm_way", "osm_highway", "speed_limit_kmh", "segment_id"]
POINT_SIGNALS = {"io_17": "acc_x_mg", "io_18": "acc_y_mg", "io_19": "acc_z_mg", "io_36": "rpm",
                 "io_31": "engine_load_pct", "io_37": "speed_obd_kmh", "io_239": "ignicao"}


def session_roads(windows: pd.DataFrame) -> pd.DataFrame:
    """One row per (session, road ref) with start, end, windows and km."""
    roads = (windows.dropna(subset=["road_ref"])
             .groupby(["session_id", "road_ref"])
             .agg(imei=("imei", "first"), inicio=("inicio", "min"), fim=("fim", "max"),
                  janelas=("pontos", "size"), km=("dist_m", "sum"))
             .reset_index().sort_values(["session_id", "inicio"]))
    roads["km"] = (roads["km"] / 1000).round(2)
    return roads


def windows_dataset(points: pd.DataFrame, windows: pd.DataFrame, io: pd.DataFrame) -> pd.DataFrame:
    """Windows + the median of every raw feature and IO (raw values, no multipliers; angle median not circular)."""
    features = pd.concat([points[["janela_id"] + RAW_FEATURES], io], axis=1)
    medians = features.groupby("janela_id").median().add_suffix("_median")
    dataset = windows.join(medians)
    dataset["anomaly"] = pd.to_numeric(dataset["anomaly"]).astype("Int64")
    return dataset


def trajectories(points: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """GPS points [[lat, lon], ...] of each window, plus the first point of the next window of the same
    session, so the windows of a session draw one continuous line on the map."""
    order = windows.sort_values(["session_id", "inicio"]).index
    gps = points.sort_values("timestamp_ms")[["janela_id", "latitude", "longitude"]].round(5)
    paths = gps.groupby("janela_id")[["latitude", "longitude"]].apply(lambda g: g.values.tolist()).reindex(order)
    next_start = paths.str[0].groupby(windows.loc[order, "session_id"]).shift(-1)
    paths = [p + [s] if isinstance(s, list) else p for p, s in zip(paths, next_start)]
    return pd.DataFrame({"janela_key": windows.loc[order, "janela_key"], "trajeto": map(json.dumps, paths)})


def _point_signals(io: pd.DataFrame) -> pd.DataFrame:
    signals = io.reindex(columns=list(POINT_SIGNALS)).rename(columns=POINT_SIGNALS)
    accelerometer = ["acc_x_mg", "acc_y_mg", "acc_z_mg"]
    signals[accelerometer] = signed_16bit(signals[accelerometer])
    return signals


def points_table(points: pd.DataFrame, windows: pd.DataFrame, io: pd.DataFrame,
                 stopped_records: pd.DataFrame) -> pd.DataFrame:
    """Every record of each trip: the moving points (with window, road and segment) and the stopped ones.

    The windows only keep moving points (speed > stopped_kmh), but stops are what tells stop-and-go traffic apart,
    so the trip's stopped records come back here (parado = True, no window and no road)."""
    moving = pd.concat([points[POINT_COLUMNS + POINT_ROAD_COLUMNS],
                        points["janela_id"].map(windows["janela_key"]).rename("janela_key"),
                        _point_signals(io)], axis=1).assign(parado=False)
    stopped_io = expand_io(stopped_records["io_json"]) if len(stopped_records) else pd.DataFrame(index=stopped_records.index)
    stopped = pd.concat([stopped_records[POINT_COLUMNS], _point_signals(stopped_io)], axis=1).assign(parado=True)

    table = (pd.concat([moving, stopped], ignore_index=True)
             .sort_values(["session_id", "timestamp_ms"])
             .drop_duplicates(["imei", "timestamp_ms"])
             .reset_index(drop=True))
    table["osm_way"] = table["osm_way"].astype("Int64")
    table["janela_key"] = table["janela_key"].astype("string")
    table["segment_id"] = table["segment_id"].astype("string")
    print(f"points: {len(table):,} ({table['parado'].mean():.1%} stopped) in {table['session_id'].nunique()} sessions")
    return table


def write_csv_atomically(frame: pd.DataFrame, path, **to_csv_kwargs) -> None:
    """Write to a temporary file first, so an interrupted run never leaves a half-written CSV for the API."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    frame.to_csv(temporary, **to_csv_kwargs)
    temporary.replace(path)
