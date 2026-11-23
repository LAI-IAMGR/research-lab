"""Sessions step: session export -> trips -> OSM roads and segments -> windows -> rule labels -> shared files."""

import pandas as pd

from config import PipelineConfig
from ingestion.raw_telemetry import load_raw_telemetry
from paths import Paths
from sessions.export import points_table, session_roads, trajectories, windows_dataset, write_csv_atomically
from sessions.osm import match_points_to_roads
from sessions.rule_labels import add_speed_limits, apply_manual_labels, expand_io, rule_labels
from sessions.trips import moving_points, stopped_points, trip_records
from sessions.vehicles import update_vehicle_registry
from sessions.windows import cut_windows


def build_sessions(paths: Paths, config: PipelineConfig) -> None:
    """Rebuild every shared file from all the exports (the whole history, so session ids stay consistent)."""
    trips = trip_records(load_raw_telemetry(paths.raw_dir))
    moving = match_points_to_roads(moving_points(trips, config.sessions), paths.osm_cache_dir, config.osm,
                                   config.rule_labels, config.segments.length_m)
    moving, windows = cut_windows(moving, config.windows)
    io = expand_io(moving["io_json"])
    moving = add_speed_limits(moving, config.rule_labels)
    windows, labels = rule_labels(moving, windows, io, config.rule_labels, config.osm.min_match_fraction)
    windows = apply_manual_labels(windows, labels, paths.manual_labels_csv)
    update_vehicle_registry(windows, paths.vehicles_csv)

    coverage = labels.notna().mean().map("{:.0%}".format).to_dict()
    print(f"rule labels (reference only), share of windows with a label: {coverage}")

    write_csv_atomically(windows_dataset(moving, windows, io), paths.windows_csv)
    write_csv_atomically(session_roads(windows), paths.session_roads_csv, index=False)
    write_csv_atomically(trajectories(moving, windows), paths.trajectories_csv, index=False)
    points = points_table(moving, windows, io, stopped_points(trips, config.sessions))
    paths.points_parquet.parent.mkdir(parents=True, exist_ok=True)
    points.to_parquet(paths.points_parquet, index=False)
    print(f"sessions step done -> {paths.windows_dir}")


def read_windows(paths: Paths) -> pd.DataFrame:
    """janelas_dataset.csv as text, so values pass to the API exactly as the sessions step wrote them."""
    return pd.read_csv(paths.windows_csv, dtype=str, keep_default_na=False)
