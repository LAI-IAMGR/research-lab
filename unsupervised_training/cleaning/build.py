"""Cleaning step: points of every session -> road condition and traffic sequences.

Train mode: split sessions, fit every statistic on training sessions, write artifacts/sequences/train and the
normalization JSON. Inference mode: no split, every statistic comes from the trained model's normalization
JSON, output in artifacts/sequences/inference (the training sequences are never touched).
"""

import pandas as pd

from cleaning.accelerometer import (add_jerk, add_motion_signals, apply_accelerometer_scales,
                                    fit_accelerometer_scales, remove_gravity_and_manoeuvres, speed_band)
from cleaning.normalization import (accelerometer_scales_from_json, accelerometer_scales_to_json,
                                    check_same_input_shaping, load_normalization, save_normalization)
from cleaning.road_condition import WINDOW_COLUMNS, build_road_condition_sequences
from cleaning.split import INFERENCE, TRAIN, split_labels, validation_sessions
from cleaning.traffic import build_traffic_sequences
from config import ROAD_CONDITION, TRAFFIC_FLOW, PipelineConfig
from paths import INFERENCE_MODE, TRAIN_MODE, Paths

NORMALIZATION_FILE = "normalization.json"


def load_points(paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    """pontos.parquet with vehicle ids, and the window columns the road condition metadata needs."""
    points = pd.read_parquet(paths.points_parquet)
    windows = pd.read_csv(paths.windows_csv, usecols=["session_id", "imei", *WINDOW_COLUMNS])
    vehicles = pd.read_csv(paths.vehicles_csv, dtype=str).set_index("imei")["vehicle_id"]
    points["vehicle_id"] = points["imei"].astype(str).map(vehicles)
    print(f"cleaning: {len(points):,} points | {points['session_id'].nunique()} sessions | "
          f"{points['parado'].mean():.1%} stopped")
    return points, windows


def build_sequences(paths: Paths, config: PipelineConfig, mode: str) -> None:
    """Write both targets' sequences for training (mode = train) or for inference with the trained scale."""
    points, windows = load_points(paths)
    if mode == TRAIN_MODE:
        validation = validation_sessions(points, config.split)
        points["split"] = split_labels(points["session_id"], validation)
    elif mode == INFERENCE_MODE:
        trained = load_normalization(paths.model_normalization_json)
        check_same_input_shaping(trained, config)
        points["split"] = INFERENCE
    else:
        raise ValueError(f"unknown mode {mode!r}")

    rc = config.road_condition
    points, regular_step = add_motion_signals(points, rc)
    points, explained = remove_gravity_and_manoeuvres(points, regular_step, rc)
    print("share of each axis' variance explained by manoeuvres (median of sessions):\n",
          explained.groupby("vehicle_id").median().round(2).to_string())
    points["speed_band"] = speed_band(points["speed_kmh"], rc)
    if mode == TRAIN_MODE:
        per_band, per_vehicle = fit_accelerometer_scales(points, points["split"] == TRAIN, rc)
    else:
        per_band, per_vehicle = accelerometer_scales_from_json(trained["road_condition"]["accelerometer_scale"])
    points = apply_accelerometer_scales(points, per_band, per_vehicle)
    points = add_jerk(points, regular_step)

    trained_stats = {} if mode == TRAIN_MODE else {
        ROAD_CONDITION: _as_tuples(trained["road_condition"]["mean_std"]),
        TRAFFIC_FLOW: _as_tuples(trained["traffic"]["mean_std"])}
    road_condition, road_stats = build_road_condition_sequences(points, windows, rc, trained_stats.get(ROAD_CONDITION))
    traffic, traffic_stats = build_traffic_sequences(points, config.traffic, trained_stats.get(TRAFFIC_FLOW))

    output = paths.sequences_dir(mode)
    road_condition.save(output, ROAD_CONDITION)
    traffic.save(output, TRAFFIC_FLOW)
    if mode == TRAIN_MODE:
        save_normalization(output / NORMALIZATION_FILE, {
            "seed": config.split.seed, "validation_sessions": sorted(validation),
            "input_shaping": config.input_shaping(),
            "road_condition": {"channels": road_condition.channels, "mean_std": road_stats,
                               "accelerometer_scale": accelerometer_scales_to_json(per_band, per_vehicle)},
            "traffic": {"channels": traffic.channels, "mean_std": traffic_stats}})
    print(f"cleaning step done ({mode}) -> {output}")


def _as_tuples(mean_std: dict) -> dict:
    return {channel: tuple(values) for channel, values in mean_std.items()}
