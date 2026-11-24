"""Road condition sequences: the accelerometer at the centre of each window.

Every sequence has exactly points_per_sequence regularly sampled moving points above min_speed_kmh (the centre
of the window; windows with fewer are left out). Fixed length because, with 5 to 32 points, the first full
training clustered by length: the window's vector is a max over time, and more points give larger maxima.

Channels: the 3 axes (see accelerometer.py) centred on each window, plus their magnitude. What is constant for
~8 s (road slope, a long curve) is not road vibration: in the 2nd full training "good" and "fair" only differed
in the mean of the X axis. Speed, turn rate, longitudinal acceleration and jerk are NOT channels (the encoder
used them to cluster curves); they stay in the metadata to check the clusters do not follow them.
"""

import numpy as np
import pandas as pd

from cleaning.accelerometer import AXES
from cleaning.sequence_set import SequenceSet
from cleaning.split import TRAIN
from config import RoadConditionCleaning

CHANNELS = AXES + ["acc_dyn_mag"]
NORMALISED_CHANNELS = ["acc_dyn_mag"]      # the axes are already scaled per vehicle and speed band
RULE_COLUMNS = {"roughness_index": "rule_roughness_index", "road_condition": "rule_road_condition",
                "traffic_flow": "rule_traffic_flow"}
WINDOW_COLUMNS = ["janela_key", "regime", "inicio", "osm_way", "osm_highway", "osm_surface", "road_ref",
                  "speed_limit_kmh", *RULE_COLUMNS]


def _centre_points(points: pd.DataFrame, cfg: RoadConditionCleaning) -> tuple[pd.DataFrame, pd.Series, np.ndarray, np.ndarray]:
    """The points_per_sequence central valid points of every window that has enough of them.

    Returns (those points, number of valid points of each kept window in sequence order, sequence index and
    position of each point)."""
    in_windows = points[points["janela_key"].notna()]
    valid = (in_windows["speed_kmh"] >= cfg.min_speed_kmh) & in_windows[AXES + ["jerk"]].notna().all(axis=1)
    valid_points = in_windows[valid]
    n_valid = valid_points.groupby("janela_key").size()
    keys = n_valid.index[n_valid >= cfg.points_per_sequence]

    valid_points = valid_points[valid_points["janela_key"].isin(keys)]
    sequence = valid_points["janela_key"].map(pd.Series(np.arange(len(keys)), index=keys)).to_numpy()
    skip = (n_valid.reindex(keys).to_numpy() - cfg.points_per_sequence) // 2     # long windows keep their centre
    position = valid_points.groupby("janela_key").cumcount().to_numpy() - skip[sequence]
    inside = (position >= 0) & (position < cfg.points_per_sequence)
    centre, sequence, position = valid_points[inside], sequence[inside], position[inside]
    if cfg.max_turn_rate_std_dps is not None:
        keys = _without_sharp_turns(centre, keys, cfg.max_turn_rate_std_dps)
        kept = centre["janela_key"].isin(keys).to_numpy()
        centre, position = centre[kept], position[kept]
        sequence = centre["janela_key"].map(pd.Series(np.arange(len(keys)), index=keys)).to_numpy()
    return centre.copy(), n_valid.reindex(keys), sequence, position


def _without_sharp_turns(centre: pd.DataFrame, keys: pd.Index, max_turn_rate_std_dps: float) -> pd.Index:
    """The windows whose centre points turn at most max_turn_rate_std_dps (std of the turn rate).

    Off by default: it is the fallback if the turning check (evaluation/explain.py) shows that "poor" still
    follows curves after the manoeuvre regression. A window without a known turn rate is kept."""
    turning = centre.groupby("janela_key")["yaw_dps"].std().reindex(keys)
    sharp = (turning > max_turn_rate_std_dps).to_numpy()          # NaN compares False: kept
    print(f"road condition: {sharp.sum():,} windows turning more than {max_turn_rate_std_dps} deg/s (std) left out")
    return keys[~sharp]


def _main_segment(selected: pd.DataFrame, keys: pd.Index) -> pd.Series:
    """Road segment where most of each sequence's points are (ties: the smallest id, for reproducibility)."""
    counts = selected.dropna(subset=["segment_id"]).groupby(["janela_key", "segment_id"]).size().rename("n").reset_index()
    main = (counts.sort_values(["n", "segment_id"], ascending=[False, True])
            .drop_duplicates("janela_key").set_index("janela_key")["segment_id"])
    return main.reindex(keys)


def build_road_condition_sequences(points: pd.DataFrame, windows: pd.DataFrame, cfg: RoadConditionCleaning,
                                   mean_std: dict | None = None) -> tuple[SequenceSet, dict]:
    """Sequences + metadata; mean_std of the normalised channels is fitted on training points unless given."""
    selected, n_valid, sequence, position = _centre_points(points, cfg)
    keys = n_valid.index
    selected[AXES] = selected[AXES] - selected.groupby("janela_key")[AXES].transform("mean")
    selected["acc_dyn_mag"] = np.sqrt((selected[AXES] ** 2).sum(axis=1))

    if mean_std is None:
        train = selected["split"] == TRAIN
        mean_std = {c: (float(selected.loc[train, c].mean()), float(selected.loc[train, c].std()))
                    for c in NORMALISED_CHANNELS}
    channel_values = selected[CHANNELS].copy()
    for channel, (mean, std) in mean_std.items():
        channel_values[channel] = (channel_values[channel] - mean) / (std or 1.0)
    channel_values = channel_values.clip(-cfg.max_abs_z, cfg.max_abs_z)

    values = np.zeros((len(keys), cfg.points_per_sequence, len(CHANNELS)), np.float32)
    mask = np.zeros((len(keys), cfg.points_per_sequence), bool)
    values[sequence, position] = channel_values.to_numpy(np.float32)
    mask[sequence, position] = True
    assert mask.all(), "every road condition sequence must have points_per_sequence points"

    in_windows = points[points["janela_key"].notna()]
    driving = (selected.groupby("janela_key")
               .agg(yaw_std_dps=("yaw_dps", "std"), lateral_acc_std_ms2=("acc_lat_ms2", "std"),
                    longitudinal_acc_std_ms2=("accel_long_ms2", "std"), mean_jerk=("jerk", "mean"))
               .reindex(keys).rename_axis("janela_key").reset_index())
    meta = (pd.DataFrame({"janela_key": keys,
                          "n_points": in_windows.groupby("janela_key").size().reindex(keys).to_numpy(),
                          "n_valid_points": n_valid.to_numpy()})
            .merge(windows[WINDOW_COLUMNS], on="janela_key", how="left")
            .merge(in_windows.groupby("janela_key").agg(session_id=("session_id", "first"), imei=("imei", "first"),
                                                         vehicle_id=("vehicle_id", "first"), split=("split", "first"),
                                                         speed_median_kmh=("speed_kmh", "median")).reset_index(),
                   on="janela_key")
            .merge(driving, on="janela_key")
            .rename(columns=RULE_COLUMNS))
    meta["segment_id"] = _main_segment(selected, keys).to_numpy()
    assert (meta["janela_key"].to_numpy() == np.asarray(keys)).all(), "metadata out of sequence order"
    print(f"road condition: {values.shape} sequences | "
          f"{in_windows['janela_key'].nunique() - len(keys):,} windows without a sequence (fewer than "
          f"{cfg.points_per_sequence} regular points above {cfg.min_speed_kmh:.0f} km/h, or turning too much) | "
          f"per vehicle {meta['vehicle_id'].value_counts().to_dict()}")
    return SequenceSet(values, mask, CHANNELS, meta), mean_std
