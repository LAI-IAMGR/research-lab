"""Cut every session into windows: consecutive stretches on one road, sized by the speed regime.

A window closes when it reaches the length of its regime (urbano 100 m, estrada 300 m, autoestrada 850 m), when
the regime or the road ref changes, or when the session ends. Its key (`imei_firstTimestampMs`) does not change
when new days are added, so it identifies the window across runs (and in the API).
"""

import numpy as np
import pandas as pd

from config import WindowConfig

OSM_WINDOW_COLUMNS = ["osm_way", "osm_highway", "osm_refs", "osm_name", "osm_surface", "osm_maxspeed"]


def speed_regime(points: pd.DataFrame, cfg: WindowConfig) -> pd.Series:
    """urbano / estrada / autoestrada from the smoothed speed, so GPS noise does not flip it."""
    smooth = points.groupby("session_id")["speed_kmh"].transform(
        lambda s: s.rolling(cfg.speed_smoothing_points, center=True, min_periods=1).median())
    return pd.cut(smooth, [-np.inf, cfg.urban_max_kmh, cfg.road_max_kmh, np.inf],
                  labels=list(cfg.length_m)).astype(str)


def window_numbers(points: pd.DataFrame, cfg: WindowConfig) -> np.ndarray:
    """Window number of each point (points sorted by session and time; new_stretch marks a long pause)."""
    session, step_m = points["session_id"].to_numpy(), points["dist_m"].to_numpy()
    regime, ref = points["regime"].to_numpy(), points["via"].to_numpy()
    after_pause = points["new_stretch"].to_numpy()
    numbers = np.empty(len(points), dtype=np.int64)
    window, length_m, current_regime = -1, 0.0, None
    for i in range(len(points)):
        starts_new = (i == 0 or session[i] != session[i - 1] or after_pause[i] or regime[i] != current_regime
                      or ref[i] != ref[i - 1] or length_m >= cfg.length_m[current_regime])
        if starts_new:
            window, length_m, current_regime = window + 1, 0.0, regime[i]
        else:
            length_m += step_m[i]
        numbers[i] = window
    return numbers


def most_common_per_window(points: pd.DataFrame, column: str) -> pd.Series:
    """The most common non-empty value of a column among each window's points."""
    counts = points.dropna(subset=[column]).groupby(["janela_id", column]).size().rename("n").reset_index()
    return counts.sort_values("n", ascending=False).drop_duplicates("janela_id").set_index("janela_id")[column]


def cut_windows(points: pd.DataFrame, cfg: WindowConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (points with janela_id, one row per window with its measurements and road)."""
    points = points.copy()
    points["regime"] = speed_regime(points, cfg)
    points["janela_id"] = window_numbers(points, cfg)
    ## THE FIRST STEP OF A WINDOW BELONGS TO THE GAP BEFORE IT, NOT TO THE WINDOW
    points["dist_janela_m"] = np.where(points["janela_id"].diff() == 0, points["dist_m"], 0)

    windows = points.groupby("janela_id").agg(janela_key=("timestamp_ms", "first"), session_id=("session_id", "first"),
                                              imei=("imei", "first"), regime=("regime", "first"),
                                              inicio=("time", "min"), fim=("time", "max"),
                                              pontos=("time", "size"), dist_m=("dist_janela_m", "sum"))
    windows["janela_key"] = windows["imei"].astype(str) + "_" + windows["janela_key"].astype(str)
    windows["alvo_m"] = windows["regime"].map(cfg.length_m)
    windows["duracao_s"] = (windows["fim"] - windows["inicio"]).dt.total_seconds()
    windows["completa"] = windows["dist_m"] >= cfg.min_complete_fraction * windows["alvo_m"]

    windows["road_ref"] = points.groupby("janela_id")["via"].first().replace({"": np.nan, "?": np.nan})
    for column in OSM_WINDOW_COLUMNS:
        windows[column] = most_common_per_window(points, column)
    windows["osm_match_frac"] = points["osm_way"].notna().groupby(points["janela_id"]).mean()
    print(f"windows: {len(windows):,} in {windows['session_id'].nunique()} sessions")
    return points, windows
