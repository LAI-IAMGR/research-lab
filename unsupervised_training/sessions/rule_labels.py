"""Rule labels of the first (supervised) approach, kept as reference columns for the API and the evaluation.

Only the ones the API still has: road_condition and traffic_flow (the two targets, `<target>_label`) and anomaly
(`anomaly_label`). They are never a model input or target here: they were relative by construction (e.g.
road_condition is a percentile inside each vehicle / speed band / surface group, so every group always has ~10 %
"poor"). The supervised approach's other targets (road_group, surface_type, speed_compliance) are not computed.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import RuleLabelConfig
from sessions.windows import most_common_per_window

LABEL_TARGETS = ["road_condition", "traffic_flow", "anomaly"]
ACCELEROMETER_IO = ["io_17", "io_18", "io_19"]
IO_PARSE_CHUNK = 50_000     # rows parsed at once: one Python dict per row is ~1 kB, so parsing all at once needs GBs


def expand_io(io_json: pd.Series) -> pd.DataFrame:
    """One numeric column per IO id (io_<id>); text/hex values become NaN and all-NaN columns are dropped."""
    chunks = []
    for start in range(0, len(io_json), IO_PARSE_CHUNK):
        part = io_json.iloc[start:start + IO_PARSE_CHUNK]
        chunks.append(pd.DataFrame(part.map(json.loads).tolist(), index=part.index)
                      .apply(pd.to_numeric, errors="coerce").astype("float64"))
    io = pd.concat(chunks) if chunks else pd.DataFrame(index=io_json.index)
    io = io.dropna(axis=1, how="all")
    io = io[sorted(io.columns, key=int)]
    io.columns = [f"io_{c}" for c in io.columns]
    return io


def signed_16bit(values: pd.DataFrame) -> pd.DataFrame:
    """Undo the 16-bit wrap of signed IO values (the accelerometer arrives as 0..65535 on some trackers)."""
    return values.where(values <= 32767, values - 65536)


def _limit_from_maxspeed(value, zones: dict) -> float:
    """OSM maxspeed tag -> km/h ('PT:urban' zones included); NaN when it is not a number."""
    if pd.isna(value):
        return np.nan
    value = str(value).split(";")[0].strip()
    return float(zones[value]) if value in zones else (float(value) if value.isdigit() else np.nan)


def add_speed_limits(points: pd.DataFrame, cfg: RuleLabelConfig) -> pd.DataFrame:
    """Speed limit of each point: OSM maxspeed, otherwise the legal default of the road class (*_link: none)."""
    from_osm = points["osm_maxspeed"].map(lambda v: _limit_from_maxspeed(v, cfg.maxspeed_zones))
    default = points["osm_highway"].map(
        lambda c: np.nan if pd.isna(c) or c.endswith("_link") else cfg.default_limits_kmh.get(c, cfg.default_limit_other_kmh))
    points = points.copy()
    points["speed_limit_kmh"] = from_osm.fillna(default)
    points["speed_limit_source"] = np.where(from_osm.notna(), "osm", np.where(default.notna(), "default", None))
    return points


def rule_labels(points: pd.DataFrame, windows: pd.DataFrame, io: pd.DataFrame, cfg: RuleLabelConfig,
                min_match_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (windows with the rules' intermediate measurements, one rule label per target and window).

    A rule that cannot decide (no road, no limit, too few points) leaves the label empty."""
    windows = windows.copy()
    labels = pd.DataFrame(index=windows.index, columns=LABEL_TARGETS, dtype=object)
    on_road = windows["osm_match_frac"] >= min_match_fraction

    ## SURFACE (ONLY TO GROUP THE ROAD CONDITION RULE): OSM TAG GROUPED; MOTORWAYS/TRUNKS WITHOUT A TAG ARE PAVED
    surface = windows["osm_surface"].map(cfg.surface_classes)
    surface = surface.mask(surface.isna() & windows["osm_highway"].isin(cfg.highway_classes), "paved").where(on_road)

    ## SPEED LIMIT MEASUREMENTS (API COLUMNS): SHARE OF POINTS ABOVE LIMIT + TOLERANCE
    by_window = points.groupby("janela_id")
    has_limit = points["speed_limit_kmh"].notna()
    windows["speed_limit_kmh"] = by_window["speed_limit_kmh"].median()
    windows["speed_limit_source"] = most_common_per_window(points, "speed_limit_source")
    windows["over_limit_frac"] = (points["speed_kmh"] > points["speed_limit_kmh"] + cfg.speed_tolerance_kmh)[
        has_limit].groupby(points["janela_id"]).mean()
    windows["far_over_frac"] = (points["speed_kmh"] > points["speed_limit_kmh"] + cfg.far_over_kmh)[
        has_limit].groupby(points["janela_id"]).mean()
    limit_known = on_road & (has_limit.groupby(points["janela_id"]).mean() >= 0.5)

    ## TRAFFIC FLOW: AVERAGE SPEED (STOPS INCLUDED: THEY ARE THE TIME GAPS) / LIMIT
    windows["avg_speed_kmh"] = windows["dist_m"] / windows["duracao_s"].replace(0, np.nan) * 3.6
    ratio = windows["avg_speed_kmh"] / windows["speed_limit_kmh"]
    flow = np.select([ratio >= cfg.flow_free_ratio, ratio >= cfg.flow_slow_ratio], ["free", "slow"], "congested")
    labels["traffic_flow"] = pd.Series(flow, index=windows.index).where(limit_known & ratio.notna())

    ## ROAD CONDITION: SPREAD OF THE ACCELEROMETER MAGNITUDE, RANKED WITHIN VEHICLE x SPEED BAND x SURFACE
    acceleration = signed_16bit(io.reindex(columns=ACCELEROMETER_IO))
    magnitude = np.sqrt((acceleration ** 2).sum(axis=1, min_count=3))
    fast = points["speed_kmh"] >= cfg.rough_min_kmh
    spread = magnitude[fast].groupby(points.loc[fast, "janela_id"]).agg(["std", "count"])
    groups = windows[["imei"]].assign(std=spread["std"].where(spread["count"] >= cfg.rough_min_points),
                                      band=by_window["speed_kmh"].median() // cfg.rough_speed_band_kmh,
                                      surface=surface.fillna("?"))
    windows["roughness_index"] = 100 * groups.groupby(["imei", "band", "surface"])["std"].rank(pct=True)
    condition = np.select([windows["roughness_index"] <= 100 * cfg.condition_good_percentile,
                           windows["roughness_index"] <= 100 * cfg.condition_fair_percentile], ["good", "fair"], "poor")
    labels["road_condition"] = pd.Series(condition, index=windows.index).where(windows["roughness_index"].notna())

    ## ANOMALY: CRASH EVENT FROM THE TRACKER (IO 247) OR EXTREME VIBRATION
    no_io = pd.Series(np.nan, index=points.index)
    windows["crash_events"] = (io.get("io_247", no_io) > 0).groupby(points["janela_id"]).sum()
    windows["harsh_events"] = io.get("io_253", no_io).isin([1, 2, 3]).groupby(points["janela_id"]).sum()
    anomaly = (windows["crash_events"] > 0) | (windows["roughness_index"] > 100 * cfg.anomaly_rough_percentile)
    labels["anomaly"] = anomaly.astype(int).astype(object).where(
        windows["roughness_index"].notna() | (windows["crash_events"] > 0))
    return windows, labels


def apply_manual_labels(windows: pd.DataFrame, labels: pd.DataFrame, manual_csv: Path) -> pd.DataFrame:
    """Final label = the manual one (labels_janelas.csv, by janela_key) when there is one, else the rule's."""
    if manual_csv.exists():
        manual = pd.read_csv(manual_csv, dtype=str).set_index("janela_key")
    else:
        manual = pd.DataFrame(index=pd.Index([], name="janela_key"))
    manual = manual.reindex(columns=LABEL_TARGETS).astype(object)
    manual = manual.reindex(windows["janela_key"]).set_axis(windows.index)
    windows = windows.copy()
    windows[LABEL_TARGETS] = manual.combine_first(labels[LABEL_TARGETS])
    windows["labels_manuais"] = manual.notna().sum(axis=1)
    return windows
