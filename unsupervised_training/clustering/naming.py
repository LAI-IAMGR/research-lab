"""Give each K-means cluster one of the API's classes, from what its windows look like.

Several clusters may get the same class (e.g. four urban_flow clusters at different speeds): K is larger than
the number of classes so that rare behaviour (stopped windows, ~2 %) gets a centroid of its own.
"""

import pandas as pd

from config import ROAD_CONDITION_CLASSES, TRAFFIC_FLOW_CLASSES

ROAD_CONDITION_NAMES = {2: ["good", "poor"], 3: ["good", "fair", "poor"]}

# Tested in this order on each cluster's medians and window fractions (not means: in the 2nd full training a
# cluster with ~10 % stopped windows and ~77 % steady cruising had a mean stopped fraction of 0.16 and was named
# stop-and-go).
TRAFFIC_RULES = [
    ("stopped", lambda c: c["median_stopped_fraction"] >= 0.5),     # traffic lights, queues, idling
    ("stop_and_go", lambda c: c["share_with_stops"] >= 0.5),
    ("slow", lambda c: c["median_speed_kmh"] < 30),
    ("urban_flow", lambda c: c["median_speed_kmh"] < 60),
    ("road_flow", lambda c: c["median_speed_kmh"] < 80),             # national roads
    ("highway_flow", lambda c: True),
]


def name_road_condition_clusters(vibration_by_cluster: pd.Series) -> dict[int, str]:
    """Order clusters by mean vibration (scaled accelerometer magnitude): least vibration = good."""
    order = vibration_by_cluster.sort_values().index
    if len(order) not in ROAD_CONDITION_NAMES:
        raise ValueError(f"road condition K = {len(order)}: the API only has {ROAD_CONDITION_CLASSES}; use K = 2 or 3")
    return dict(zip(order, ROAD_CONDITION_NAMES[len(order)]))


def traffic_cluster_stats(meta: pd.DataFrame, clusters, stopped_window_min_fraction: float) -> pd.DataFrame:
    with_stops = meta["stopped_fraction"] >= stopped_window_min_fraction
    return (meta.assign(cluster=clusters, with_stops=with_stops).groupby("cluster")
            .agg(median_speed_kmh=("mean_speed_kmh", "median"), share_with_stops=("with_stops", "mean"),
                 median_stopped_fraction=("stopped_fraction", "median")))


def name_traffic_clusters(stats: pd.DataFrame) -> dict[int, str]:
    names = {cluster: next(name for name, rule in TRAFFIC_RULES if rule(row)) for cluster, row in stats.iterrows()}
    assert set(names.values()) <= set(TRAFFIC_FLOW_CLASSES)
    return names


def name_traffic_windows(meta: pd.DataFrame, stopped_window_min_fraction: float) -> pd.Series:
    """The traffic class of each window by TRAFFIC_RULES alone, each window as a cluster of one (no model).

    The benchmark's rules baseline: the classes are defined by these thresholds anyway, so a model is only worth
    its encoder if its classes are more consistent across sessions than the thresholds applied to each window."""
    stats = pd.DataFrame({"median_stopped_fraction": meta["stopped_fraction"],
                          "share_with_stops": (meta["stopped_fraction"] >= stopped_window_min_fraction).astype(float),
                          "median_speed_kmh": meta["mean_speed_kmh"]}, index=meta.index)
    return pd.Series(name_traffic_clusters(stats), name="rule_class").reindex(meta.index)


def ordered_classes(cluster_classes: dict[int, str], all_classes: tuple[str, ...]) -> list[str]:
    """The classes that occur, in the API's order."""
    return [c for c in all_classes if c in set(cluster_classes.values())]
