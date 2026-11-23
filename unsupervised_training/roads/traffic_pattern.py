"""The traffic a road usually has: from all the sessions on a segment, at the finest time detail with data.

The goal is a pattern of the road ("on weekdays at 17h this segment is slow"), not of one trip. Levels are tried
from finest to coarsest (config TrafficPatternConfig.levels): segment + day type + hour, then segment + hour, then
the segment all day. A traffic window takes the first level whose slot was driven in at least min_sessions
sessions. With the data up to 2026-10-16 the finest level covered 16 % of the windows and the segment level 67 %;
as data grows, more windows move to the finer levels by themselves.
"""

import numpy as np
import pandas as pd

from config import RoadDataRule, TrafficPatternConfig
from roads.profile import probability_columns, profiles


def level_name(keys: tuple) -> str:
    """('segment_id', 'day_type', 'hour') -> 'segment_id+day_type+hour'."""
    return "+".join(keys)


def pattern_tables(traffic: pd.DataFrame, classes: list[str], cfg: TrafficPatternConfig,
                   rule: RoadDataRule) -> dict[tuple, pd.DataFrame]:
    """Profile of every slot at every level (only the slots with enough sessions)."""
    slot_rule = RoadDataRule(min_sessions=cfg.min_sessions, min_windows=1,
                             recency_half_life_days=rule.recency_half_life_days)
    tables = {}
    for keys in cfg.levels:
        table = profiles(traffic, classes, slot_rule, keys, time_column="start")
        tables[keys] = table[table["covered"]]
    return tables


def window_patterns(traffic: pd.DataFrame, tables: dict[tuple, pd.DataFrame]) -> pd.DataFrame:
    """For each traffic window: the class, confidence, sessions and level of its road's pattern (NaN if none)."""
    result = pd.DataFrame(index=traffic.index, columns=["pattern_class", "pattern_confidence", "pattern_sessions",
                                                         "pattern_level"], dtype=object)
    pending = pd.Series(True, index=traffic.index)
    for keys, table in tables.items():
        found = traffic[pending].join(table[["road_class", "road_confidence", "n_sessions"]], on=list(keys))
        found = found.dropna(subset=["road_class"])
        result.loc[found.index] = np.column_stack([found["road_class"], found["road_confidence"],
                                                   found["n_sessions"], np.full(len(found), level_name(keys))])
        pending[found.index] = False
    result["pattern_confidence"] = pd.to_numeric(result["pattern_confidence"])
    result["pattern_sessions"] = pd.to_numeric(result["pattern_sessions"])
    return result


def profile_table(tables: dict[tuple, pd.DataFrame], classes: list[str], traffic: pd.DataFrame) -> pd.DataFrame:
    """Every covered slot of every level in one table, with the segment's centre for maps."""
    centres = traffic.groupby("segment_id")[["lat_mean", "lon_mean"]].mean()
    rows = []
    for keys, table in tables.items():
        rows.append(table.reset_index().assign(level=level_name(keys)))
    out = pd.concat(rows, ignore_index=True).join(centres, on="segment_id")
    columns = ["level", "segment_id", "day_type", "hour", "road_class", "road_confidence", "n_sessions", "n_windows",
               "session_agreement", "lat_mean", "lon_mean", *probability_columns(classes)]
    out = out.reindex(columns=columns).rename(columns={"road_class": "traffic_class", "road_confidence": "confidence"})
    return out.round(4)
