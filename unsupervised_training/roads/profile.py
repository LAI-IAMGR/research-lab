"""Road profile: the class of a road (or a road at a time of day) from ALL the sessions that drove it.

The road is the same on different days; a single pass is not. In the 3rd full training, 21 % of the passes over
a segment driven in 3+ sessions disagreed with the other sessions, and the passes that called a good road poor
had higher jerk than the agreeing ones on the same segment in 84 % of the cases (higher longitudinal
acceleration in 67 %) at the same speed: harsher driving, not a worse road.

How: each session's windows on the segment (and time slot, for traffic) are averaged first, so a session with many
windows there counts once; then the median over sessions of each class probability, renormalised. With 3+
sessions one deviating session cannot move the median much: removing any single session changed the class of
only 5 % of the segments. With recency_half_life_days set, the median is weighted and newer sessions count more.
"""

import numpy as np
import pandas as pd

from config import RoadDataRule

SEGMENT_KEY = ("segment_id",)


def probability_columns(classes: list[str]) -> list[str]:
    return [f"p_{c}" for c in classes]


def per_session_probabilities(meta: pd.DataFrame, classes: list[str], keys=SEGMENT_KEY,
                              time_column: str | None = None) -> pd.DataFrame:
    """Mean class probabilities of each (keys..., session) pass, with its window count and start time."""
    columns = probability_columns(classes)
    rows = meta.dropna(subset=list(keys))
    groups = rows.groupby([*keys, "session_id"])
    passes = groups[columns].mean()
    passes["n_windows"] = groups.size()
    if time_column is not None:
        passes["session_time"] = pd.to_datetime(groups[time_column].min(), utc=True, format="ISO8601")
    return passes.reset_index()


def weighted_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Per column, the value where the cumulative weight reaches half (plain median when weights are equal)."""
    if np.allclose(weights, weights[0]):
        return np.median(values, axis=0)
    result = np.empty(values.shape[1])
    for j in range(values.shape[1]):
        order = np.argsort(values[:, j])
        cumulative = np.cumsum(weights[order])
        result[j] = values[order, j][np.searchsorted(cumulative, cumulative[-1] / 2)]
    return result


def session_weights(passes: pd.DataFrame, half_life_days: float | None) -> np.ndarray:
    """1 for every session, or 0.5 ** (age / half-life) with the age counted from the newest session."""
    if half_life_days is None or "session_time" not in passes:
        return np.ones(len(passes))
    age_days = (passes["session_time"].max() - passes["session_time"]).dt.total_seconds() / 86_400
    return 0.5 ** (age_days.to_numpy() / half_life_days)


def profiles(meta: pd.DataFrame, classes: list[str], rule: RoadDataRule, keys=SEGMENT_KEY,
             time_column: str | None = None) -> pd.DataFrame:
    """One row per key (segment, or segment + time slot): sessions, windows, profile probabilities, class,
    confidence, share of sessions that agree with it, and whether it has enough sessions to be used."""
    columns = probability_columns(classes)
    passes = per_session_probabilities(meta, classes, keys, time_column)
    passes["weight"] = session_weights(passes, rule.recency_half_life_days)
    keys = list(keys)
    if rule.recency_half_life_days is None:
        profile = passes.groupby(keys)[columns].median()
    else:
        profile = passes.groupby(keys)[[*columns, "weight"]].apply(
            lambda g: pd.Series(weighted_median(g[columns].to_numpy(), g["weight"].to_numpy()), index=columns))
    profile = profile.div(profile.sum(axis=1).replace(0, np.nan), axis=0)
    profile["n_sessions"] = passes.groupby(keys).size()
    profile["n_windows"] = passes.groupby(keys)["n_windows"].sum()
    profile["road_class"] = np.asarray(classes)[profile[columns].to_numpy().argmax(axis=1)]
    profile["road_confidence"] = profile[columns].to_numpy().max(axis=1)
    session_class = np.asarray(classes)[passes[columns].to_numpy().argmax(axis=1)]
    profile_class = passes.join(profile["road_class"], on=keys)["road_class"].to_numpy()
    profile["session_agreement"] = pd.Series(session_class == profile_class).groupby(
        [passes[k] for k in keys]).mean()
    profile["covered"] = (profile["n_sessions"] >= rule.min_sessions) & (profile["n_windows"] >= rule.min_windows)
    return profile


def road_profiles(meta: pd.DataFrame, classes: list[str], rule: RoadDataRule) -> pd.DataFrame:
    """Road condition of each segment over all its sessions (indexed by segment_id)."""
    time_column = "inicio" if "inicio" in meta else None
    return profiles(meta, classes, rule, SEGMENT_KEY, time_column)


def leave_one_session_out_changes(meta: pd.DataFrame, classes: list[str], min_sessions: int) -> float:
    """Share of (segment, removed session) pairs where dropping that one session changes the road's class.

    Only segments with at least min_sessions + 1 sessions, so the profile without it is still covered."""
    columns = probability_columns(classes)
    passes = per_session_probabilities(meta, classes)
    changes = []
    for _, segment in passes.groupby("segment_id"):
        if len(segment) < min_sessions + 1:
            continue
        probabilities = segment[columns].to_numpy()
        full = np.median(probabilities, axis=0).argmax()
        changes.extend(np.median(np.delete(probabilities, i, axis=0), axis=0).argmax() != full
                       for i in range(len(segment)))
    return float(np.mean(changes)) if changes else np.nan
