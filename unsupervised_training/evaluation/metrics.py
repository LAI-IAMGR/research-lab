"""Metrics without labels.

Road condition is a property of the road, so the main check is consistency across sessions: does the same road
segment, driven on different days, get the same class? The bar to beat is not plain chance but chance that
keeps the speed band, the road class and the turn band (classes shuffled only inside each group): what we would
get if the class only depended on those. Everything else checks the classes do not follow something that is not
the road: vehicle, speed, road type, turning.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score

SPEED_BAND_KMH = 20
LAST_SPEED_BAND = 6
TURN_BANDS = 5                  # quintiles of the window's turn rate variability
UNKNOWN_TURN_BAND = -1
## WHAT THE ROAD CONDITION CHANCE REFERENCE KEEPS (COLUMNS ADDED BY with_road_condition_strata)
ROAD_CONDITION_STRATA = ["_band", "_road_class", "_turn_band"]
ROAD_CONDITION_STRATA_WITHOUT_TURNING = ["_band", "_road_class"]
STOP_CLASSES = ("stopped", "stop_and_go")


def consistency(frame: pd.DataFrame, column: str, unit: str = "segment_id") -> float:
    """Share of sessions agreeing with the most common class of the unit, over units driven in >= 2 sessions.

    Each session's class on a unit is the most common among its windows there."""
    rows = frame.dropna(subset=[unit, column])
    per_session = rows.groupby([unit, "session_id"])[column].agg(lambda s: s.mode().iat[0]).reset_index()
    per_unit = per_session.groupby(unit)[column]
    sessions = per_unit.size()
    agreeing = per_unit.agg(lambda s: s.value_counts().iat[0])
    repeated = sessions >= 2
    if not repeated.any():
        return np.nan               # no unit was driven twice: consistency cannot be measured
    return float(agreeing[repeated].sum() / sessions[repeated].sum())


def chance_consistency(frame: pd.DataFrame, column: str, rng: np.random.Generator, by: list[str] | None = None,
                       repeats: int = 5, unit: str = "segment_id") -> float:
    """Consistency with the classes shuffled (inside each group of `by` when given)."""
    def shuffled() -> pd.Series:
        if by is None:
            return pd.Series(rng.permutation(frame[column].to_numpy()), index=frame.index)
        return frame.groupby(by)[column].transform(lambda s: rng.permutation(s.to_numpy()))
    return float(np.mean([consistency(frame.assign(**{column: shuffled()}), column, unit) for _ in range(repeats)]))


def gain(value: float, reference: float) -> float:
    """How much of the distance from the reference to perfect consistency (1) was gained.

    NaN when the reference is already perfect (e.g. every window of a turn band has the same class): there is
    nothing to gain, and the division would be by zero."""
    if np.isnan(reference) or reference >= 1:
        return np.nan
    return (value - reference) / (1 - reference)


def vehicle_deviation(frame: pd.DataFrame, column: str) -> float:
    """Largest gap between a class's share in one vehicle and overall (NMI misses a small vehicle in one class)."""
    per_vehicle = pd.crosstab(frame["vehicle_id"], frame[column], normalize="index")
    return float((per_vehicle - frame[column].value_counts(normalize=True)).abs().max().max())


def nmi(a, b) -> float:
    return float(normalized_mutual_info_score(a, b))


def speed_band(speed_kmh: pd.Series) -> pd.Series:
    return (speed_kmh // SPEED_BAND_KMH).clip(upper=LAST_SPEED_BAND)


def turn_band(yaw_std_dps: pd.Series) -> pd.Series:
    """Quintile of the turn rate variability of each window (UNKNOWN_TURN_BAND without one).

    Quintiles of the windows given, not fixed edges: the bands only have to group windows that turn alike."""
    bands = pd.qcut(yaw_std_dps, TURN_BANDS, labels=False, duplicates="drop")
    return bands.fillna(UNKNOWN_TURN_BAND).astype(int)


def with_road_condition_strata(frame: pd.DataFrame) -> pd.DataFrame:
    """Adds the groups the road condition chance reference keeps: speed band, road class and turn band.

    Why turning too: "poor" windows turned ~3x more than "good" ones in the 5th training. If the classes only
    followed curves, a curvy road would still get the same class every day; shuffling inside the turn band
    takes that free consistency away from the gain."""
    return frame.assign(_band=speed_band(frame["speed_median_kmh"]), _road_class=frame["osm_highway"].fillna("?"),
                        _turn_band=turn_band(frame["yaw_std_dps"]))


def stop_recall(frame: pd.DataFrame, column: str, stopped_window_min_fraction: float) -> float:
    """Share of the windows with stops (>= stopped_window_min_fraction of the time stopped) given a stop class."""
    with_stops = frame["stopped_fraction"] >= stopped_window_min_fraction
    if not with_stops.any():
        return np.nan
    return float(frame.loc[with_stops, column].isin(STOP_CLASSES).mean())


def speed_only_classes(frame: pd.DataFrame, column: str) -> np.ndarray:
    """Classes by speed quantiles with the clusters' proportions (context: how constant speed is on a road)."""
    cuts = np.cumsum(frame[column].value_counts(normalize=True).to_numpy())[:-1]
    return np.searchsorted(cuts, frame["speed_median_kmh"].rank(pct=True, method="first").to_numpy())


def dissenting_passes(passes: pd.DataFrame, road_class: pd.Series, classes: list[str]) -> pd.Series:
    """True for every (segment, session) pass whose own class differs from the segment's road profile."""
    own = np.asarray(classes)[passes[[f"p_{c}" for c in classes]].to_numpy().argmax(axis=1)]
    return pd.Series(own != passes["segment_id"].map(road_class).to_numpy(), index=passes.index)
