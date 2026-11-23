"""Metrics without labels.

Road condition is a property of the road, so the main check is consistency across sessions: does the same road
segment, driven on different days, get the same class? The bar to beat is not plain chance but chance that
keeps the speed band and road class (classes shuffled only inside each group): what we would get if the class
only depended on those. Everything else checks the classes do not follow something that is not the road:
vehicle, speed, road type, turning.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score

SPEED_BAND_KMH = 20
LAST_SPEED_BAND = 6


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
    """How much of the distance from the reference to perfect consistency (1) was gained."""
    return (value - reference) / (1 - reference)


def vehicle_deviation(frame: pd.DataFrame, column: str) -> float:
    """Largest gap between a class's share in one vehicle and overall (NMI misses a small vehicle in one class)."""
    per_vehicle = pd.crosstab(frame["vehicle_id"], frame[column], normalize="index")
    return float((per_vehicle - frame[column].value_counts(normalize=True)).abs().max().max())


def nmi(a, b) -> float:
    return float(normalized_mutual_info_score(a, b))


def speed_band(speed_kmh: pd.Series) -> pd.Series:
    return (speed_kmh // SPEED_BAND_KMH).clip(upper=LAST_SPEED_BAND)


def speed_only_classes(frame: pd.DataFrame, column: str) -> np.ndarray:
    """Classes by speed quantiles with the clusters' proportions (context: how constant speed is on a road)."""
    cuts = np.cumsum(frame[column].value_counts(normalize=True).to_numpy())[:-1]
    return np.searchsorted(cuts, frame["speed_median_kmh"].rank(pct=True, method="first").to_numpy())


def dissenting_passes(passes: pd.DataFrame, road_class: pd.Series, classes: list[str]) -> pd.Series:
    """True for every (segment, session) pass whose own class differs from the segment's road profile."""
    own = np.asarray(classes)[passes[[f"p_{c}" for c in classes]].to_numpy().argmax(axis=1)]
    return pd.Series(own != passes["segment_id"].map(road_class).to_numpy(), index=passes.index)
