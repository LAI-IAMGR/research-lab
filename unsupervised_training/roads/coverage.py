"""Which road segments have enough data to train on and to classify.

A segment counts as covered when it was driven in at least min_sessions different sessions (and has at least
min_windows sequences). With 3+ sessions, one session that disagrees (a harsh manoeuvre, a different driver) is
outvoted by the median of the road profile; with 2 it decides half the result.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cleaning.split import TRAIN, VALIDATION
from config import RoadDataRule
from roads.holdout import is_held_out


def segment_coverage(meta: pd.DataFrame) -> pd.DataFrame:
    """Sessions and sequences per road segment (rows without a segment are ignored)."""
    on_road = meta.dropna(subset=["segment_id"])
    return on_road.groupby("segment_id").agg(n_sessions=("session_id", "nunique"), n_windows=("session_id", "size"))


def covered_segments(meta: pd.DataFrame, rule: RoadDataRule) -> pd.Index:
    coverage = segment_coverage(meta)
    enough = (coverage["n_sessions"] >= rule.min_sessions) & (coverage["n_windows"] >= rule.min_windows)
    return coverage.index[enough]


def on_covered_road(meta: pd.DataFrame, rule: RoadDataRule) -> np.ndarray:
    """True for every sequence whose segment has enough data (counted over all the sequences given)."""
    return meta["segment_id"].isin(covered_segments(meta, rule)).to_numpy()


@dataclass(frozen=True)
class RowRoles:
    """What each sequence is used for: training, early stopping / calibration, or the benchmark."""

    covered: np.ndarray       # on a segment with enough sessions
    held_out: np.ndarray      # covered, on a benchmark segment: never trained on
    train: np.ndarray         # covered, not held out, training session
    validation: np.ndarray    # covered, not held out, validation session


def row_roles(meta: pd.DataFrame, rule: RoadDataRule) -> RowRoles:
    covered = on_covered_road(meta, rule)
    held_out = covered & is_held_out(meta["segment_id"], rule)
    usable = covered & ~held_out
    return RowRoles(covered=covered, held_out=held_out, train=usable & (meta["split"] == TRAIN).to_numpy(),
                    validation=usable & (meta["split"] == VALIDATION).to_numpy())


def coverage_summary(meta: pd.DataFrame, rule: RoadDataRule) -> str:
    covered = on_covered_road(meta, rule)
    n_segments = len(covered_segments(meta, rule))
    return (f"{covered.mean():.1%} of {len(meta):,} sequences on {n_segments:,} segments driven in "
            f">= {rule.min_sessions} sessions")
