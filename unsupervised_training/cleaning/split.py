"""Train / validation split by session."""

import numpy as np
import pandas as pd

from config import SplitConfig

TRAIN = "train"
VALIDATION = "validation"
INFERENCE = "inference"


def validation_sessions(points: pd.DataFrame, cfg: SplitConfig) -> set[int]:
    """validation_fraction of the sessions of EACH vehicle (at least one), so every vehicle is on both sides.

    By session, not by window: windows of the same trip are near copies of each other, and having them on both
    sides would make the validation loss meaningless."""
    rng = np.random.default_rng(cfg.seed)
    vehicle_of_session = points.groupby("session_id")["vehicle_id"].first()
    chosen = set()
    for _, sessions in vehicle_of_session.groupby(vehicle_of_session):
        shuffled = rng.permutation(sessions.index.to_numpy())
        chosen.update(shuffled[:max(1, round(cfg.validation_fraction * len(shuffled)))])
    return {int(s) for s in chosen}


def split_labels(session_id: pd.Series, validation: set[int]) -> np.ndarray:
    return np.where(session_id.isin(validation), VALIDATION, TRAIN)
