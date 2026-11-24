"""Held-out road segments: covered roads that no model ever trains on, where the benchmark is measured.

The choice is a hash of the segment id, not a random draw: a segment stays held out (or not) when new data arrives,
so the benchmark keeps testing on roads the models have never seen.
"""

import hashlib

import numpy as np
import pandas as pd

from config import RoadDataRule


def _hash_fraction(segment_id: str, seed: int) -> float:
    """Deterministic number in [0, 1) for a segment."""
    digest = hashlib.md5(f"{seed}:{segment_id}".encode()).hexdigest()
    return int(digest[:8], 16) / 0x1_0000_0000


def is_held_out(segment_ids: pd.Series, rule: RoadDataRule) -> np.ndarray:
    """True for the held_out_fraction of segments set aside for the benchmark (False without a segment)."""
    unique = segment_ids.dropna().unique()
    held = {s: _hash_fraction(s, rule.held_out_seed) < rule.held_out_fraction for s in unique}
    return segment_ids.map(held).fillna(False).astype(bool).to_numpy()


def segment_folds(segment_ids: pd.Series, n_folds: int, seed: int) -> np.ndarray:
    """Fold 0..n_folds-1 of each row's segment (-1 without a segment), stable like the held-out choice.

    The id is hashed with a "fold:" prefix so the folds do not line up with the held-out hash."""
    unique = segment_ids.dropna().unique()
    fold = {s: int(_hash_fraction(f"fold:{s}", seed) * n_folds) for s in unique}
    return segment_ids.map(fold).fillna(-1).astype(int).to_numpy()
