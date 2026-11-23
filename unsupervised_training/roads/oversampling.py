"""Oversampling of the less driven road segments.

The data is dominated by a few commutes (veh01 has ~88 % of the road condition sequences, mostly the same
roads). Left alone, the encoder and the K-means learn those roads and treat the rest as noise. Each sequence is
drawn with weight n_windows(segment) ** -power: power 1 gives every segment the same total weight, 0 is no
oversampling, 0.5 (default) is in between (a segment with 4x more sequences gets 2x more draws, not 4x), so rare
segments are repeated without being seen dozens of times per epoch.
"""

import numpy as np
import pandas as pd

from config import RoadDataRule


def oversampling_weights(meta: pd.DataFrame, rule: RoadDataRule) -> np.ndarray:
    """Draw weight of each row (mean 1); rows without a segment get the weight of a one-sequence segment."""
    windows_per_segment = meta.groupby("segment_id")["segment_id"].transform("size").fillna(1).to_numpy(float)
    weights = windows_per_segment ** -rule.oversampling_power
    return weights / weights.mean()


def draw_epoch(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One epoch of row indices drawn with replacement by weight (as many draws as rows)."""
    return rng.choice(len(weights), size=len(weights), replace=True, p=weights / weights.sum())
