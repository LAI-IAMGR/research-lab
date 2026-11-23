"""Same road, another day: partners for the road condition encoder's cross-session loss.

For each training sequence, a partner is drawn among the training sequences of the same road segment driven in a
DIFFERENT session. The encoder is then asked to give both the same vector (and different vectors from the other
pairs of the batch): what stays the same across days is the road, what changes is the driver, the car and the
day. Held-out segments never appear here, so consistency measured on them stays an honest check.
"""

import numpy as np
import pandas as pd


class RoadPairs:
    """Partner lookup over the training arrays (row positions aligned with them)."""

    def __init__(self, segment_ids: np.ndarray, session_ids: np.ndarray):
        self.segment_codes, _ = pd.factorize(pd.Series(segment_ids))
        self.session_ids = np.asarray(session_ids)
        order = np.argsort(self.segment_codes, kind="stable")
        bounds = np.searchsorted(self.segment_codes[order], np.arange(self.segment_codes.max() + 2))
        self.rows_by_segment = [order[bounds[c]:bounds[c + 1]] for c in range(len(bounds) - 1)]

    def subset(self, keep: np.ndarray) -> "RoadPairs":
        """The same lookup restricted to the kept rows (positions renumbered)."""
        return RoadPairs(np.asarray(self.segment_codes)[keep], self.session_ids[keep])

    def partners(self, rows: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """(positions in `rows` that have a partner, the partner row of each)."""
        anchors, partners = [], []
        for position, row in enumerate(rows):
            candidates = self.rows_by_segment[self.segment_codes[row]]
            candidates = candidates[self.session_ids[candidates] != self.session_ids[row]]
            if len(candidates):
                anchors.append(position)
                partners.append(candidates[rng.integers(len(candidates))])
        return np.asarray(anchors, dtype=int), np.asarray(partners, dtype=int)
