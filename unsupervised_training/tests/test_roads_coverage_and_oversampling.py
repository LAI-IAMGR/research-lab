import numpy as np
import pandas as pd

from config import RoadDataRule
from roads.coverage import on_covered_road
from roads.oversampling import draw_epoch, oversampling_weights
from training.ts2vec import TS2Vec


def meta_for(segment_sessions: dict) -> pd.DataFrame:
    rows = [{"segment_id": s, "session_id": session} for s, sessions in segment_sessions.items() for session in sessions]
    return pd.DataFrame(rows)


def test_covered_needs_enough_distinct_sessions():
    meta = meta_for({"a:0": [1, 1, 1, 1], "b:0": [1, 2, 3], "c:0": [1, 2]})
    covered = on_covered_road(meta, RoadDataRule(min_sessions=3, min_windows=3))
    assert list(meta.loc[covered, "segment_id"].unique()) == ["b:0"]


def test_rows_without_segment_are_never_covered():
    meta = pd.concat([meta_for({"a:0": [1, 2, 3]}), pd.DataFrame({"segment_id": [pd.NA], "session_id": [9]})])
    assert not on_covered_road(meta, RoadDataRule(min_sessions=1, min_windows=1))[-1]


def test_full_oversampling_gives_every_segment_the_same_weight():
    meta = meta_for({"busy:0": list(range(100)), "quiet:0": list(range(4))})
    weights = oversampling_weights(meta, RoadDataRule(oversampling_power=1.0))
    per_segment = pd.Series(weights).groupby(meta["segment_id"]).sum()
    assert np.isclose(per_segment["busy:0"], per_segment["quiet:0"])
    assert np.isclose(weights.mean(), 1)


def test_square_root_oversampling_is_in_between():
    meta = meta_for({"busy:0": list(range(100)), "quiet:0": list(range(4))})
    weights = oversampling_weights(meta, RoadDataRule(oversampling_power=0.5))
    assert np.isclose(weights[meta["segment_id"] == "quiet:0"][0] / weights[meta["segment_id"] == "busy:0"][0], 5)


def test_draw_epoch_follows_the_weights():
    rng = np.random.default_rng(0)
    drawn = draw_epoch(np.array([1.0, 0.0, 3.0]), rng)
    assert len(drawn) == 3 and 1 not in drawn


def test_weighted_batches_never_hold_the_same_sequence_twice():
    model = TS2Vec(n_channels=2, output_dim=4, hidden_dim=4, depth=1, batch_size=8, device="cpu")
    weights = np.r_[np.full(5, 50.0), np.ones(95)]       # five sequences drawn very often
    for batch in model._batches(np.full(100, 8), shuffle=True, weights=weights):
        assert len(batch) == len(np.unique(batch))
