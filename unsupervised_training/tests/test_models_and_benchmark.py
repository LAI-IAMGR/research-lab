import numpy as np
import pandas as pd
import pytest
import torch

from config import BenchmarkConfig, RoadDataRule, TrafficPatternConfig
from evaluation.benchmark import select_models
from roads.holdout import is_held_out
from roads.traffic_pattern import pattern_tables, window_patterns
from training.gru_autoencoder import GRUAutoencoder
from training.road_pairs import RoadPairs
from training.ts2vec import TS2Vec


def test_held_out_segments_stay_the_same_when_data_grows():
    small = pd.Series([f"way:{i}" for i in range(200)])
    grown = pd.concat([small, pd.Series([f"new:{i}" for i in range(300)])], ignore_index=True)
    rule = RoadDataRule(held_out_fraction=0.2)
    assert (is_held_out(small, rule) == is_held_out(grown, rule)[:200]).all()
    assert 0.1 < is_held_out(grown, rule).mean() < 0.3


def test_road_pairs_come_from_the_same_segment_and_another_session():
    pairs = RoadPairs(np.array(["a", "a", "a", "b"]), np.array([1, 1, 2, 3]))
    anchors, partners = pairs.partners(np.arange(4), np.random.default_rng(0))
    assert list(anchors) == [0, 1, 2]                   # segment b has only one session: no partner
    assert list(partners[:2]) == [2, 2] and partners[2] in (0, 1)


def test_ts2vec_with_road_pairs_trains_and_encodes():
    rng = np.random.default_rng(0)
    values, mask = rng.normal(size=(40, 8, 4)).astype(np.float32), np.ones((40, 8), bool)
    pairs = RoadPairs(np.repeat(["a", "b", "c", "d"], 10), np.tile(np.arange(10), 4))
    model = TS2Vec(n_channels=4, output_dim=16, hidden_dim=8, depth=2, batch_size=16, device="cpu",
                   road_pairs=pairs, pair_weight=0.5)
    model.fit(values, mask, epochs=1, verbose=False)
    assert model.encode(values, mask).shape == (40, 16)


def test_ts2vec_validation_batches_leave_the_road_pairs_out():
    rng = np.random.default_rng(0)
    values, mask = rng.normal(size=(40, 8, 4)).astype(np.float32), np.ones((40, 8), bool)
    pairs = RoadPairs(np.repeat(["a", "b"], 10), np.tile(np.arange(10), 2))       # pairs over the 20 training rows
    model = TS2Vec(n_channels=4, output_dim=16, hidden_dim=8, depth=2, batch_size=16, device="cpu",
                   road_pairs=pairs, pair_weight=0.5)
    ## VALIDATION BIGGER THAN TRAINING: A VALIDATION BATCH LOOKING UP PAIRS WOULD INDEX PAST THE TRAINING ARRAYS
    history = model.fit(values[:20], mask[:20], values, mask, epochs=1, verbose=False)
    assert np.isfinite(history[0][2])


@pytest.mark.parametrize("model_class", [TS2Vec, GRUAutoencoder])
def test_validation_loss_sees_the_training_noise_and_repeats(model_class):
    """Early stopping must watch the task the model trains on: on clean crops TS2Vec's validation loss fell to ~0."""
    rng = np.random.default_rng(0)
    values, mask = rng.normal(size=(32, 8, 3)).astype(np.float32), np.ones((32, 8), bool)
    lengths = np.full(32, 8)
    model = model_class(n_channels=3, output_dim=16, hidden_dim=8, batch_size=16, device="cpu",
                        dropout_channels=[0, 1], dropout_probability=1.0)
    noisy = model.validation_loss(values, mask, lengths)
    assert model.validation_loss(values, mask, lengths) == noisy        # same crops, masks and noise every epoch
    model.dropout_probability = 0.0
    assert model.validation_loss(values, mask, lengths) != noisy        # the training's channel dropout counts


def test_validation_does_not_change_what_training_draws():
    rng = np.random.default_rng(0)
    values, mask = rng.normal(size=(48, 8, 4)).astype(np.float32), np.ones((48, 8), bool)

    def training_losses(validation_values, validation_mask) -> list[float]:
        model = TS2Vec(n_channels=4, output_dim=16, hidden_dim=8, depth=2, batch_size=16, device="cpu")
        history = model.fit(values, mask, validation_values, validation_mask, epochs=3, patience=10, verbose=False)
        return [training_loss for _, training_loss, _ in history]

    assert training_losses(values[:16], mask[:16]) == training_losses(None, None)


def test_gru_autoencoder_learns_to_rebuild_and_gives_one_vector_per_window():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    values, mask = rng.normal(size=(64, 12, 3)).astype(np.float32), np.ones((64, 12), bool)
    model = GRUAutoencoder(n_channels=3, output_dim=16, hidden_dim=16, layers=2, batch_size=16, device="cpu",
                           learning_rate=1e-2)
    history = model.fit(values, mask, values, mask, epochs=15, patience=15, verbose=False)
    assert history[-1][2] < history[0][2]                 # validation reconstruction error goes down
    assert model.encode(values, mask).shape == (64, 16)
    assert not np.allclose(model.encode_perturbed(values, mask), model.encode(values, mask))


def test_traffic_pattern_falls_back_to_coarser_slots():
    rows = []
    for session in range(3):        # 3 sessions on the segment, but each at a different hour
        rows.append({"segment_id": "s:0", "session_id": session, "day_type": "weekday", "hour": 8 + session,
                     "start": pd.Timestamp("2026-11-02", tz="UTC"), "p_slow": 0.9, "p_urban_flow": 0.1})
    for session in range(3, 6):     # 3 sessions at the same slot
        rows.append({"segment_id": "s:1", "session_id": session, "day_type": "weekday", "hour": 17,
                     "start": pd.Timestamp("2026-11-02", tz="UTC"), "p_slow": 0.2, "p_urban_flow": 0.8})
    traffic = pd.DataFrame(rows)
    tables = pattern_tables(traffic, ["slow", "urban_flow"], TrafficPatternConfig(), RoadDataRule())
    patterns = window_patterns(traffic, tables)
    assert set(patterns.loc[traffic["segment_id"] == "s:0", "pattern_level"]) == {"segment_id"}
    assert set(patterns.loc[traffic["segment_id"] == "s:1", "pattern_level"]) == {"segment_id+day_type+hour"}
    assert set(patterns.loc[traffic["segment_id"] == "s:1", "pattern_class"]) == {"urban_flow"}


def test_the_best_gain_wins_unless_the_classes_follow_the_vehicle():
    scores = pd.DataFrame({"target": ["road_condition"] * 3 + ["traffic_flow"] * 3,
                           "model": ["ts2vec", "gru", "rules"] * 2, "kind": ["model", "model", "baseline"] * 2,
                           "consistency_gain": [0.20, 0.30, 0.25, 0.40, 0.10, 0.90],
                           "nmi_vehicle": [0.01, 0.30, 0.00, 0.05, 0.02, 0.00]})
    table, chosen = select_models(scores, BenchmarkConfig(max_nmi_vehicle=0.15))
    assert chosen == {"road_condition": "ts2vec", "traffic_flow": "ts2vec"}   # gru disqualified on road condition
    assert table["winner"].sum() == 2                                         # the rules never win, even with 0.90
    beats = table.set_index(["target", "model"])["beats_rules"]
    assert beats[("road_condition", "gru")] and not beats[("road_condition", "ts2vec")]
    assert beats[("traffic_flow", "rules")] is pd.NA                          # a baseline is not compared to itself
