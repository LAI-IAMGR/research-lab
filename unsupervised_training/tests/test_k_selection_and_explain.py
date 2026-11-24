"""The changes after the 5th training: K chosen on training-road folds, the turning control, the rules baseline,
the manoeuvre regression with neighbours, the optional sharp-turn filter and the explain step's building blocks."""

from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from cleaning.accelerometer import AXES, remove_gravity_and_manoeuvres
from cleaning.road_condition import _centre_points
from cleaning.sequence_set import SequenceSet
from clustering.fit import choose_k, select_k
from clustering.naming import name_traffic_windows
from config import CONFIG, TRAFFIC_FLOW, RoadConditionCleaning
from evaluation.benchmark import road_condition_consistency
from evaluation.explain import shuffle_channels, shuffled_accuracy_drop
from evaluation.metrics import gain, turn_band
from roads.coverage import row_roles
from roads.holdout import segment_folds


def test_k_with_the_best_gain_wins_unless_its_classes_follow_the_vehicle():
    selection = pd.DataFrame({"k": [2, 3, 4, 5], "selection_gain": [0.20, 0.50, 0.40, 0.40],
                              "selection_nmi_vehicle": [0.01, 0.30, 0.02, 0.02]})
    assert choose_k(selection, max_nmi_vehicle=0.15) == 4                    # 3 follows the vehicle; 4 = 5, smaller


def test_segment_folds_are_stable_balanced_and_unrelated_to_the_held_out_hash():
    small = pd.Series([f"way:{i}" for i in range(400)])
    grown = pd.concat([small, pd.Series([f"new:{i}" for i in range(400)], dtype=object), pd.Series([None])],
                      ignore_index=True)
    folds = segment_folds(grown, 2, seed=42)
    assert (segment_folds(small, 2, seed=42) == folds[:400]).all()
    assert folds[-1] == -1                                                   # no segment, no fold
    assert 0.4 < (folds[:-1] == 0).mean() < 0.6


def test_traffic_windows_are_named_by_the_cluster_rules():
    meta = pd.DataFrame({"stopped_fraction": [0.9, 0.3, 0.0, 0.0, 0.0, 0.0],
                         "mean_speed_kmh": [1, 12, 20, 45, 70, 110]})
    assert list(name_traffic_windows(meta, 0.15)) == ["stopped", "stop_and_go", "slow", "urban_flow", "road_flow",
                                                      "highway_flow"]


def test_gain_is_undefined_when_chance_is_already_perfect():
    assert np.isnan(gain(1.0, 1.0))
    assert np.isclose(gain(0.9, 0.8), 0.5)


def test_turn_bands_are_quintiles_and_unknown_turning_has_its_own_band():
    bands = turn_band(pd.Series([*range(10), np.nan]))
    assert sorted(set(bands)) == [-1, 0, 1, 2, 3, 4]


def test_turning_control_takes_away_the_gain_of_classes_that_only_follow_curves():
    rng = np.random.default_rng(0)
    poor_probability = [0.05, 0.2, 0.5, 0.8, 0.95]          # one curviness level per turn quintile
    rows = []
    for segment in range(300):
        level = segment % 5
        for session in range(4):
            ## THE CLASS ONLY DEPENDS ON HOW CURVY THE ROAD IS, NOT ON THE ROAD ITSELF
            poor = rng.random() < poor_probability[level]
            rows.append({"segment_id": f"way:{segment}", "session_id": session, "speed_median_kmh": 50,
                         "osm_highway": "residential", "yaw_std_dps": level + segment / 1000,
                         "predicted_class": "poor" if poor else "good"})
    frame = pd.DataFrame(rows)
    without = road_condition_consistency(frame, "predicted_class", rng, control_turning=False)["consistency_gain"]
    controlled = road_condition_consistency(frame, "predicted_class", rng)["consistency_gain"]
    assert without > 0.3
    assert abs(controlled) < 0.1


def _one_session(n=300, seed=0):
    """Points of one session whose Y axis reacts to the NEXT point's lateral acceleration (the GPS lags)."""
    rng = np.random.default_rng(seed)
    lateral = rng.normal(size=n)
    reaction = np.append(lateral[1:], lateral[-1])
    return pd.DataFrame({"session_id": 1, "vehicle_id": "veh01", "parado": False, "speed_kmh": 50.0,
                         "accel_long_ms2": rng.normal(size=n), "acc_lat_ms2": lateral,
                         "acc_x_mg": rng.normal(size=n), "acc_y_mg": 100 * reaction + rng.normal(size=n),
                         "acc_z_mg": 1000 + rng.normal(size=n)})


def test_neighbour_manoeuvres_remove_a_reaction_that_lags_the_gps():
    points = _one_session()
    regular = pd.Series(True, index=points.index)
    own_only, _ = remove_gravity_and_manoeuvres(points, regular, RoadConditionCleaning(manoeuvre_neighbour_points=0))
    with_neighbours, _ = remove_gravity_and_manoeuvres(points, regular, RoadConditionCleaning())
    assert own_only["acc_dy"].std() > 50                                    # the reaction stays as "vibration"
    assert with_neighbours["acc_dy"].std() < 5                              # only the noise is left
    assert with_neighbours[AXES].notna().all().all()


def _window_points(key, yaw):
    return pd.DataFrame({"janela_key": key, "speed_kmh": 50.0, "jerk": 1.0, "yaw_dps": yaw,
                         **{axis: 0.0 for axis in AXES}})


def test_sharp_turn_windows_are_left_out_only_when_asked():
    points = pd.concat([_window_points("a", [1.0, 1.2] * 4), _window_points("b", [-40.0, 40.0] * 4)],
                       ignore_index=True)
    _, kept_all, _, _ = _centre_points(points, RoadConditionCleaning())
    centre, kept, sequence, position = _centre_points(points, RoadConditionCleaning(max_turn_rate_std_dps=10))
    assert list(kept_all.index) == ["a", "b"]
    assert list(kept.index) == ["a"]
    assert set(centre["janela_key"]) == {"a"} and set(sequence) == {0} and sorted(position) == list(range(8))


def test_shuffling_a_feature_the_model_needs_costs_accuracy_and_an_unused_one_does_not():
    rng = np.random.default_rng(0)
    matrix = pd.DataFrame({"needed": rng.normal(size=2000), "unused": rng.normal(size=2000)})
    truth = (matrix["needed"] > 0).astype(int).to_numpy()
    model = LogisticRegression().fit(matrix, truth)
    needed, _ = shuffled_accuracy_drop(model, matrix, truth, ["needed"], rng, repeats=3)
    unused, _ = shuffled_accuracy_drop(model, matrix, truth, ["unused"], rng, repeats=3)
    assert needed > 0.3 and abs(unused) < 0.05


def test_shuffle_channels_moves_only_the_given_channels():
    values = np.arange(3 * 2 * 3, dtype=np.float32).reshape(3, 2, 3)
    shuffled = shuffle_channels(values, [1], np.array([2, 0, 1]))
    assert (shuffled[:, :, [0, 2]] == values[:, :, [0, 2]]).all()
    assert (shuffled[0, :, 1] == values[2, :, 1]).all()


def test_k_selection_runs_on_traffic_and_chooses_one_candidate():
    rng = np.random.default_rng(0)
    speeds = np.array([10, 45, 70, 110])
    rows, vectors = [], []
    for segment in range(80):
        level = segment % 4
        for session in range(4):
            rows.append({"segment_id": f"way:{segment}", "session_id": segment * 10 + session,
                         "vehicle_id": f"veh0{session % 3 + 1}", "split": "validation" if session == 3 else "train",
                         "day_type": "weekday", "hour": 8, "stopped_fraction": 0.0,
                         "mean_speed_kmh": speeds[level] + rng.normal()})
            vectors.append(np.eye(4)[level] + rng.normal(scale=0.05, size=4))
    meta = pd.DataFrame(rows)
    sequences = SequenceSet(np.zeros((len(meta), 2, 1), np.float32), np.ones((len(meta), 2), bool), ["x"], meta)
    config = replace(CONFIG, clustering=replace(CONFIG.clustering, k_candidates={TRAFFIC_FLOW: (2, 4)},
                                                n_init_search=2))
    roles = row_roles(meta, config.road_data[TRAFFIC_FLOW])
    k, table = select_k(TRAFFIC_FLOW, np.asarray(vectors, np.float32), sequences, roles, config)
    assert k in (2, 4) and table["chosen"].sum() == 1
    assert table["selection_gain"].notna().all()
    assert table.loc[table["k"] == 4, "selection_classes"].iat[0] == "slow|urban_flow|road_flow|highway_flow"
