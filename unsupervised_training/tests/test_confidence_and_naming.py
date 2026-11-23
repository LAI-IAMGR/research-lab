import numpy as np
import pandas as pd
import pytest

from clustering.confidence import calibrate_temperature, class_probabilities, predict_classes
from clustering.naming import name_road_condition_clusters, name_traffic_clusters

CLUSTER_CLASSES = ["urban_flow", "urban_flow", "stopped"]
CLASSES = ["stopped", "urban_flow"]


def test_probabilities_of_clusters_with_the_same_class_are_summed():
    squared = np.array([[0.0, 0.0, 10.0]])                     # equally close to both urban_flow clusters
    probabilities = class_probabilities(squared, 1.0, CLUSTER_CLASSES, CLASSES)
    assert np.isclose(probabilities.sum(), 1)
    assert probabilities[0, 1] > 0.99


def test_prediction_is_the_nearest_cluster_and_confidence_its_class_probability():
    squared = np.array([[0.5, 0.6, 0.4]])
    predicted, confidence, probabilities = predict_classes(squared, 0.1, CLUSTER_CLASSES, CLASSES)
    assert predicted[0] == "stopped"
    assert np.isclose(confidence[0], probabilities[0, 0])


def test_calibration_picks_a_sharper_temperature_when_windows_never_change_class():
    rng = np.random.default_rng(0)
    squared = rng.uniform(0, 1, size=(200, 3))
    temperature, _ = calibrate_temperature(squared, CLUSTER_CLASSES, CLASSES, agreement=np.ones(200))
    loose, _ = calibrate_temperature(squared, CLUSTER_CLASSES, CLASSES, agreement=np.full(200, 0.6))
    assert temperature < loose


def test_road_condition_clusters_are_named_by_vibration():
    assert name_road_condition_clusters(pd.Series({0: 0.8, 1: -0.4})) == {1: "good", 0: "poor"}
    assert name_road_condition_clusters(pd.Series({0: 0.8, 1: -0.4, 2: 0.1}))[2] == "fair"
    with pytest.raises(ValueError):
        name_road_condition_clusters(pd.Series({0: 0.0, 1: 0.1, 2: 0.2, 3: 0.3}))


def test_traffic_rules_are_tested_in_order():
    stats = pd.DataFrame({"median_speed_kmh": [2, 20, 25, 45, 70, 110],
                          "share_with_stops": [1.0, 0.6, 0.1, 0.0, 0.0, 0.0],
                          "median_stopped_fraction": [0.8, 0.2, 0.0, 0.0, 0.0, 0.0]})
    assert list(name_traffic_clusters(stats).values()) == ["stopped", "stop_and_go", "slow", "urban_flow",
                                                            "road_flow", "highway_flow"]
