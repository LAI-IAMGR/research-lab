import numpy as np
import pandas as pd

from config import RoadDataRule
from roads.profile import leave_one_session_out_changes, road_profiles

CLASSES = ["good", "poor"]


def passes(segment, p_poor_per_session, windows_per_session=1):
    rows = []
    for session, p_poor in enumerate(p_poor_per_session):
        rows += [{"segment_id": segment, "session_id": session, "p_good": 1 - p_poor, "p_poor": p_poor}] * windows_per_session
    return rows


def test_one_harsh_session_does_not_make_a_good_road_poor():
    meta = pd.DataFrame(passes("way:1", [0.1, 0.2, 0.15, 0.95]))
    profile = road_profiles(meta, CLASSES, RoadDataRule(min_sessions=3, min_windows=3)).loc["way:1"]
    assert profile["road_class"] == "good"
    assert profile["session_agreement"] == 0.75


def test_a_session_with_many_windows_counts_once():
    meta = pd.DataFrame(passes("way:1", [0.9], windows_per_session=20) + passes("way:1", [0.1, 0.1, 0.2])[1:])
    meta.loc[meta.index[-2:], "session_id"] = [5, 6]
    profile = road_profiles(meta, CLASSES, RoadDataRule(min_sessions=3, min_windows=3)).loc["way:1"]
    assert profile["n_sessions"] == 3 and profile["n_windows"] == 22
    assert profile["road_class"] == "good"


def test_segments_with_too_few_sessions_are_not_covered():
    meta = pd.DataFrame(passes("way:1", [0.1, 0.2]) + passes("way:2", [0.8, 0.9, 0.7]))
    profiles = road_profiles(meta, CLASSES, RoadDataRule(min_sessions=3, min_windows=1))
    assert not profiles.loc["way:1", "covered"]
    assert profiles.loc["way:2", "covered"] and profiles.loc["way:2", "road_class"] == "poor"


def test_profile_probabilities_sum_to_one():
    meta = pd.DataFrame(passes("way:1", [0.3, 0.6, 0.9]))
    profile = road_profiles(meta, CLASSES, RoadDataRule())
    assert np.allclose(profile[["p_good", "p_poor"]].sum(axis=1), 1)


def test_leave_one_session_out_is_stable_for_a_clear_road():
    meta = pd.DataFrame(passes("way:1", [0.1, 0.1, 0.2, 0.9]))
    assert leave_one_session_out_changes(meta, CLASSES, min_sessions=3) == 0.0
