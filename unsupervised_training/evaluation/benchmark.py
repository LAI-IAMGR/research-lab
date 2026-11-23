"""Benchmark: which model the API uses, per target, measured on held-out roads no model trained on.

The question is the project's goal: does a road get the same class on different days? So the score is the
consistency gain on the held-out segments (classes of single windows, before any road profile, which would make
everything consistent by construction):
- road condition: same segment, different sessions -> same class? Against chance that keeps the speed band and
  the road class (what we would get if the class only followed them);
- traffic: same segment AND same time slot (day type + hour), different sessions -> same class? Against chance
  that keeps the hour (what we would get if the class only followed the time of day).
A model whose classes follow the vehicle (NMI above max_nmi_vehicle) is disqualified. The best gain wins.
"""

import json

import numpy as np
import pandas as pd

from config import ROAD_CONDITION, TRAFFIC_FLOW, BenchmarkConfig
from evaluation.metrics import chance_consistency, consistency, gain, nmi, speed_band
from paths import Paths


def road_condition_score(assignments: pd.DataFrame, rng: np.random.Generator) -> dict:
    held = assignments[assignments["held_out"]].assign(
        _band=lambda f: speed_band(f["speed_median_kmh"]), _road_class=lambda f: f["osm_highway"].fillna("?"))
    observed = consistency(held, "predicted_class")
    reference = chance_consistency(held, "predicted_class", rng, by=["_band", "_road_class"])
    return {"held_out_windows": len(held), "consistency": observed, "chance_reference": reference,
            "consistency_gain": gain(observed, reference)}


def traffic_score(assignments: pd.DataFrame, rng: np.random.Generator) -> dict:
    held = assignments[assignments["held_out"]].assign(
        slot=lambda f: f["segment_id"] + "|" + f["day_type"] + "|" + f["hour"].astype(str))
    observed = consistency(held, "predicted_class", unit="slot")
    reference = chance_consistency(held, "predicted_class", rng, by=["hour"], unit="slot")
    return {"held_out_windows": len(held), "consistency": observed, "chance_reference": reference,
            "consistency_gain": gain(observed, reference)}


def score(target: str, model: str, assignments: pd.DataFrame, rng: np.random.Generator) -> dict:
    measured = road_condition_score(assignments, rng) if target == ROAD_CONDITION else traffic_score(assignments, rng)
    covered = assignments[assignments["covered_road"]]
    return {"target": target, "model": model, **measured,
            "nmi_vehicle": nmi(covered["vehicle_id"], covered["predicted_class"])}


def select_models(scores: pd.DataFrame, cfg: BenchmarkConfig) -> tuple[pd.DataFrame, dict[str, str]]:
    """Mark disqualified models and the winner of each target; returns (table, target -> model)."""
    scores = scores.copy()
    scores["disqualified"] = scores["nmi_vehicle"] > cfg.max_nmi_vehicle
    scores["winner"] = False
    chosen = {}
    for target, rows in scores.groupby("target"):
        candidates = rows[~rows["disqualified"]]
        if candidates.empty:
            print(f"WARNING: every {target} model follows the vehicle (NMI > {cfg.max_nmi_vehicle}); "
                  "choosing by gain anyway")
            candidates = rows
        ranked = candidates.assign(_gain=candidates["consistency_gain"].fillna(-np.inf),
                                   _preferred=candidates["model"] == cfg.preferred_on_tie)
        best = ranked.sort_values(["_gain", "_preferred"], ascending=False).index[0]
        scores.loc[best, "winner"] = True
        chosen[target] = scores.at[best, "model"]
    return scores, chosen


def save_selection(paths: Paths, chosen: dict[str, str]) -> None:
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    paths.selected_models_json.write_text(json.dumps(chosen, indent=2), encoding="utf-8")


def load_selection(paths: Paths) -> dict[str, str]:
    if not paths.selected_models_json.exists():
        raise FileNotFoundError(f"{paths.selected_models_json} does not exist: run the benchmark "
                                "(python pipeline.py evaluate)")
    selection = json.loads(paths.selected_models_json.read_text(encoding="utf-8"))
    missing = {ROAD_CONDITION, TRAFFIC_FLOW} - set(selection)
    if missing:
        raise ValueError(f"{paths.selected_models_json.name} has no model for {missing}: python pipeline.py evaluate")
    return selection
