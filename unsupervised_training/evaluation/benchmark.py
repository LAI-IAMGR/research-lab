"""Benchmark: which model the API uses, per target, measured on held-out roads no model trained on.

The question is the project's goal: does a road get the same class on different days? So the score is the
consistency gain on the held-out segments (classes of single windows, before any road profile, which would make
everything consistent by construction):
- road condition: same segment, different sessions -> same class? Against chance that keeps the speed band, the
  road class and the turn band (what we would get if the class only followed them);
- traffic: same segment AND same time slot (day type + hour), different sessions -> same class? Against chance
  that keeps the hour (what we would get if the class only followed the time of day).
A model whose classes follow the vehicle (NMI above max_nmi_vehicle) is disqualified. The best gain wins.

Each target also gets a `rules` row, scored the same way: classes from fixed thresholds, without any model (the
old rule labels for road condition, the naming thresholds applied to each window for traffic). It never wins;
it is the bar a model has to clear to be worth its encoder (column beats_rules).
"""

import json

import numpy as np
import pandas as pd

from clustering.naming import name_traffic_windows
from config import ROAD_CONDITION, TRAFFIC_FLOW, BenchmarkConfig
from evaluation.metrics import (ROAD_CONDITION_STRATA, ROAD_CONDITION_STRATA_WITHOUT_TURNING, chance_consistency,
                                consistency, gain, nmi, with_road_condition_strata)
from paths import Paths

MODEL_ROW, BASELINE_ROW = "model", "baseline"
RULES = "rules"


def road_condition_consistency(frame: pd.DataFrame, column: str, rng: np.random.Generator,
                               control_turning: bool = True) -> dict:
    """Consistency of `column` across sessions on the same segment, and its gain over chance.

    control_turning=False keeps only speed band and road class in the chance reference (for windows that
    already turn alike, e.g. one turn band)."""
    frame = with_road_condition_strata(frame)
    strata = ROAD_CONDITION_STRATA if control_turning else ROAD_CONDITION_STRATA_WITHOUT_TURNING
    observed = consistency(frame, column)
    reference = chance_consistency(frame, column, rng, by=strata)
    return {"windows": len(frame), "consistency": observed, "chance_reference": reference,
            "consistency_gain": gain(observed, reference)}


def traffic_consistency(frame: pd.DataFrame, column: str, rng: np.random.Generator) -> dict:
    """Consistency of `column` across sessions on the same segment and time slot, and its gain over chance."""
    frame = frame.assign(slot=frame["segment_id"] + "|" + frame["day_type"] + "|" + frame["hour"].astype(str))
    observed = consistency(frame, column, unit="slot")
    reference = chance_consistency(frame, column, rng, by=["hour"], unit="slot")
    return {"windows": len(frame), "consistency": observed, "chance_reference": reference,
            "consistency_gain": gain(observed, reference)}


def target_consistency(target: str, frame: pd.DataFrame, column: str, rng: np.random.Generator) -> dict:
    """The benchmark's score of one target; the K selection and the explain step use the same."""
    if target == ROAD_CONDITION:
        return road_condition_consistency(frame, column, rng)
    return traffic_consistency(frame, column, rng)


def _scored_row(target: str, name: str, kind: str, assignments: pd.DataFrame, column: str,
                rng: np.random.Generator) -> dict:
    held = assignments[assignments["held_out"]].dropna(subset=[column])
    measured = target_consistency(target, held, column, rng)
    covered = assignments[assignments["covered_road"]].dropna(subset=[column])
    return {"target": target, "model": name, "kind": kind, "held_out_windows": measured.pop("windows"), **measured,
            "nmi_vehicle": nmi(covered["vehicle_id"], covered[column])}


def score(target: str, model: str, assignments: pd.DataFrame, rng: np.random.Generator) -> dict:
    """One model's row of the benchmark."""
    return _scored_row(target, model, MODEL_ROW, assignments, "predicted_class", rng)


def rules_score(target: str, assignments: pd.DataFrame, stopped_window_min_fraction: float,
                rng: np.random.Generator) -> dict:
    """The rules baseline of a target, on the same held-out windows as the models (those with a rule label)."""
    if target == ROAD_CONDITION:
        return _scored_row(target, RULES, BASELINE_ROW, assignments, "rule_road_condition", rng)
    with_rules = assignments.assign(rule_class=name_traffic_windows(assignments, stopped_window_min_fraction))
    return _scored_row(target, RULES, BASELINE_ROW, with_rules, "rule_class", rng)


def select_models(scores: pd.DataFrame, cfg: BenchmarkConfig) -> tuple[pd.DataFrame, dict[str, str]]:
    """Mark disqualified models, whether each beats the rules, and the winner of each target.

    Returns (table, target -> model). Baseline rows are never candidates."""
    scores = scores.copy()
    is_model = scores["kind"] == MODEL_ROW
    scores["disqualified"] = is_model & (scores["nmi_vehicle"] > cfg.max_nmi_vehicle)
    scores["winner"] = False
    rules_gain = scores["target"].map(scores[~is_model].set_index("target")["consistency_gain"])
    ## NULLABLE BOOLEAN: EMPTY (NOT False) FOR THE BASELINE ROWS AND FOR TARGETS WITHOUT A RULES ROW
    scores["beats_rules"] = ((scores["consistency_gain"] > rules_gain).astype("boolean")
                             .where(is_model & rules_gain.notna()))
    chosen = {}
    for target, rows in scores[is_model].groupby("target"):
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
        if scores.at[best, "beats_rules"] is not pd.NA and not scores.at[best, "beats_rules"]:
            print(f"WARNING: the {target} winner ({chosen[target]}) is not more consistent than the rules "
                  f"(gain {scores.at[best, 'consistency_gain']:.3f} vs {rules_gain[best]:.3f})")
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
