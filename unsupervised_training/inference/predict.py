"""Inference step: road condition and traffic flow for every window -> the file the API loads.

Nothing is trained here. The sequences are rebuilt from all the data with the trained cleaning statistics
(artifacts/models/normalization.json), encoded with the model that won the benchmark for each target
(artifacts/models/selected_models.json) and assigned to that model's K-means. Both targets are then decided per
ROAD, from all the sessions that drove it, not per trip:

- road_condition: the road profile of the window's 200 m segment (median over its sessions, roads/profile.py), on
  segments driven in enough sessions; "unknown" (conf 0) elsewhere. A window without a sequence of its own (e.g.
  veh02, which logs every 2-8 s) still gets its segment's profile.
- traffic_flow: the road's usual traffic at that time (roads/traffic_pattern.py): segment + day type + hour when that
  slot has enough sessions, else segment + hour, else the segment all day. Each API window takes the pattern of the
  60 s traffic window of the same trip that overlaps it most; "unknown" (conf 0) when none is on a covered road.

Output columns are the ones api/app/models/janela.py expects; the extra columns are ignored by its loader.
"""

from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd

from cleaning.build import build_sequences
from cleaning.sequence_set import SequenceSet
from clustering.confidence import predict_classes
from clustering.fit import file_sha256, unit_rows
from config import ROAD_CONDITION, TRAFFIC_FLOW, UNKNOWN_CLASS, PipelineConfig
from evaluation.benchmark import load_selection
from paths import INFERENCE_MODE, Paths
from roads.coverage import on_covered_road
from roads.profile import road_profiles
from roads.traffic_pattern import pattern_tables, profile_table, window_patterns
from sessions.build import read_windows
from sessions.export import write_csv_atomically
from training.models import MODEL_LABELS, load_encoder

RULE_LABEL_TARGETS = ["road_condition", "traffic_flow", "anomaly"]     # kept as <target>_label, to compare


def classify(target: str, model: str, paths: Paths, config: PipelineConfig) -> tuple[pd.DataFrame, dict]:
    """Inference sequences of one target with cluster, class, confidence, class probabilities and coverage."""
    clusters_path, encoder_path = paths.clusters_file(target, model), paths.encoder_file(target, model)
    if not clusters_path.exists():
        raise FileNotFoundError(f"{clusters_path} does not exist: run the cluster step (python pipeline.py cluster)")
    fitted = joblib.load(clusters_path)
    if fitted["encoder_sha256"] != file_sha256(encoder_path):
        raise ValueError(f"{clusters_path.name} was not fitted on the current {encoder_path.name}: "
                         "python pipeline.py cluster")
    encoder, saved = load_encoder(encoder_path)
    sequences = SequenceSet.load(paths.sequences_dir(INFERENCE_MODE), target)
    if sequences.channels != list(saved["channels"]):
        raise ValueError(f"{target}: the inference channels are not the encoder's; python pipeline.py run")

    squared = fitted["kmeans"].transform(unit_rows(encoder.encode(sequences.values, sequences.mask))) ** 2
    predicted, confidence, probabilities = predict_classes(squared, fitted["temperature"], fitted["cluster_classes"],
                                                           fitted["classes"])
    assigned = sequences.meta.assign(
        cluster=squared.argmin(axis=1), predicted_class=predicted, confidence=confidence.round(4),
        covered_road=on_covered_road(sequences.meta, config.road_data[target]),
        **{f"p_{c}": probabilities[:, j] for j, c in enumerate(fitted["classes"])})
    return assigned, {**fitted, "model": model}


def main_segment_of_windows(paths: Paths) -> pd.Series:
    """janela_key -> the road segment most of the window's points are on."""
    points = pd.read_parquet(paths.points_parquet, columns=["janela_key", "segment_id"]).dropna()
    counts = points.groupby(["janela_key", "segment_id"]).size().rename("n").reset_index()
    return (counts.sort_values(["n", "segment_id"], ascending=[False, True])
            .drop_duplicates("janela_key").set_index("janela_key")["segment_id"])


def _epoch_seconds(times: pd.Series) -> pd.Series:
    return (times - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()


def overlapping_traffic_window(windows: pd.DataFrame, traffic: pd.DataFrame, window_s: int) -> pd.DataFrame:
    """For each API window, the traffic window of the same trip that overlaps it the longest."""
    api = pd.DataFrame({"janela_key": windows["janela_key"],
                        "session_id": pd.to_numeric(windows["session_id"]).astype("int64"),
                        ## SOME TIMESTAMPS HAVE MILLISECONDS AND OTHERS DO NOT
                        "start": _epoch_seconds(pd.to_datetime(windows["inicio"], utc=True, format="ISO8601")),
                        "end": _epoch_seconds(pd.to_datetime(windows["fim"], utc=True, format="ISO8601"))})
    carried = ["cluster", "predicted_class", "pattern_class", "pattern_confidence", "pattern_level", "pattern_sessions"]
    candidates = traffic[carried].assign(session_id=traffic["session_id"].astype("int64"),
                                         traffic_start=_epoch_seconds(traffic["start"]))
    candidates["traffic_end"] = candidates["traffic_start"] + window_s
    pairs = api.merge(candidates, on="session_id")
    pairs["overlap_s"] = (np.minimum(pairs["end"], pairs["traffic_end"])
                          - np.maximum(pairs["start"], pairs["traffic_start"]))
    ## >= 0: A ONE-POINT WINDOW (DURATION 0) COUNTS WHEN IT IS INSIDE THE TRAFFIC WINDOW
    pairs = pairs[pairs["overlap_s"] >= 0].sort_values(["janela_key", "overlap_s"], ascending=[True, False])
    return pairs.drop_duplicates("janela_key").set_index("janela_key")


def add_road_condition(out: pd.DataFrame, road: pd.DataFrame, fitted: dict, segments: pd.Series,
                       config: PipelineConfig) -> pd.DataFrame:
    rule = config.road_data[ROAD_CONDITION]
    profiles = road_profiles(road, fitted["classes"], rule)
    covered = profiles[profiles["covered"]]
    key = out["janela_key"]
    segment = key.map(segments)
    own = road.set_index("janela_key")
    out["road_condition_pred"] = segment.map(covered["road_class"]).fillna(UNKNOWN_CLASS)
    out["road_condition_conf"] = segment.map(covered["road_confidence"]).fillna(0.0).round(4)
    out["road_condition_modelo"] = (f"{MODEL_LABELS[fitted['model']]} + K-means (K = {len(fitted['cluster_classes'])})"
                                    f" + road profile (median of >= {rule.min_sessions} sessions)")
    out["road_condition_cluster"] = key.map(own["cluster"]).astype("Int64")
    ## NOT IN THE API (YET): THE SEGMENT, HOW MANY SESSIONS ITS PROFILE USES, AND THIS PASS'S OWN CLASS
    out["road_segment_id"] = segment
    out["road_condition_sessions"] = segment.map(profiles["n_sessions"]).fillna(0).astype(int)
    out["road_condition_window_pred"] = key.map(own["predicted_class"]).fillna(UNKNOWN_CLASS)
    return out


def add_traffic_flow(out: pd.DataFrame, windows: pd.DataFrame, traffic: pd.DataFrame, fitted: dict,
                     config: PipelineConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Road traffic pattern of every API window; returns (out, the pattern table of every covered slot)."""
    covered = traffic[traffic["covered_road"]]
    tables = pattern_tables(covered, fitted["classes"], config.traffic_pattern, config.road_data[TRAFFIC_FLOW])
    covered = covered.join(window_patterns(covered, tables))
    overlap = overlapping_traffic_window(windows, covered.dropna(subset=["pattern_class"]), config.traffic.window_s)
    key = out["janela_key"]
    out["traffic_flow_pred"] = key.map(overlap["pattern_class"]).fillna(UNKNOWN_CLASS)
    out["traffic_flow_conf"] = key.map(overlap["pattern_confidence"]).fillna(0.0).round(4)
    out["traffic_flow_modelo"] = (f"{MODEL_LABELS[fitted['model']]} + K-means (K = {len(fitted['cluster_classes'])})"
                                  f" + road traffic pattern (>= {config.traffic_pattern.min_sessions} sessions)")
    out["traffic_flow_cluster"] = key.map(overlap["cluster"]).astype("Int64")
    ## NOT IN THE API (YET): WHICH TIME DETAIL THE PATTERN USED, ITS SESSIONS, AND THIS TRIP'S OWN CLASS
    out["traffic_flow_pattern_level"] = key.map(overlap["pattern_level"])
    out["traffic_flow_sessions"] = key.map(overlap["pattern_sessions"]).fillna(0).astype(int)
    out["traffic_flow_window_pred"] = key.map(overlap["predicted_class"]).fillna(UNKNOWN_CLASS)
    return out, profile_table(tables, fitted["classes"], covered)


def model_version(paths: Paths) -> str:
    """ns-<time of the newest model file>: changes whenever a model is retrained."""
    newest = max(f.stat().st_mtime for f in paths.models_dir.glob("*") if f.is_file())
    return "ns-" + datetime.fromtimestamp(newest, UTC).strftime("%Y%m%d-%H%M")


def print_summary(out: pd.DataFrame, confidence_min: float) -> None:
    for target in ("road_condition", "traffic_flow"):
        known = out[f"{target}_pred"] != UNKNOWN_CLASS
        both = known & (out[f"{target}_window_pred"] != UNKNOWN_CLASS)
        changed = (out.loc[both, f"{target}_pred"] != out.loc[both, f"{target}_window_pred"]).mean()
        print(f"{target}: {known.mean():.1%} of {len(out):,} windows classified | conf >= {confidence_min}: "
              f"{(out.loc[known, f'{target}_conf'] >= confidence_min).mean():.1%} | the road's pattern differs from "
              f"this trip's own class in {changed:.1%} | {out[f'{target}_pred'].value_counts().to_dict()}")
    print(f"traffic pattern level used: {out['traffic_flow_pattern_level'].value_counts().to_dict()}")


def predict(paths: Paths, config: PipelineConfig) -> None:
    selected = load_selection(paths)
    print(f"models (benchmark winners): {selected}")
    build_sequences(paths, config, INFERENCE_MODE)
    windows = read_windows(paths)
    road, road_fitted = classify(ROAD_CONDITION, selected[ROAD_CONDITION], paths, config)
    traffic, traffic_fitted = classify(TRAFFIC_FLOW, selected[TRAFFIC_FLOW], paths, config)
    if not set(road["janela_key"]) <= set(windows["janela_key"]):
        raise ValueError("the road condition sequences are not from the current windows: python pipeline.py run")

    out = (windows.drop(columns=["janela_id", "imei"])
           .rename(columns={t: f"{t}_label" for t in RULE_LABEL_TARGETS}))
    vehicles = pd.read_csv(paths.vehicles_csv, dtype=str).set_index("imei")["vehicle_id"]
    out.insert(out.columns.get_loc("session_id") + 1, "vehicle_id", windows["imei"].map(vehicles))
    out = add_road_condition(out, road, road_fitted, main_segment_of_windows(paths), config)
    out, traffic_profile = add_traffic_flow(out, windows, traffic, traffic_fitted, config)
    out["model_version"] = model_version(paths)
    out["processed_utc"] = datetime.now(UTC).isoformat(timespec="seconds")

    ## THE TRAJECTORY (LARGE) GOES LAST; IT COMES FROM THE SAME SESSIONS RUN, SO EVERY WINDOW MUST HAVE ONE
    out["trajeto"] = out["janela_key"].map(pd.read_csv(paths.trajectories_csv, index_col="janela_key")["trajeto"])
    if out["trajeto"].isna().any():
        raise ValueError(f"{out['trajeto'].isna().sum()} windows without a trajectory: run python pipeline.py sessions")

    print_summary(out, config.clustering.confidence_min)
    write_csv_atomically(out, paths.predictions_csv, index=False)
    write_csv_atomically(traffic_profile, paths.traffic_profile_csv, index=False)
    print(f"{len(out):,} windows -> {paths.predictions_csv} (model_version {out['model_version'].iat[0]})")
    print(f"{len(traffic_profile):,} road traffic slots -> {paths.traffic_profile_csv}")
