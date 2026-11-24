"""Evaluation step: metrics, cluster profiles, confidence reliability and figures in results/."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
import pandas as pd
import plotly.express as px

from cleaning.sequence_set import SequenceSet
from clustering.fit import channel_mean
from config import MODELS, ROAD_CONDITION, TARGETS, TRAFFIC_FLOW, PipelineConfig
from evaluation.benchmark import rules_score, save_selection, score, select_models
from evaluation.metrics import (ROAD_CONDITION_STRATA, ROAD_CONDITION_STRATA_WITHOUT_TURNING, STOP_CLASSES,
                                chance_consistency, consistency, dissenting_passes, gain, nmi, speed_only_classes,
                                stop_recall, vehicle_deviation, with_road_condition_strata)
from paths import TRAIN_MODE, Paths
from roads.profile import leave_one_session_out_changes, per_session_probabilities, road_profiles

PARTIAL_STOP_AND_GO_MAX_STOPPED = 0.85
DRIVING_SIGNALS = {"mean_jerk": "jerk", "longitudinal_acc_std_ms2": "longitudinal acceleration",
                   "yaw_std_dps": "turn rate"}


def _classes(assignments: pd.DataFrame) -> list[str]:
    return [c[2:] for c in assignments.columns if c.startswith("p_")]


def road_profile_checks(assignments: pd.DataFrame, config: PipelineConfig) -> dict:
    """How much single passes disagree with their road's profile, how robust the profile is, and whether the
    disagreeing passes are driven harder (the reason to classify by road, not by pass)."""
    rule = config.road_data[ROAD_CONDITION]
    classes = _classes(assignments)
    covered = assignments[assignments["covered_road"]]
    profiles = road_profiles(covered, classes, rule)
    passes = per_session_probabilities(covered, classes)
    passes = passes[passes["segment_id"].isin(profiles.index[profiles["covered"]])]
    dissent = dissenting_passes(passes, profiles["road_class"], classes)
    driving = covered.groupby(["segment_id", "session_id"])[list(DRIVING_SIGNALS)].median()
    passes = passes.join(driving, on=["segment_id", "session_id"]).assign(dissent=dissent)
    agreeing = passes[~passes["dissent"]].groupby("segment_id")[list(DRIVING_SIGNALS)].median()
    paired = passes[passes["dissent"]].join(agreeing, on="segment_id", rsuffix="_agreeing").dropna()
    checks = {"covered_segments": int(profiles["covered"].sum()),
              "passes_disagreeing_with_road_profile": float(dissent.mean()),
              "leave_one_session_out_class_change": leave_one_session_out_changes(covered, classes, rule.min_sessions),
              "median_session_agreement": float(profiles.loc[profiles["covered"], "session_agreement"].median())}
    for column, name in DRIVING_SIGNALS.items():
        checks[f"dissenting_pass_higher_{column}"] = float((paired[column] > paired[f"{column}_agreeing"]).mean())
    return checks


def evaluate_road_condition(assignments: pd.DataFrame, sequences: SequenceSet, config: PipelineConfig,
                            rng: np.random.Generator) -> tuple[dict, pd.DataFrame]:
    frame = with_road_condition_strata(assignments)
    with_rules = frame.dropna(subset=["rule_road_condition"])
    reference = chance_consistency(frame, "predicted_class", rng, by=ROAD_CONDITION_STRATA)
    ## THE REFERENCE OF THE 5TH TRAINING (NO TURNING CONTROL), TO COMPARE WITH EARLIER RUNS
    reference_without_turning = chance_consistency(frame, "predicted_class", rng,
                                                   by=ROAD_CONDITION_STRATA_WITHOUT_TURNING)
    rules_reference = chance_consistency(with_rules, "rule_road_condition", rng, by=ROAD_CONDITION_STRATA)
    model, rules = consistency(frame, "predicted_class"), consistency(with_rules, "rule_road_condition")
    row = {"target": ROAD_CONDITION, "windows": len(frame), "covered_share": float(frame["covered_road"].mean()),
           "consistency_across_sessions": model,
           "consistency_chance_same_speed_road_class_and_turning": reference,
           "consistency_gain": gain(model, reference),
           "consistency_chance_same_speed_and_road_class": reference_without_turning,
           "consistency_gain_without_turning_control": gain(model, reference_without_turning),
           "consistency_rules": rules, "consistency_gain_rules": gain(rules, rules_reference),
           "consistency_speed_only": consistency(frame.assign(by_speed=speed_only_classes(frame, "predicted_class")),
                                                 "by_speed"),
           "consistency_chance": chance_consistency(frame, "predicted_class", rng),
           "nmi_vehicle": nmi(frame["vehicle_id"], frame["predicted_class"]),
           "nmi_speed_band": nmi(frame["_band"], frame["predicted_class"]),
           "nmi_road_class": nmi(frame["_road_class"], frame["predicted_class"]),
           "nmi_turning": nmi(frame["_turn_band"], frame["predicted_class"]),
           "vehicle_deviation": vehicle_deviation(frame, "predicted_class"),
           "nmi_rules": nmi(with_rules["rule_road_condition"], with_rules["predicted_class"]),
           **road_profile_checks(assignments, config)}

    surface = assignments["osm_surface"].map(config.rule_labels.surface_classes).fillna("?")
    frame = frame.assign(vibration=channel_mean(sequences, "acc_dyn_mag"), surface=surface,
                         ramp=frame["osm_highway"].fillna("").str.endswith("_link"))
    profile = (frame.groupby("predicted_class")
               .agg(windows=("janela_key", "size"), vibration=("vibration", "mean"), mean_jerk=("mean_jerk", "mean"),
                    median_speed_kmh=("speed_median_kmh", "median"), median_yaw_std_dps=("yaw_std_dps", "median"),
                    ramp_share=("ramp", "mean"))
               .join(pd.crosstab(frame["predicted_class"], frame["surface"], normalize="index").add_prefix("surface_"))
               .join(pd.crosstab(frame["predicted_class"], frame["vehicle_id"], normalize="index")))
    profile.insert(1, "share", profile["windows"] / len(frame))
    return row, profile.round(3)


def evaluate_traffic(assignments: pd.DataFrame, config: PipelineConfig) -> tuple[dict, pd.DataFrame]:
    frame = assignments.copy()
    min_stopped = config.clustering.stopped_window_min_fraction
    frame["has_obd"] = frame["mean_rpm"].notna()
    frame["with_stops"] = frame["stopped_fraction"] >= min_stopped
    frame["partial_stop_and_go"] = (frame["stopped_fraction"].between(min_stopped, PARTIAL_STOP_AND_GO_MAX_STOPPED)
                                    & (frame["n_stops"] >= 1))
    stop_classes = frame["predicted_class"].isin(STOP_CLASSES)
    row = {"target": TRAFFIC_FLOW, "windows": len(frame), "covered_share": float(frame["covered_road"].mean()),
           "nmi_vehicle": nmi(frame["vehicle_id"], frame["cluster"]), "nmi_obd": nmi(frame["has_obd"], frame["cluster"]),
           "vehicle_deviation": vehicle_deviation(frame, "predicted_class"),
           "stops_precision": float(frame.loc[stop_classes, "with_stops"].mean()) if stop_classes.any() else np.nan,
           "stops_recall": stop_recall(frame, "predicted_class", min_stopped),
           "partial_stop_and_go_recall": float((frame.loc[frame["partial_stop_and_go"], "predicted_class"]
                                                == "stop_and_go").mean())}
    summary = ["mean_speed_kmh", "speed_std_kmh", "stopped_fraction", "n_stops", "n_starts", "n_brakes",
               "mean_limit_ratio", "mean_rpm", "idle_fraction", "mean_engine_load"]
    profile = (frame.groupby("cluster")
               .agg(predicted_class=("predicted_class", "first"), windows=("window_key", "size"),
                    median_speed_kmh=("mean_speed_kmh", "median"), median_stopped_fraction=("stopped_fraction", "median"),
                    share_with_stops=("with_stops", "mean"), share_with_obd=("has_obd", "mean"))
               .join(frame.groupby("cluster")[summary].mean().add_prefix("mean_of_"))
               .join(pd.crosstab(frame["cluster"], frame["vehicle_id"], normalize="index"))
               .sort_values("median_speed_kmh"))
    profile.insert(2, "share", profile["windows"] / len(frame))
    return row, profile.round(3)


def reliability_table(paths: Paths) -> pd.DataFrame:
    """Per confidence band on validation windows: mean confidence vs measured agreement (should match)."""
    frame = pd.concat([pd.read_parquet(paths.reliability_file(t, m)) for t in TARGETS for m in MODELS])
    frame["band"] = pd.cut(frame["confidence"], np.linspace(0, 1, 11))
    return (frame.groupby(["target", "model", "band"], observed=True)
            .agg(windows=("confidence", "size"), confidence=("confidence", "mean"), agreement=("agreement", "mean"))
            .round(3).reset_index())


def plot_k_selection(k_table: pd.DataFrame, path) -> None:
    """Inertia, silhouette and the selection gain per K; a dashed line at the K each model chose."""
    targets = list(k_table["target"].unique())
    figure, axes = plt.subplots(3, len(targets), figsize=(6 * len(targets), 9), squeeze=False)
    for j, target in enumerate(targets):
        for model, rows in k_table[k_table["target"] == target].sort_values("k").groupby("model"):
            line = axes[0, j].plot(rows["k"], rows["inertia"], "o-", label=model)[0]
            axes[1, j].plot(rows["k"], rows["silhouette"], "o-", label=model, color=line.get_color())
            scored = rows.dropna(subset=["selection_gain"])
            axes[2, j].plot(scored["k"], scored["selection_gain"], "o-", label=model, color=line.get_color())
            for axis in axes[:, j]:
                axis.axvline(rows.loc[rows["chosen"].astype(bool), "k"].iat[0], color=line.get_color(), ls="--")
        axes[0, j].set(title=f"{target} | inertia (elbow)", xlabel="K")
        axes[1, j].set(title=f"{target} | silhouette (higher = better)", xlabel="K")
        axes[2, j].set(title=f"{target} | consistency gain on training-road folds (chooses K)", xlabel="K")
        for axis in axes[:, j]:
            axis.legend()
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))      # K is a count: no 2.5 ticks
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_traffic_by_hour(traffic: pd.DataFrame, path) -> None:
    shares = pd.crosstab(traffic["hour"], traffic["predicted_class"], normalize="index")
    axis = shares.plot.area(figsize=(10, 3), title="traffic | class by hour of day (share of windows)")
    axis.figure.tight_layout()
    axis.figure.savefig(path, dpi=120)
    plt.close(axis.figure)


def save_traffic_map(traffic: pd.DataFrame, path, seed: int) -> None:
    """Interactive map of the traffic classes (window centres), opened in a browser."""
    sample = traffic.sample(min(8000, len(traffic)), random_state=seed)
    figure = px.scatter_map(sample, lat="lat_mean", lon="lon_mean", color="predicted_class", zoom=7, height=650,
                            hover_data=["vehicle_id", "mean_speed_kmh", "stopped_fraction", "start"],
                            title="Traffic | class of each window")
    figure.write_html(path, include_plotlyjs="cdn")


def evaluate(paths: Paths, config: PipelineConfig) -> None:
    """Metrics and profiles of every (target, model), then the benchmark that picks the model of each target."""
    rng = np.random.default_rng(config.clustering.seed)
    results, figures = paths.results_dir, paths.figures_dir
    figures.mkdir(parents=True, exist_ok=True)
    road_sequences = SequenceSet.load(paths.sequences_dir(TRAIN_MODE), ROAD_CONDITION)
    rows = {ROAD_CONDITION: [], TRAFFIC_FLOW: []}
    scores, assignments = [], {}
    for model in MODELS:
        road = pd.read_parquet(paths.assignments_file(ROAD_CONDITION, model))
        traffic = pd.read_parquet(paths.assignments_file(TRAFFIC_FLOW, model))
        assignments[(ROAD_CONDITION, model)], assignments[(TRAFFIC_FLOW, model)] = road, traffic
        road_row, road_profile = evaluate_road_condition(road, road_sequences, config, rng)
        traffic_row, traffic_profile = evaluate_traffic(traffic, config)
        rows[ROAD_CONDITION].append({"model": model, **road_row})
        rows[TRAFFIC_FLOW].append({"model": model, **traffic_row})
        road_profile.to_csv(results / f"profile_road_condition_{model}.csv")
        traffic_profile.to_csv(results / f"profile_traffic_flow_{model}.csv")
        scores += [score(ROAD_CONDITION, model, road, rng), score(TRAFFIC_FLOW, model, traffic, rng)]
    for target, target_rows in rows.items():
        pd.DataFrame(target_rows).set_index("model").T.round(4).to_csv(results / f"evaluation_{target}.csv")
    ## THE RULE LABELS ARE THE SAME IN EVERY MODEL'S ASSIGNMENTS: ONE BASELINE ROW PER TARGET
    stopped_min = config.clustering.stopped_window_min_fraction
    scores += [rules_score(target, assignments[(target, MODELS[0])], stopped_min, rng) for target in TARGETS]

    benchmark, chosen = select_models(pd.DataFrame(scores), config.benchmark)
    benchmark.round(4).to_csv(results / "benchmark.csv", index=False)
    save_selection(paths, chosen)
    reliability_table(paths).to_csv(results / "confidence_reliability.csv", index=False)
    plot_k_selection(pd.read_csv(results / "k_selection.csv"), figures / "k_selection.png")
    winner_traffic = assignments[(TRAFFIC_FLOW, chosen[TRAFFIC_FLOW])]
    plot_traffic_by_hour(winner_traffic, figures / "traffic_by_hour.png")
    save_traffic_map(winner_traffic, figures / "traffic_map.html", config.clustering.seed)

    shown = ["target", "model", "consistency_gain", "nmi_vehicle", "disqualified", "beats_rules", "winner"]
    print(benchmark[shown].round(3).to_string(index=False))
    print(f"selected: {chosen} | evaluation step done -> {results}")
