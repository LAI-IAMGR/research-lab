"""Explain step: what the clusters follow, in three checks (results/explain_*.csv).

1. Channel ablation (explain_channel_ablation.csv): which inputs the encoder uses. One channel (or group) at a
   time is shuffled across windows, the windows are encoded again, and we count how many change cluster. A
   channel the encoder ignores changes none; one it relies on changes many.
2. Surrogate model (explain_surrogate.csv, explain_importance.csv, explain_tree_<target>_<model>.txt): which
   readable window features explain the clusters. A gradient boosting model learns each window's cluster from
   features such as speed, turn rate and jerk on the training roads. Its balanced accuracy on the held-out roads
   says how much those features explain; how much it drops when a feature (or every feature of a role) is
   shuffled says how much the model needs it. A depth-3 decision tree says the same as rules a person can read.
3. Turning bands (explain_turning_bands.csv, road condition only): among windows that turn alike, does "poor"
   still vibrate more, and is it still consistent across sessions? If not, the class follows curves, not roads.

Every feature has a role (FEATURE_ROLES): signal (what the class is meant to describe), confound (must not drive
it) or context (may go along with it for good reasons: residential streets are rougher than motorways). A
confound with a large importance is a problem to fix; a signal with a large one is the model doing its job.

Jerk is computed from the same accelerometer axes the road condition encoder sees (cleaning/accelerometer.py),
so it is a summary of the input, a signal, not an independent cause. The OBD readings are confounds for traffic:
they only exist for some cars and depend on the engine, and the GRU's traffic clusters split by them (5th run).
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.tree import DecisionTreeClassifier, export_text

from cleaning.accelerometer import AXES
from cleaning.sequence_set import SequenceSet
from clustering.fit import channel_mean, file_sha256, unit_rows
from config import MODELS, ROAD_CONDITION, ROAD_CONDITION_CLASSES, TARGETS, TRAFFIC_FLOW, PipelineConfig
from evaluation.benchmark import road_condition_consistency
from evaluation.metrics import UNKNOWN_TURN_BAND, turn_band
from paths import TRAIN_MODE, Paths
from training.models import load_encoder
from training.train import pick_device

SIGNAL, CONFOUND, CONTEXT = "signal", "confound", "context"
ROLES = (SIGNAL, CONFOUND, CONTEXT)
FEATURE_ROLES = {
    ROAD_CONDITION: {
        "vibration": SIGNAL, "mean_jerk": SIGNAL,
        "vehicle_id": CONFOUND, "speed_median_kmh": CONFOUND, "yaw_std_dps": CONFOUND,
        "lateral_acc_std_ms2": CONFOUND, "longitudinal_acc_std_ms2": CONFOUND,
        "osm_highway": CONTEXT, "surface": CONTEXT},
    TRAFFIC_FLOW: {
        "mean_speed_kmh": SIGNAL, "speed_std_kmh": SIGNAL, "stopped_fraction": SIGNAL, "n_stops": SIGNAL,
        "n_starts": SIGNAL, "n_brakes": SIGNAL, "mean_limit_ratio": SIGNAL,
        "vehicle_id": CONFOUND, "has_obd": CONFOUND, "mean_rpm": CONFOUND, "mean_engine_load": CONFOUND,
        "idle_fraction": CONFOUND,
        "hour": CONTEXT, "day_type": CONTEXT, "osm_highway": CONTEXT}}
CATEGORICAL_FEATURES = {"vehicle_id", "osm_highway", "surface", "day_type"}
MISSING_IN_TREE = -1.0          # the readable tree has no missing values: a missing number reads as -1


# ---- 1. channel ablation ----
def channel_groups(channels: list[str], target: str, config: PipelineConfig) -> dict[str, list[str]]:
    """Each channel alone, plus the channels that only make sense together (accelerometer axes, OBD)."""
    groups = {channel: [channel] for channel in channels}
    together = list(AXES) if target == ROAD_CONDITION else list(config.training.traffic_dropout_channels)
    groups["+".join(together)] = together
    return groups


def shuffle_channels(values: np.ndarray, channel_indices: list[int], order: np.ndarray) -> np.ndarray:
    """A copy of values in which the given channels of window i come from window order[i]; the rest stays."""
    shuffled = values.copy()
    shuffled[:, :, channel_indices] = values[order][:, :, channel_indices]
    return shuffled


def load_fitted(paths: Paths, target: str, model: str, device: str):
    """(encoder, fitted K-means dict), refusing a K-means that was fitted on another encoder."""
    fitted = joblib.load(paths.clusters_file(target, model))
    encoder_path = paths.encoder_file(target, model)
    if fitted["encoder_sha256"] != file_sha256(encoder_path):
        raise ValueError(f"{paths.clusters_file(target, model).name} was not fitted on the current "
                         f"{encoder_path.name}: python pipeline.py cluster")
    encoder, _ = load_encoder(encoder_path, device=device)
    return encoder, fitted


def nearest_clusters(encoder, kmeans, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return kmeans.predict(unit_rows(encoder.encode(values, mask)))


def channel_ablation(target: str, model: str, sequences: SequenceSet, assignments: pd.DataFrame, paths: Paths,
                     config: PipelineConfig, device: str) -> list[dict]:
    """Share of a sample of covered windows that change cluster (and class) when each channel is shuffled."""
    cfg = config.explain
    rng = np.random.default_rng(cfg.seed)
    covered = np.flatnonzero(assignments["covered_road"].to_numpy())
    rows = np.sort(rng.choice(covered, min(cfg.ablation_windows, len(covered)), replace=False))
    values, mask = sequences.values[rows], sequences.mask[rows]
    encoder, fitted = load_fitted(paths, target, model, device)
    cluster_classes = np.asarray(fitted["cluster_classes"])
    base = nearest_clusters(encoder, fitted["kmeans"], values, mask)
    results = []
    for name, channels in channel_groups(sequences.channels, target, config).items():
        indices = [sequences.channels.index(c) for c in channels]
        shuffled = shuffle_channels(values, indices, rng.permutation(len(values)))
        clusters = nearest_clusters(encoder, fitted["kmeans"], shuffled, mask)
        results.append({"target": target, "model": model, "channels": name, "windows": len(values),
                        "cluster_changed": float((clusters != base).mean()),
                        "class_changed": float((cluster_classes[clusters] != cluster_classes[base]).mean())})
    return results


# ---- 2. surrogate model ----
def window_features(target: str, assignments: pd.DataFrame, sequences: SequenceSet,
                    config: PipelineConfig) -> pd.DataFrame:
    """The readable features of every window: one column per FEATURE_ROLES entry, in its order."""
    if target == ROAD_CONDITION:
        surface = assignments["osm_surface"].map(config.rule_labels.surface_classes).fillna("?")
        frame = assignments.assign(vibration=channel_mean(sequences, "acc_dyn_mag"), surface=surface)
    else:
        frame = assignments.assign(has_obd=assignments["mean_rpm"].notna().astype(float))
    return frame[list(FEATURE_ROLES[target])]


def as_numbers(features: pd.DataFrame) -> pd.DataFrame:
    """What the gradient boosting reads: categories as integer codes (missing = NaN), the rest as floats."""
    matrix = pd.DataFrame(index=features.index)
    for column in features.columns:
        if column in CATEGORICAL_FEATURES:
            codes = features[column].astype("category").cat.codes
            matrix[column] = codes.where(codes >= 0).astype(float)
        else:
            matrix[column] = pd.to_numeric(features[column], errors="coerce").astype(float)
    return matrix


def shuffled_accuracy_drop(model, matrix: pd.DataFrame, truth: np.ndarray, columns: list[str],
                           rng: np.random.Generator, repeats: int) -> tuple[float, float]:
    """(mean, std) fall of the balanced accuracy when `columns` are shuffled together across windows.

    Shuffling a group with one permutation keeps its columns consistent with each other, so correlated features
    (vibration and jerk) are measured together: shuffled one by one, each would look unimportant."""
    baseline = balanced_accuracy_score(truth, model.predict(matrix))
    drops = []
    for _ in range(repeats):
        shuffled = matrix.copy()
        shuffled[columns] = matrix[columns].to_numpy()[rng.permutation(len(matrix))]
        drops.append(baseline - balanced_accuracy_score(truth, model.predict(shuffled)))
    return float(np.mean(drops)), float(np.std(drops))


def surrogate_rows(assignments: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(training rows, test rows): covered training roads to learn, held-out roads to measure."""
    held_out = assignments["held_out"].to_numpy()
    return assignments["covered_road"].to_numpy() & ~held_out, held_out


def surrogate(target: str, model: str, features: pd.DataFrame, assignments: pd.DataFrame,
              config: PipelineConfig) -> tuple[dict, list[dict]]:
    """Gradient boosting from the readable features to the cluster: (fidelity summary, importance rows)."""
    cfg = config.explain
    rng = np.random.default_rng(cfg.seed)
    matrix = as_numbers(features)
    clusters = assignments["cluster"].to_numpy()
    train, test = surrogate_rows(assignments)
    booster = HistGradientBoostingClassifier(categorical_features=[c in CATEGORICAL_FEATURES for c in matrix.columns],
                                             class_weight="balanced", random_state=cfg.seed)
    booster.fit(matrix[train], clusters[train])
    held_matrix, held_clusters = matrix[test], clusters[test]
    n_clusters = len(np.unique(clusters))
    summary = {"target": target, "model": model, "clusters": n_clusters, "train_windows": int(train.sum()),
               "held_out_windows": int(test.sum()),
               "surrogate_balanced_accuracy": balanced_accuracy_score(held_clusters, booster.predict(held_matrix)),
               "chance_balanced_accuracy": 1 / n_clusters}
    roles = FEATURE_ROLES[target]
    groups = [("feature", feature, roles[feature], [feature]) for feature in roles]
    groups += [("role", role, role, [f for f, r in roles.items() if r == role]) for role in ROLES]
    importances = []
    for level, name, role, columns in groups:
        mean, std = shuffled_accuracy_drop(booster, held_matrix, held_clusters, columns, rng, cfg.permutation_repeats)
        importances.append({"target": target, "model": model, "level": level, "name": name, "role": role,
                            "importance": mean, "importance_std": std})
    return summary, importances


def readable_tree(target: str, model: str, features: pd.DataFrame, assignments: pd.DataFrame,
                  config: PipelineConfig) -> tuple[str, float]:
    """(the tree as text rules, its balanced accuracy on held-out roads).

    Categories become one column per value (`vehicle_id=veh04 > 0.5` means veh04); a missing number is -1
    (e.g. a car without OBD), below every real value except vibration, which is never missing."""
    cfg = config.explain
    categorical = [c for c in features.columns if c in CATEGORICAL_FEATURES]
    matrix = (pd.get_dummies(features, columns=categorical, prefix_sep="=", dtype=float)
              .astype(float).fillna(MISSING_IN_TREE))
    clusters = assignments["cluster"].to_numpy()
    train, test = surrogate_rows(assignments)
    tree = DecisionTreeClassifier(max_depth=cfg.tree_depth, min_samples_leaf=cfg.tree_min_leaf_windows,
                                  class_weight="balanced", random_state=cfg.seed).fit(matrix[train], clusters[train])
    accuracy = balanced_accuracy_score(clusters[test], tree.predict(matrix[test]))
    names = assignments.groupby("cluster")["predicted_class"].first()
    rules = export_text(tree, feature_names=list(matrix.columns), decimals=2,
                        class_names=[f"cluster {c} ({names[c]})" for c in tree.classes_])
    header = (f"# {target} / {model}: depth-{cfg.tree_depth} decision tree from readable window features to the "
              f"cluster\n# balanced accuracy on held-out roads: {accuracy:.2f}\n"
              f"# categories are one column per value (vehicle_id=veh04 > 0.50 means veh04); "
              f"a missing number is {MISSING_IN_TREE:g}\n\n")
    return header + rules, accuracy


# ---- 3. turning bands (road condition) ----
def turning_bands(model: str, assignments: pd.DataFrame, sequences: SequenceSet,
                  rng: np.random.Generator) -> pd.DataFrame:
    """Per turn band of the covered windows: class shares, vibration and jerk per class, and the consistency gain
    across sessions on held-out roads (chance keeps speed band and road class; the band already fixes turning)."""
    frame = assignments.assign(vibration=channel_mean(sequences, "acc_dyn_mag"))
    covered = frame[frame["covered_road"]]
    covered = covered.assign(_turn=turn_band(covered["yaw_std_dps"]))
    classes = [c for c in ROAD_CONDITION_CLASSES if c in set(covered["predicted_class"])]
    rows = []
    for band, windows in covered.groupby("_turn"):
        shares = windows["predicted_class"].value_counts(normalize=True)
        by_class = windows.groupby("predicted_class")[["vibration", "mean_jerk"]].mean()
        measured = road_condition_consistency(windows[windows["held_out"]], "predicted_class", rng,
                                              control_turning=False)
        row = {"model": model, "turn_band": "unknown" if band == UNKNOWN_TURN_BAND else f"q{band + 1}",
               "yaw_std_dps_from": windows["yaw_std_dps"].min(), "yaw_std_dps_to": windows["yaw_std_dps"].max(),
               "windows": len(windows)}
        for c in classes:
            row[f"share_{c}"] = float(shares.get(c, 0.0))
            row[f"vibration_{c}"] = by_class["vibration"].get(c, np.nan)
            row[f"jerk_{c}"] = by_class["mean_jerk"].get(c, np.nan)
        rows.append({**row, "held_out_windows": measured["windows"], "consistency": measured["consistency"],
                     "chance_reference": measured["chance_reference"], "consistency_gain": measured["consistency_gain"]})
    return pd.DataFrame(rows)


# ---- the step ----
def print_summary(summaries: pd.DataFrame, importances: pd.DataFrame, ablation: pd.DataFrame) -> None:
    roles = importances[importances["level"] == "role"].pivot_table(index=["target", "model"], columns="name",
                                                                     values="importance")
    print("\nsurrogate (balanced accuracy on held-out roads) and the accuracy lost per role when it is shuffled:")
    print(summaries.set_index(["target", "model"])[["surrogate_balanced_accuracy", "tree_balanced_accuracy",
                                                    "chance_balanced_accuracy"]].join(roles).round(3).to_string())
    top = (importances[importances["level"] == "feature"].sort_values("importance", ascending=False)
           .groupby(["target", "model"]).head(3))
    print("\ntop 3 features per target and model:")
    print(top[["target", "model", "name", "role", "importance"]].round(3).to_string(index=False))
    print("\nchannels whose shuffling changes the most windows' cluster:")
    print(ablation.sort_values("cluster_changed", ascending=False).groupby(["target", "model"]).head(3)
          .round(3).to_string(index=False))


def explain(paths: Paths, config: PipelineConfig) -> None:
    """Every check for every target and model; tables in results/explain_*.csv, one tree per target and model."""
    device = pick_device(config.training.device)
    results = paths.results_dir
    results.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.explain.seed)
    ablation, summaries, importances, turning = [], [], [], []
    for target in TARGETS:
        sequences = SequenceSet.load(paths.sequences_dir(TRAIN_MODE), target)
        for model in MODELS:
            print(f"{target} / {model}", flush=True)
            assignments = pd.read_parquet(paths.assignments_file(target, model))
            ablation += channel_ablation(target, model, sequences, assignments, paths, config, device)
            features = window_features(target, assignments, sequences, config)
            summary, model_importances = surrogate(target, model, features, assignments, config)
            tree_text, summary["tree_balanced_accuracy"] = readable_tree(target, model, features, assignments, config)
            (results / f"explain_tree_{target}_{model}.txt").write_text(tree_text, encoding="utf-8")
            summaries.append(summary)
            importances += model_importances
            if target == ROAD_CONDITION:
                turning.append(turning_bands(model, assignments, sequences, rng))

    ablation, summaries, importances = pd.DataFrame(ablation), pd.DataFrame(summaries), pd.DataFrame(importances)
    ablation.round(4).to_csv(results / "explain_channel_ablation.csv", index=False)
    summaries.round(4).to_csv(results / "explain_surrogate.csv", index=False)
    importances.round(4).to_csv(results / "explain_importance.csv", index=False)
    pd.concat(turning).round(4).to_csv(results / "explain_turning_bands.csv", index=False)
    print_summary(summaries, importances, ablation)
    print(f"explain step done -> {results}")
