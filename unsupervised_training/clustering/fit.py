"""Clustering step: K-means on each model's vectors, a class per cluster, calibrated confidence.

Vectors are scaled to norm 1 first (the encoders compare by direction). The K-means is fitted only on covered,
non-held-out training sequences, and then assigns every window:
- road condition: fitted on ROAD PROFILE vectors, one per segment (each session's windows averaged, then the
  sessions averaged): the clusters are made of roads, not of single trips;
- traffic: fitted on the windows, with the oversampling weights (traffic is a moment, the road pattern comes
  later, at prediction).

K is chosen per target and model among config.clustering.k_candidates, by the same score as the benchmark
(consistency gain across sessions), on segment folds of the training roads: the K-means is fitted on one part of
the roads and scored on the other. Not by silhouette: in 320 dimensions it is 0.03-0.15 for almost every K, and
where it peaks (traffic, K = 2: stopped vs moving) there are fewer clusters than the API has classes. Not on the
held-out roads either: they stay a fair test of the chosen K in the benchmark.

HDBSCAN is not used: in 320 dimensions without reduction all distances look alike and most windows end up noise.
"""

import hashlib
from dataclasses import asdict

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from cleaning.normalization import load_normalization
from cleaning.sequence_set import SequenceSet
from clustering.confidence import calibrate_temperature, predict_classes
from clustering.naming import (name_road_condition_clusters, name_traffic_clusters, ordered_classes,
                               traffic_cluster_stats)
from config import (MODELS, ROAD_CONDITION, ROAD_CONDITION_CLASSES, TARGETS, TRAFFIC_FLOW, TRAFFIC_FLOW_CLASSES,
                    ClusteringConfig, PipelineConfig)
from evaluation.benchmark import target_consistency
from evaluation.metrics import nmi, stop_recall
from paths import TRAIN_MODE, Paths
from roads.coverage import RowRoles, row_roles
from roads.holdout import segment_folds
from roads.oversampling import oversampling_weights
from training.augmentation import traffic_resampling
from training.encoder_model import EncoderModel
from training.models import load_encoder
from training.train import pick_device


def unit_rows(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


def file_sha256(path) -> str:
    """Fingerprint of an encoder, so a K-means is never used with another encoder."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def channel_mean(sequences: SequenceSet, channel: str) -> np.ndarray:
    """Mean of one channel per sequence, over the steps with data."""
    values, mask = sequences.values[:, :, sequences.channels.index(channel)], sequences.mask
    return (values * mask).sum(1) / np.maximum(mask.sum(1), 1)


def segment_profile_vectors(vectors: np.ndarray, meta: pd.DataFrame) -> np.ndarray:
    """One unit vector per segment: each session's windows averaged, then the sessions (each session counts once)."""
    frame = pd.DataFrame(vectors, index=meta.index)
    per_session = frame.groupby([meta["segment_id"], meta["session_id"]]).mean()
    return unit_rows(per_session.groupby(level="segment_id").mean().to_numpy())


def search_k(vectors: np.ndarray, weights: np.ndarray, cfg: ClusteringConfig, target: str) -> pd.DataFrame:
    """Inertia (elbow) and silhouette for K = k_min..k_max (and every candidate K), for the figure only.
    Silhouette is O(n²): on a weighted sample."""
    rng = np.random.default_rng(cfg.seed)
    sample = rng.choice(len(vectors), min(cfg.silhouette_sample, len(vectors)), replace=False, p=weights / weights.sum())
    rows = []
    for k in range(cfg.k_min, max(cfg.k_max, *cfg.k_candidates[target]) + 1):
        kmeans = KMeans(k, n_init=cfg.n_init_search, random_state=cfg.seed).fit(vectors, sample_weight=weights)
        rows.append({"target": target, "k": k, "inertia": kmeans.inertia_,
                     "silhouette": silhouette_score(vectors[sample], kmeans.labels_[sample])})
    return pd.DataFrame(rows)


def stability(vectors_fit, weights, vectors_all, k: int, cfg: ClusteringConfig) -> float:
    """Mean pairwise ARI between K-means runs with different seeds (each with n_init_final restarts)."""
    runs = [KMeans(k, n_init=cfg.n_init_final, random_state=cfg.seed + s).fit(vectors_fit, sample_weight=weights)
            .predict(vectors_all) for s in range(cfg.stability_seeds)]
    return float(np.mean([adjusted_rand_score(a, b) for i, a in enumerate(runs) for b in runs[i + 1:]]))


def cluster_classes_for(target: str, sequences: SequenceSet, clusters: np.ndarray, cfg: ClusteringConfig) -> dict[int, str]:
    if target == ROAD_CONDITION:
        vibration = pd.Series(channel_mean(sequences, "acc_dyn_mag")).groupby(clusters).mean()
        return name_road_condition_clusters(vibration)
    return name_traffic_clusters(traffic_cluster_stats(sequences.meta, clusters, cfg.stopped_window_min_fraction))


def measured_agreement(encoder: EncoderModel, augmentation, sequences: SequenceSet, rows: np.ndarray, base: np.ndarray,
                       kmeans: KMeans, cluster_classes: list[str], classes: list[str], cfg: ClusteringConfig) -> np.ndarray:
    """Share of perturbed encodings in which each window keeps its unperturbed class (base)."""
    agreement = np.zeros(rows.sum())
    for s in range(cfg.perturbations):
        perturbed = encoder.encode_perturbed(sequences.values[rows], sequences.mask[rows], augmentation=augmentation,
                                             seed=cfg.seed + s)
        agreement += predict_classes(kmeans.transform(unit_rows(perturbed)) ** 2, 1.0, cluster_classes, classes)[0] == base
    return agreement / cfg.perturbations


def fitting_set(target: str, vectors: np.ndarray, meta: pd.DataFrame, train_rows: np.ndarray,
                config: PipelineConfig) -> tuple[np.ndarray, np.ndarray]:
    """(vectors the K-means is fitted on, their weights): road profiles for road condition, windows for traffic."""
    if target == ROAD_CONDITION:
        profiles = segment_profile_vectors(vectors[train_rows], meta[train_rows].reset_index(drop=True))
        return profiles, np.ones(len(profiles))     # one point per road: already balanced across roads
    return vectors[train_rows], oversampling_weights(meta[train_rows], config.road_data[target])


def classes_with_k(target: str, k: int, vectors: np.ndarray, sequences: SequenceSet, fit_rows: np.ndarray,
                   config: PipelineConfig) -> np.ndarray:
    """Class of every window from a K-means with K = k fitted on fit_rows, the way the final one is fitted."""
    cfg = config.clustering
    fit_vectors, fit_weights = fitting_set(target, vectors, sequences.meta, fit_rows, config)
    kmeans = KMeans(k, n_init=cfg.n_init_search, random_state=cfg.seed).fit(fit_vectors, sample_weight=fit_weights)
    clusters = kmeans.predict(vectors)
    names = cluster_classes_for(target, sequences, clusters, cfg)
    return pd.Series(clusters).map(names).to_numpy()


def score_k(target: str, k: int, vectors: np.ndarray, sequences: SequenceSet, roles: RowRoles, folds: np.ndarray,
            config: PipelineConfig) -> dict:
    """K = k scored on each fold of the training roads by a K-means fitted on the other folds; mean of the folds.

    Scored like the benchmark (consistency gain across sessions), plus NMI with the vehicle and, for traffic, the
    share of windows with stops that get a stop class."""
    cfg = config.clustering
    per_fold, classes_seen = [], set()
    for fold in range(cfg.selection_folds):
        in_fold = folds == fold
        classes = classes_with_k(target, k, vectors, sequences, roles.train & ~in_fold, config)
        scored_rows = (roles.train | roles.validation) & in_fold
        scored = sequences.meta[scored_rows].assign(predicted_class=classes[scored_rows])
        rng = np.random.default_rng(cfg.seed)           # the same shuffles for every K: differences are the K's
        per_fold.append({
            "selection_gain": target_consistency(target, scored, "predicted_class", rng)["consistency_gain"],
            "selection_nmi_vehicle": nmi(scored["vehicle_id"], scored["predicted_class"]),
            "selection_stop_recall": (stop_recall(scored, "predicted_class", cfg.stopped_window_min_fraction)
                                      if target == TRAFFIC_FLOW else np.nan)})
        classes_seen |= set(scored["predicted_class"])
    all_classes = ROAD_CONDITION_CLASSES if target == ROAD_CONDITION else TRAFFIC_FLOW_CLASSES
    return {"k": k, **pd.DataFrame(per_fold).mean().to_dict(),
            "selection_classes": "|".join(c for c in all_classes if c in classes_seen)}


def choose_k(selection: pd.DataFrame, max_nmi_vehicle: float) -> int:
    """The K with the best selection gain whose classes do not follow the vehicle; ties go to the smaller K."""
    eligible = selection[selection["selection_nmi_vehicle"] <= max_nmi_vehicle]
    if eligible.empty:
        print(f"WARNING: at every K the classes follow the vehicle (NMI > {max_nmi_vehicle}); choosing by gain anyway")
        eligible = selection
    ranked = (eligible.assign(_gain=eligible["selection_gain"].fillna(-np.inf))
              .sort_values(["_gain", "k"], ascending=[False, True]))
    return int(ranked["k"].iat[0])


def select_k(target: str, vectors: np.ndarray, sequences: SequenceSet, roles: RowRoles,
             config: PipelineConfig) -> tuple[int, pd.DataFrame]:
    """(chosen K, one row per candidate K with its selection scores and whether it was chosen)."""
    cfg = config.clustering
    folds = segment_folds(sequences.meta["segment_id"], cfg.selection_folds, cfg.seed)
    selection = pd.DataFrame([score_k(target, k, vectors, sequences, roles, folds, config)
                              for k in cfg.k_candidates[target]])
    k = choose_k(selection, config.benchmark.max_nmi_vehicle)
    selection["chosen"] = selection["k"] == k
    print(selection.round(3).to_string(index=False))
    return k, selection


def fit_target(target: str, model: str, paths: Paths, config: PipelineConfig, normalization: dict,
               device: str) -> tuple[dict, pd.DataFrame]:
    """K-means, class names, confidence and assignments for one (target, model); returns its summary row."""
    cfg = config.clustering
    sequences = SequenceSet.load(paths.sequences_dir(TRAIN_MODE), target)
    vectors = unit_rows(np.load(paths.embeddings_file(target, model)))
    meta = sequences.meta
    roles = row_roles(meta, config.road_data[target])
    fit_vectors, fit_weights = fitting_set(target, vectors, meta, roles.train, config)

    print(f"\n{target} / {model}: choosing K among {list(cfg.k_candidates[target])}")
    k, selection = select_k(target, vectors, sequences, roles, config)
    k_table = (search_k(fit_vectors, fit_weights, cfg, target).merge(selection, on="k", how="outer")
               .assign(target=target, model=model))
    k_table["chosen"] = k_table["chosen"].fillna(False).astype(bool)
    kmeans = KMeans(k, n_init=cfg.n_init_final, random_state=cfg.seed).fit(fit_vectors, sample_weight=fit_weights)
    clusters = kmeans.predict(vectors)
    names = cluster_classes_for(target, sequences, clusters, cfg)
    cluster_classes = [names[c] for c in range(k)]
    classes = ordered_classes(names, ROAD_CONDITION_CLASSES if target == ROAD_CONDITION else TRAFFIC_FLOW_CLASSES)

    encoder, saved = load_encoder(paths.encoder_file(target, model), device=device)
    augmentation = (traffic_resampling(normalization, config.traffic, saved["resampling"]["max_gap_s"],
                                       saved["resampling"]["probability"]) if saved.get("resampling") else None)
    squared = kmeans.transform(vectors) ** 2
    base = np.asarray(cluster_classes)[squared[roles.validation].argmin(axis=1)]
    agreement = measured_agreement(encoder, augmentation, sequences, roles.validation, base, kmeans, cluster_classes,
                                   classes, cfg)
    temperature, calibration_error = calibrate_temperature(squared[roles.validation], cluster_classes, classes, agreement)
    predicted, confidence, probabilities = predict_classes(squared, temperature, cluster_classes, classes)

    assignments = meta.assign(cluster=clusters, predicted_class=predicted, confidence=confidence.round(4),
                              covered_road=roles.covered, held_out=roles.held_out,
                              **{f"p_{c}": probabilities[:, j].round(4) for j, c in enumerate(classes)})
    paths.assignments_file(target, model).parent.mkdir(parents=True, exist_ok=True)
    assignments.to_parquet(paths.assignments_file(target, model), index=False)
    pd.DataFrame({"target": target, "model": model, "confidence": confidence[roles.validation],
                  "agreement": agreement}).to_parquet(paths.reliability_file(target, model), index=False)

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"kmeans": kmeans, "cluster_classes": cluster_classes, "classes": classes, "temperature": temperature,
                 "encoder_sha256": file_sha256(paths.encoder_file(target, model)),
                 "road_data_rule": asdict(config.road_data[target])}, paths.clusters_file(target, model))

    covered = roles.covered
    summary = {"target": target, "model": model, "k": k,
               "selection_gain": float(selection.loc[selection["chosen"], "selection_gain"].iat[0]),
               "fitted_on": "road profiles" if target == ROAD_CONDITION else "windows", "fit_points": len(fit_vectors),
               "silhouette": float(k_table.loc[k_table["k"] == k, "silhouette"].iat[0]),
               "stability_ari": stability(fit_vectors, fit_weights, vectors[covered], k, cfg),
               "temperature": temperature, "calibration_error": calibration_error,
               "mean_agreement": float(agreement.mean()), "median_confidence": float(np.median(confidence[covered])),
               "share_confidence_ge_min": float((confidence[covered] >= cfg.confidence_min).mean()),
               "covered_share": float(covered.mean())}
    print(f"{target} / {model}: K = {k} on {len(fit_vectors):,} {summary['fitted_on']} | clusters -> "
          f"{dict(enumerate(cluster_classes))} | stability ARI {summary['stability_ari']:.3f} | "
          f"median conf {summary['median_confidence']:.2f}")
    return summary, k_table


def fit_clusters(paths: Paths, config: PipelineConfig) -> None:
    normalization = load_normalization(paths.model_normalization_json)
    device = pick_device(config.training.device)
    summaries, k_tables = [], []
    for target in TARGETS:
        for model in MODELS:
            summary, k_table = fit_target(target, model, paths, config, normalization, device)
            summaries.append(summary)
            k_tables.append(k_table)
    paths.results_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(k_tables).round(4).to_csv(paths.results_dir / "k_selection.csv", index=False)
    pd.DataFrame(summaries).to_csv(paths.results_dir / "clustering_summary.csv", index=False)
    print(f"clustering step done -> {paths.models_dir}")
