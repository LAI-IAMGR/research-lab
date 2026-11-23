"""Clustering step: K-means on each model's vectors, a class per cluster, calibrated confidence.

Vectors are scaled to norm 1 first (the encoders compare by direction). The K-means is fitted only on covered,
non-held-out training sequences, and then assigns every window:
- road condition: fitted on ROAD PROFILE vectors, one per segment (each session's windows averaged, then the
  sessions averaged): the clusters are made of roads, not of single trips;
- traffic: fitted on the windows, with the oversampling weights (traffic is a moment, the road pattern comes
  later, at prediction).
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
from config import (MODELS, ROAD_CONDITION, ROAD_CONDITION_CLASSES, TARGETS, TRAFFIC_FLOW_CLASSES, ClusteringConfig,
                    PipelineConfig)
from paths import TRAIN_MODE, Paths
from roads.coverage import row_roles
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
    """Inertia (elbow) and silhouette for K = k_min..k_max (and the final K). Silhouette is O(n²): on a
    weighted sample."""
    rng = np.random.default_rng(cfg.seed)
    sample = rng.choice(len(vectors), min(cfg.silhouette_sample, len(vectors)), replace=False, p=weights / weights.sum())
    rows = []
    for k in range(cfg.k_min, max(cfg.k_max, cfg.final_k[target]) + 1):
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


def fit_target(target: str, model: str, paths: Paths, config: PipelineConfig, normalization: dict,
               device: str) -> tuple[dict, pd.DataFrame]:
    """K-means, class names, confidence and assignments for one (target, model); returns its summary row."""
    cfg = config.clustering
    sequences = SequenceSet.load(paths.sequences_dir(TRAIN_MODE), target)
    vectors = unit_rows(np.load(paths.embeddings_file(target, model)))
    meta = sequences.meta
    roles = row_roles(meta, config.road_data[target])
    fit_vectors, fit_weights = fitting_set(target, vectors, meta, roles.train, config)

    k_table = search_k(fit_vectors, fit_weights, cfg, target).assign(model=model)
    k = int(cfg.final_k[target])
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
