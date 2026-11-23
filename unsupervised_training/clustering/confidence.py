"""Class probabilities and confidence of each window (the API's `_conf`).

K-means gives no probabilities. Membership is that of a mixture of spherical gaussians on the K-means centroids
(K-means is the limit of that mixture): p_k ∝ exp(-d_k² / T), summed over the clusters that share a class.

The temperature T is calibrated on validation sessions: each window is encoded several times with the
perturbations the encoder was trained to ignore (timestamp masking and dropout; for traffic also OBD erased and
GPS resampling), and we count how often it keeps its class. T is the one that makes the confidence closest to
that agreement (least squares, like a Brier score): conf = 0.7 means "the window keeps its class in ~70 % of the
perturbations". It measures closeness to a boundary, not how separated the clusters are (that is silhouette).

Why not 1 / d² (fuzzy c-means, m = 2): with 320-dimensional vectors it is almost equal for every cluster
(2nd full training: median 0.37, max 0.45), and the API showed every window as unknown.
"""

import numpy as np

TEMPERATURES = np.geomspace(1e-5, 1.0, 101)


def class_probabilities(squared_distances: np.ndarray, temperature: float, cluster_classes: list[str],
                        classes: list[str]) -> np.ndarray:
    """(n, len(classes)) probabilities: the cluster memberships summed per class."""
    logits = -np.asarray(squared_distances, dtype=np.float64) / temperature
    membership = np.exp(logits - logits.max(axis=1, keepdims=True))
    membership /= membership.sum(axis=1, keepdims=True)
    cluster_classes = np.asarray(cluster_classes)
    return np.column_stack([membership[:, cluster_classes == c].sum(axis=1) for c in classes])


def predict_classes(squared_distances: np.ndarray, temperature: float, cluster_classes: list[str],
                    classes: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(class of the nearest cluster, its probability, all class probabilities).

    The class is the K-means decision (nearest centroid); the confidence is that class's summed membership."""
    probabilities = class_probabilities(squared_distances, temperature, cluster_classes, classes)
    predicted = np.asarray(cluster_classes)[np.asarray(squared_distances).argmin(axis=1)]
    column = {c: j for j, c in enumerate(classes)}
    confidence = probabilities[np.arange(len(predicted)), [column[c] for c in predicted]]
    return predicted, confidence, probabilities


def calibrate_temperature(squared_distances: np.ndarray, cluster_classes: list[str], classes: list[str],
                          agreement: np.ndarray, temperatures: np.ndarray = TEMPERATURES) -> tuple[float, float]:
    """Temperature whose confidence is closest to the measured agreement; returns (T, mean squared error)."""
    errors = [np.mean((predict_classes(squared_distances, t, cluster_classes, classes)[1] - agreement) ** 2)
              for t in temperatures]
    best = int(np.argmin(errors))
    if best in (0, len(temperatures) - 1):
        print(f"WARNING: the calibrated temperature is at the edge of the grid ({temperatures[best]:.1e})")
    return float(temperatures[best]), float(errors[best])
