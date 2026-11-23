"""Training step: every model of config.MODELS, for each target, on the training sessions of covered roads.

Only sequences on road segments with enough sessions are used, minus the held-out segments (the benchmark's
test roads), and the less driven segments are oversampled. For road condition, TS2Vec also learns from pairs of
the same segment on different days. Every sequence is then encoded (held-out and uncovered too), so the
clustering and evaluation steps can use all of them.
"""

import shutil

import matplotlib

matplotlib.use("Agg")       # no display on the server
import matplotlib.pyplot as plt
import numpy as np
import torch

from cleaning.build import NORMALIZATION_FILE
from cleaning.normalization import load_normalization
from cleaning.sequence_set import SequenceSet
from config import MODELS, ROAD_CONDITION, TARGETS, TRAFFIC_FLOW, PipelineConfig
from paths import TRAIN_MODE, Paths
from roads.coverage import coverage_summary, row_roles
from roads.oversampling import oversampling_weights
from training.augmentation import traffic_resampling
from training.models import build_model
from training.road_pairs import RoadPairs


def pick_device(wanted: str) -> str:
    if wanted == "cuda" and not torch.cuda.is_available():
        print("WARNING: no GPU (torch.cuda.is_available() = False), using the CPU")
        return "cpu"
    return wanted


def train_one(model_name: str, target: str, sequences: SequenceSet, normalization: dict, config: PipelineConfig,
              device: str, max_epochs: int):
    """Fit one encoder on the covered, non-held-out training sequences, early stopping on the validation ones."""
    rule = config.road_data[target]
    roles = row_roles(sequences.meta, rule)
    train_meta = sequences.meta[roles.train]
    weights = oversampling_weights(train_meta, rule)
    print(f"\n{target} / {model_name}: train {roles.train.sum():,} | validation {roles.validation.sum():,} | "
          f"held out {roles.held_out.sum():,} | least driven segment drawn {weights.max() / weights.min():.1f}x "
          f"as often as the most driven")
    augmentation = (traffic_resampling(normalization, config.traffic, config.training.resampling_max_gap_s,
                                       config.training.resampling_probability) if target == TRAFFIC_FLOW else None)
    pairs = (RoadPairs(train_meta["segment_id"].to_numpy(), train_meta["session_id"].to_numpy())
             if target == ROAD_CONDITION else None)
    model = build_model(model_name, target, sequences.channels, config, device, augmentation, pairs)
    model.fit(sequences.values[roles.train], sequences.mask[roles.train],
              sequences.values[roles.validation], sequences.mask[roles.validation],
              epochs=max_epochs, patience=config.training.patience,
              min_learning_rate_fraction=config.training.min_learning_rate_fraction, sample_weights=weights)
    return model


def plot_training_curves(histories: dict, path) -> None:
    figure, axes = plt.subplots(1, len(histories), figsize=(5 * len(histories), 3.5), squeeze=False)
    for axis, ((target, model), history) in zip(axes[0], histories.items()):
        history = np.array(history)
        axis.plot(history[:, 0], history[:, 1], label="train")
        axis.plot(history[:, 0], history[:, 2], label="validation")
        axis.set(title=f"{model} | {target}", xlabel="epoch", ylabel="loss")
        axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def train_encoders(paths: Paths, config: PipelineConfig, max_epochs: int | None = None) -> None:
    """Train, save and encode every (target, model); copy the cleaning statistics next to the encoders."""
    sequences_dir = paths.sequences_dir(TRAIN_MODE)
    normalization = load_normalization(sequences_dir / NORMALIZATION_FILE)
    device = pick_device(config.training.device)
    epochs = max_epochs or config.training.max_epochs
    histories = {}
    for target in TARGETS:
        sequences = SequenceSet.load(sequences_dir, target)
        print(f"{target}: {coverage_summary(sequences.meta, config.road_data[target])}")
        for model_name in MODELS:
            model = train_one(model_name, target, sequences, normalization, config, device, epochs)
            resampling = ({"max_gap_s": config.training.resampling_max_gap_s,
                           "probability": config.training.resampling_probability} if target == TRAFFIC_FLOW else None)
            model.save(paths.encoder_file(target, model_name), channels=sequences.channels, target=target,
                       resampling=resampling)
            paths.embeddings_dir.mkdir(parents=True, exist_ok=True)
            np.save(paths.embeddings_file(target, model_name),
                    model.encode(sequences.values, sequences.mask).astype(np.float32))
            histories[(target, model_name)] = model.history
    ## INFERENCE MUST CLEAN NEW DATA WITH THE STATISTICS THESE ENCODERS WERE TRAINED ON
    shutil.copy(sequences_dir / NORMALIZATION_FILE, paths.model_normalization_json)
    plot_training_curves(histories, paths.figures_dir / "training_curves.png")
    print(f"training step done -> {paths.models_dir}")
