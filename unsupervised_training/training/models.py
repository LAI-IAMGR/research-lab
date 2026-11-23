"""The encoders the pipeline trains and benchmarks, by name (config.MODELS)."""

import torch

from config import MODELS, ROAD_CONDITION, TRAFFIC_FLOW, PipelineConfig
from training.encoder_model import EncoderModel
from training.gru_autoencoder import GRUAutoencoder
from training.road_pairs import RoadPairs
from training.ts2vec import TS2Vec

MODEL_CLASSES = {"ts2vec": TS2Vec, "gru": GRUAutoencoder}
MODEL_LABELS = {"ts2vec": "TS2Vec", "gru": "GRU autoencoder"}
assert set(MODEL_CLASSES) == set(MODELS), "config.MODELS and MODEL_CLASSES must list the same models"


def build_model(model: str, target: str, channels: list[str], config: PipelineConfig, device: str,
                augmentation=None, road_pairs: RoadPairs | None = None) -> EncoderModel:
    """A new, untrained encoder of the given kind, with the training settings of config."""
    cfg = config.training
    dropout = [channels.index(c) for c in cfg.traffic_dropout_channels] if target == TRAFFIC_FLOW else []
    common = dict(n_channels=len(channels), output_dim=cfg.output_dim, learning_rate=cfg.learning_rate,
                  batch_size=cfg.batch_size, dropout_channels=dropout, augmentation=augmentation, device=device,
                  seed=cfg.seed)
    if model == "ts2vec":
        uses_pairs = target == ROAD_CONDITION and road_pairs is not None
        return TS2Vec(**common, hidden_dim=cfg.hidden_dim, depth=cfg.depth, road_pairs=road_pairs if uses_pairs else None,
                      pair_weight=cfg.road_pair_weight if uses_pairs else 0.0, pair_temperature=cfg.road_pair_temperature)
    return GRUAutoencoder(**common, hidden_dim=cfg.gru_hidden_dim, layers=cfg.gru_layers,
                          input_mask_probability=cfg.gru_input_mask_probability)


def load_encoder(path, device=None) -> tuple[EncoderModel, dict]:
    """The trained encoder saved at path (its kind is stored in the file)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist: train first (python pipeline.py run)")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = MODEL_CLASSES[saved["kind"]](**saved["config"], device=device)
    model.net.load_state_dict(saved["state_dict"])
    model.history = saved["history"]
    model.dropout_channels = list(saved.get("dropout_channels", []))
    return model, saved
