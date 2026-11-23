"""The cleaning statistics a model was trained with, saved as JSON and reused unchanged at inference.

New data must reach the encoder in the scale it was trained with: inference never refits a split, an
accelerometer scale or a mean / std on the data it is classifying.
"""

import json
from pathlib import Path

import pandas as pd

from cleaning.accelerometer import AXES
from config import PipelineConfig


def accelerometer_scales_to_json(per_band: pd.DataFrame, per_vehicle: pd.DataFrame) -> dict:
    return {"per_speed_band": [{"vehicle_id": vehicle, "speed_band": int(band), **row.to_dict()}
                               for (vehicle, band), row in per_band.iterrows()],
            "per_vehicle": per_vehicle.to_dict(orient="index")}


def accelerometer_scales_from_json(scales: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_band = pd.DataFrame(scales["per_speed_band"]).set_index(["vehicle_id", "speed_band"])[AXES]
    per_vehicle = pd.DataFrame.from_dict(scales["per_vehicle"], orient="index")[AXES]
    return per_band, per_vehicle


def save_normalization(path: Path, normalization: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(normalization, indent=2, ensure_ascii=False), encoding="utf-8")


def load_normalization(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist: train first (python pipeline.py run)")
    return json.loads(path.read_text(encoding="utf-8"))


def check_same_input_shaping(trained: dict, config: PipelineConfig) -> None:
    """Refuse to build inference sequences when a cleaning constant changed since training."""
    current = json.loads(json.dumps(config.input_shaping()))      # same types as the saved JSON (tuples -> lists)
    if trained["input_shaping"] != current:
        changed = {group: {k: (trained["input_shaping"][group].get(k), v) for k, v in values.items()
                           if trained["input_shaping"][group].get(k) != v}
                   for group, values in current.items()}
        raise ValueError(f"cleaning constants changed since training (trained, now): "
                         f"{ {g: c for g, c in changed.items() if c} }; train again")
