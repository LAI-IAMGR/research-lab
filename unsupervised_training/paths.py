"""Where every step reads and writes.

Two roots:
- shared: research-lab/shared/datasets, the data both approaches and the API use (raw CSVs, OSM cache, windows,
  the predictions file the API loads). Paths inside it keep their names because the API and the supervised
  approach read them.
- work: research-lab/unsupervised_training, this approach's own artifacts (sequences, models) and results.

Both can be moved with the IAMGR_SHARED_DIR / IAMGR_WORK_DIR environment variables (e.g. to test the pipeline on
a copy without touching the trained models).
"""

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_WORK_DIR = Path(__file__).resolve().parent
DEFAULT_SHARED_DIR = DEFAULT_WORK_DIR.parent / "shared" / "datasets"

TRAIN_MODE = "train"
INFERENCE_MODE = "inference"


@dataclass(frozen=True)
class Paths:
    """Every input and output location of the pipeline."""

    shared: Path
    work: Path

    @classmethod
    def from_environment(cls) -> "Paths":
        """Default locations, unless IAMGR_SHARED_DIR / IAMGR_WORK_DIR point elsewhere."""
        return cls(shared=Path(os.environ.get("IAMGR_SHARED_DIR", DEFAULT_SHARED_DIR)).resolve(),
                   work=Path(os.environ.get("IAMGR_WORK_DIR", DEFAULT_WORK_DIR)).resolve())

    # ---- inputs added by hand ----
    @property
    def raw_dir(self) -> Path:
        """The server's session exports (all_sessions_*.csv), added by hand; ignored by git (hundreds of MB)."""
        return self.shared / "raw"

    @property
    def osm_cache_dir(self) -> Path:
        """One Overpass answer per tile; downloaded once, then read from disk."""
        return self.shared / "osm_cache"

    @property
    def manual_labels_csv(self) -> Path:
        return self.shared / "janelas" / "labels_janelas.csv"

    # ---- sessions step (shared with the API and the supervised approach) ----
    @property
    def windows_dir(self) -> Path:
        return self.shared / "janelas"

    @property
    def windows_csv(self) -> Path:
        return self.windows_dir / "janelas_dataset.csv"

    @property
    def trajectories_csv(self) -> Path:
        return self.windows_dir / "trajetos.csv"

    @property
    def session_roads_csv(self) -> Path:
        return self.windows_dir / "sessoes_refs.csv"

    @property
    def vehicles_csv(self) -> Path:
        return self.windows_dir / "veiculos.csv"

    @property
    def points_parquet(self) -> Path:
        return self.windows_dir / "pontos.parquet"

    @property
    def predictions_csv(self) -> Path:
        """The file the API loads (api/scripts/load_janelas.py reads this exact path)."""
        return self.shared / "previsoes" / "previsoes_nao_supervisionado.csv"

    @property
    def traffic_profile_csv(self) -> Path:
        """The usual traffic of each road segment and time slot (not loaded by the API yet)."""
        return self.shared / "previsoes" / "traffic_profile.csv"

    # ---- this approach's artifacts ----
    @property
    def artifacts_dir(self) -> Path:
        return self.work / "artifacts"

    def sequences_dir(self, mode: str) -> Path:
        """Sequences built for training (with a split) or for inference (with the trained scale)."""
        return self.artifacts_dir / "sequences" / mode

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def embeddings_dir(self) -> Path:
        return self.artifacts_dir / "embeddings"

    @property
    def results_dir(self) -> Path:
        return self.work / "results"

    @property
    def figures_dir(self) -> Path:
        return self.results_dir / "figures"

    def encoder_file(self, target: str, model: str) -> Path:
        return self.models_dir / f"encoder_{target}_{model}.pt"

    def embeddings_file(self, target: str, model: str) -> Path:
        return self.embeddings_dir / f"{target}_{model}.npy"

    def clusters_file(self, target: str, model: str) -> Path:
        return self.models_dir / f"clusters_{target}_{model}.joblib"

    def assignments_file(self, target: str, model: str) -> Path:
        """Every training-run window with its cluster, class, confidence and metadata (for evaluation)."""
        return self.artifacts_dir / "clusters" / f"{target}_{model}.parquet"

    def reliability_file(self, target: str, model: str) -> Path:
        return self.artifacts_dir / "clusters" / f"{target}_{model}_reliability.parquet"

    @property
    def selected_models_json(self) -> Path:
        """Which model won the benchmark for each target (the one inference uses)."""
        return self.models_dir / "selected_models.json"

    @property
    def model_normalization_json(self) -> Path:
        """The cleaning statistics the encoders were trained with (inference reuses them)."""
        return self.models_dir / "normalization.json"
