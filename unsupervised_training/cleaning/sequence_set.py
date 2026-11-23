"""The sequences of one target, as the encoder consumes them, with one metadata row per sequence."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class SequenceSet:
    """values (n, length, channels), mask (n, length; True = real data) and meta (same order as values)."""

    values: np.ndarray
    mask: np.ndarray
    channels: list[str]
    meta: pd.DataFrame

    def __post_init__(self):
        if not (len(self.values) == len(self.mask) == len(self.meta)):
            raise ValueError("values, mask and meta must have one row per sequence")

    def __len__(self) -> int:
        return len(self.values)

    def subset(self, rows: np.ndarray) -> "SequenceSet":
        """Only the given rows (boolean mask or indices), meta re-indexed from 0."""
        return SequenceSet(self.values[rows], self.mask[rows], self.channels,
                           self.meta.iloc[np.flatnonzero(rows) if rows.dtype == bool else rows].reset_index(drop=True))

    def save(self, directory: Path, target: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / f"{target}.npz", values=self.values, mask=self.mask,
                            channels=np.array(self.channels))
        self.meta.to_parquet(directory / f"{target}_meta.parquet", index=False)

    @classmethod
    def load(cls, directory: Path, target: str) -> "SequenceSet":
        path = directory / f"{target}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist: run the cleaning step first")
        arrays = np.load(path)
        return cls(arrays["values"], arrays["mask"], list(arrays["channels"]),
                   pd.read_parquet(directory / f"{target}_meta.parquet"))
