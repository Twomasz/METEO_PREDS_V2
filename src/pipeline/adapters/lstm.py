"""LSTM sequence adapter with sliding temporal windows."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.pipeline.adapters.base import BaseDatasetAdapter
from src.pipeline.core import ERA5DataCore
from src.pipeline.memory import flatten_timeseries_chunked, free_arrays


class _LSTMSequenceDataset(Dataset):
    def __init__(self, sequences: np.ndarray, targets: np.ndarray) -> None:
        self.sequences = torch.from_numpy(sequences)
        self.targets = torch.from_numpy(targets)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.targets[idx]


class LSTMDataLoaderAdapter(BaseDatasetAdapter):
    """
    Build 3D sequences: (batch, seq_len, features).

    Each timestep feature vector = flattened (vars x grid).
    Target = flattened vector at T + seq_len.
    """

    def __init__(
        self,
        core: ERA5DataCore,
        seq_len: int = 12,
        batch_size: int = 32,
        shuffle: bool = True,
    ) -> None:
        super().__init__(core)
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.shuffle = shuffle

    def _build_sequences(self, flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_time = flat.shape[0]
        if n_time <= self.seq_len:
            raise ValueError('Not enough timesteps for requested seq_len.')

        n_samples = n_time - self.seq_len
        n_features = flat.shape[1]
        sequences = np.empty((n_samples, self.seq_len, n_features), dtype=flat.dtype)
        targets = np.empty((n_samples, n_features), dtype=flat.dtype)

        for i in range(n_samples):
            sequences[i] = flat[i:i + self.seq_len]
            targets[i] = flat[i + self.seq_len]

        return sequences, targets

    def build(self, years: list[int]) -> _LSTMSequenceDataset:
        ds = self.core.select_years(years, normalized=True)
        flat, _ = flatten_timeseries_chunked(ds, self.core.variables)
        x, y = self._build_sequences(flat)
        free_arrays(flat)
        return _LSTMSequenceDataset(x, y)

    def get_dataloader(self, years: list[int]) -> DataLoader:
        dataset = self.build(years)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            drop_last=False,
        )

    def build_split(self, split: str) -> _LSTMSequenceDataset:
        from config import DATA_SPLITS

        return self.build(DATA_SPLITS[split])
