"""PyTorch Geometric adapter for static graph weather forecasting."""

from __future__ import annotations

from typing import Literal

import gc
import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from config import ADAPTER_LOAD_CHUNK, PIPELINE_DTYPE
from src.pipeline.adapters.base import BaseDatasetAdapter
from src.pipeline.core import ERA5DataCore
from src.pipeline.graph import build_grid_edge_index


class _GNNTemporalDataset(Dataset):
    def __init__(self, samples: list[Data]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Data:
        return self.samples[idx]


class GNNDatasetAdapter(BaseDatasetAdapter):
    """
    Build PyG Data objects with static graph topology.

    Builds samples in time chunks to limit peak RAM.
    """

    def __init__(
        self,
        core: ERA5DataCore,
        horizon: int = 1,
        graph_mode: Literal['8', 'radius'] = '8',
        radius_km: float | None = None,
        batch_size: int = 32,
        shuffle: bool = True,
        max_samples: int | None = None,
    ) -> None:
        super().__init__(core)
        self.horizon = horizon
        self.graph_mode = graph_mode
        self.radius_km = radius_km
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.max_samples = max_samples
        self._edge_index: torch.Tensor | None = None

    @property
    def edge_index(self) -> torch.Tensor:
        if self._edge_index is None:
            self._edge_index = build_grid_edge_index(
                self.core.latitudes,
                self.core.longitudes,
                mode=self.graph_mode,
                radius_km=self.radius_km,
            )
        return self._edge_index

    def _node_features_from_block(
        self,
        block: xr.Dataset,
        local_t: int,
    ) -> torch.Tensor:
        dtype = np.dtype(PIPELINE_DTYPE)
        features = []
        for var in self.core.variables:
            features.append(block[var].isel(time=local_t).values.reshape(-1).astype(dtype))
        return torch.from_numpy(np.stack(features, axis=1))

    def build(self, years: list[int]) -> _GNNTemporalDataset:
        ds = self.core.select_years(years, normalized=True)
        n_time = ds.sizes['time']
        if n_time <= self.horizon:
            raise ValueError('Not enough timesteps for requested horizon.')

        edge_index = self.edge_index
        samples: list[Data] = []
        n_samples = n_time - self.horizon
        if self.max_samples is not None:
            n_samples = min(n_samples, self.max_samples)

        for t0 in range(0, n_time - self.horizon, ADAPTER_LOAD_CHUNK):
            t1 = min(t0 + ADAPTER_LOAD_CHUNK, n_time - self.horizon)
            block = ds.isel(time=slice(t0, t1 + self.horizon))

            for local_t in range(t1 - t0):
                global_t = t0 + local_t
                if global_t >= n_samples:
                    break
                x = self._node_features_from_block(block, local_t)
                y = self._node_features_from_block(block, local_t + self.horizon)
                samples.append(Data(x=x, edge_index=edge_index, y=y))

            del block
            gc.collect()

        return _GNNTemporalDataset(samples)

    def get_dataloader(self, years: list[int]) -> DataLoader:
        dataset = self.build(years)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=self.shuffle)

    def build_split(self, split: str) -> _GNNTemporalDataset:
        from config import DATA_SPLITS

        return self.build(DATA_SPLITS[split])
