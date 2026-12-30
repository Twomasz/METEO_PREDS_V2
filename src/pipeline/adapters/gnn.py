"""Adapter GNN: pełna siatka, wejście (X_{t-1}, X_t), cele X_{t+1}..X_{t+K}."""

from __future__ import annotations

import torch

from config import GNNConfig
from src.pipeline.adapters.base import TensorAdapter
from src.pipeline.core import ERA5DataCore
from src.pipeline.graph import build_grid_graph


class GNNDatasetAdapter(TensorAdapter):
    def __init__(self, core: ERA5DataCore, cfg: GNNConfig, device: torch.device) -> None:
        super().__init__(core, device)
        edge_index, edge_attr = build_grid_graph(
            core.latitudes, core.longitudes, cfg.graph_mode, cfg.radius_km, cfg.long_stride,
        )
        self.edge_index = torch.from_numpy(edge_index).to(device)
        self.edge_attr = torch.from_numpy(edge_attr).to(device)

    def inputs(self, starts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Dwa ostatnie stany, każdy (B, N, V)."""
        return self.states[starts - 1], self.states[starts]

    def target(self, starts: torch.Tensor, step: int) -> torch.Tensor:
        return self.states[starts + step]

    def clock(self, starts: torch.Tensor, step: int = 0) -> torch.Tensor:
        """Cechy zegarowe chwili t+step; znane z góry, więc wolno ich użyć w rolloucie."""
        return self.time_feats[starts + step]
