"""Węzłowy LSTM ze współdzielonymi wagami: tylko lokalna historia, zero sąsiadów."""

from __future__ import annotations

import torch
from torch import nn


class NodeLSTM(nn.Module):
    """Przewiduje od razu przyrosty dla wszystkich horyzontów (bez rolloutu)."""

    def __init__(
        self, n_features: int, n_horizons: int, n_vars: int, hidden: int = 128, layers: int = 2,
    ) -> None:
        super().__init__()
        self.out_shape = (n_horizons, n_vars)
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_horizons * n_vars))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, F) -> (B, H, V) w jednostkach typowego przyrostu."""
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).float().reshape(-1, *self.out_shape)
