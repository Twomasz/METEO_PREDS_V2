"""Adapter LSTM: historia pojedynczego węzła, bez informacji od sąsiadów."""

from __future__ import annotations

import torch

from config import HISTORY_HOURS, HORIZONS_HOURS, hours_to_steps
from src.pipeline.adapters.base import TensorAdapter
from src.pipeline.core import ERA5DataCore


class LSTMDatasetAdapter(TensorAdapter):
    """Sekwencja obejmuje chwile t-24h..t włącznie, czyli 9 kroków przy 3h i 25 przy 1h."""

    n_features = 16  # stan (4), stan względem chwili t (4), zegar (4), cechy stałe (4)

    def __init__(self, core: ERA5DataCore, device: torch.device) -> None:
        super().__init__(core, device)
        history = hours_to_steps(HISTORY_HOURS, core.step_hours)
        self.offsets = torch.arange(-history, 1, device=device)
        self.horizon_steps = torch.tensor(
            [hours_to_steps(h, core.step_hours) for h in HORIZONS_HOURS], device=device)
        self.step_scale = self.delta_scale(core.step_hours)
        self.horizon_scale = torch.stack([self.delta_scale(h) for h in HORIZONS_HOURS])  # (H, V)

    def inputs(self, starts: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
        """(B * M, L, F) dla B startów i M węzłów."""
        t = starts[:, None] + self.offsets                       # (B, L)
        x = self.states[t[:, :, None], nodes[None, None, :]]     # (B, L, M, V)
        relative = (x - x[:, -1:]) / self.step_scale
        b, length, m, _ = x.shape
        clock = self.time_feats[t][:, :, None, :].expand(b, length, m, -1)
        static = self.static[nodes][None, None].expand(b, length, m, -1)
        feats = torch.cat([x, relative, clock, static], dim=-1)
        return feats.permute(0, 2, 1, 3).reshape(b * m, length, self.n_features)

    def targets(self, starts: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
        """(B * M, H, V): przyrosty podzielone przez typowy przyrost danego horyzontu."""
        t = starts[:, None] + self.horizon_steps
        future = self.states[t[:, :, None], nodes[None, None, :]]        # (B, H, M, V)
        now = self.states[starts[:, None], nodes[None, :]][:, None]      # (B, 1, M, V)
        delta = (future - now) / self.horizon_scale[None, :, None, :]
        return delta.permute(0, 2, 1, 3).reshape(-1, len(self.horizon_steps), delta.shape[-1])
