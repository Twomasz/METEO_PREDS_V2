"""Wspólny widok danych dla sieci neuronowych: jeden tensor stanów na urządzeniu.

Przy kroku 3h całe 5 lat to ok. 735 MB, więc dane mieszczą się na GPU w całości. Okna są
wycinane indeksowaniem w chwili budowania batcha; nie ma DataLoadera ani kopiowania z RAM.
"""

from __future__ import annotations

import torch

from src.pipeline.core import ERA5DataCore
from src.pipeline.windows import time_features


class TensorAdapter:
    def __init__(self, core: ERA5DataCore, device: torch.device) -> None:
        self.core = core
        self.device = device
        self.states = torch.from_numpy(core.normalized).to(device)             # (T, N, V)
        self.time_feats = torch.from_numpy(time_features(core.times)).to(device)  # (T, 4)
        self.static = torch.from_numpy(core.static_features).to(device)        # (N, 4)
        self.city_nodes = torch.from_numpy(core.city_nodes).to(device)

    def delta_scale(self, hours: int) -> torch.Tensor:
        """(V,): typowy przyrost w `hours` godzin w jednostkach Z-score."""
        scale = self.core.scalers.delta_scale(hours).astype('float32')
        return torch.from_numpy(scale).to(self.device)
