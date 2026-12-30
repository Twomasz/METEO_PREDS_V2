"""Adapter XGBoost: wiersz = jeden start, kolumny = pełne pole z chwili t i historia miast."""

from __future__ import annotations

import numpy as np

from config import XGB_LAG_HOURS, hours_to_steps
from src.pipeline.core import ERA5DataCore
from src.pipeline.windows import time_features


class XGBoostDatasetAdapter:
    def __init__(self, core: ERA5DataCore) -> None:
        self.core = core

    def features(self, starts: np.ndarray) -> np.ndarray:
        """(S, N*V + 4 + lagi*miasta*V). Macierz nie zależy od celu, więc budujemy ją raz."""
        core, n = self.core, len(starts)
        grid = core.num_grid_points * len(core.variables)
        n_city = len(core.city_nodes) * len(core.variables)
        x = np.empty((n, grid + 4 + n_city * len(XGB_LAG_HOURS)), dtype='float32')
        for i, t in enumerate(starts):
            x[i, :grid] = core.normalized[t].T.ravel()  # kolejność: zmienna, potem węzeł
        x[:, grid:grid + 4] = time_features(core.times[starts])
        now = core.normalized[starts][:, core.city_nodes]
        col = grid + 4
        for lag in XGB_LAG_HOURS:
            past = core.normalized[starts - hours_to_steps(lag, core.step_hours)]
            x[:, col:col + n_city] = (now - past[:, core.city_nodes]).reshape(n, n_city)
            col += n_city
        return x

    def feature_names(self) -> list[str]:
        core = self.core
        names = [f'{v}_{lat:.2f}_{lon:.2f}'
                 for v in core.variables for lat, lon in core.node_coords]
        names += ['hour_sin', 'hour_cos', 'year_sin', 'year_cos']
        names += [f'd{lag}h_{p.key}_{v}'
                  for lag in XGB_LAG_HOURS for p in core.city_points for v in core.variables]
        return names

    def target(self, starts: np.ndarray, var: str, horizon_hours: int) -> np.ndarray:
        """(S, miasta): przyrost podzielony przez typowy przyrost tego horyzontu."""
        core = self.core
        v = core.variables.index(var)
        k = hours_to_steps(horizon_hours, core.step_hours)
        nodes = core.city_nodes
        delta = core.states[starts + k][:, nodes, v] - core.states[starts][:, nodes, v]
        return (delta / core.scalers.delta_std[horizon_hours][v]).astype('float32')
