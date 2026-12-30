"""XGBoost tabular adapter — one row per timestep, flattened spatial grid."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from config import USE_CITY_OUTPUTS
from src.pipeline.adapters.base import BaseDatasetAdapter
from src.pipeline.cities import city_column_indices_for_grid
from src.pipeline.core import ERA5DataCore
from src.pipeline.memory import flatten_timeseries_chunked, free_arrays, select_target_columns


class XGBoostDatasetAdapter(BaseDatasetAdapter):
    """
    Flatten (time, lat, lon, vars) into 2D tabular arrays.

    Row = timestep T.
    Columns = all variable-grid combinations, e.g. t2m_52.00_15.00.
    Target = flattened vector at T + horizon.

    When USE_CITY_OUTPUTS=True (config), y uses only nearest grid cells
    for TARGET_CITIES (e.g. 5 cities × 1 variable), while X keeps the full grid.
    """

    def __init__(
        self,
        core: ERA5DataCore,
        target_var: str | None = None,
        horizon: int = 1,
    ) -> None:
        super().__init__(core)
        self.target_var = target_var
        self.horizon = horizon

    def build(self, years: list[int]) -> tuple[np.ndarray, np.ndarray, list[str]]:
        ds = self.core.select_years(years, normalized=True)
        flat, feature_names = flatten_timeseries_chunked(ds, self.core.variables)

        if flat.shape[0] <= self.horizon:
            raise ValueError('Not enough timesteps to build targets for given horizon.')

        x = flat[:-self.horizon]
        y, y_names = select_target_columns(
            flat[self.horizon:],
            list(self.core.variables),
            feature_names,
            target_var=self.target_var,
            city_points=self.core.city_points if USE_CITY_OUTPUTS else None,
            n_lat=ds.sizes['latitude'],
            n_lon=ds.sizes['longitude'],
        )
        free_arrays(flat)
        return x, y, feature_names

    def to_dataframe(self, years: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
        x, y, feature_names = self.build(years)
        x_df = pd.DataFrame(x, columns=feature_names)
        if USE_CITY_OUTPUTS:
            _, y_names = city_column_indices_for_grid(
                list(self.core.variables),
                self.core.city_points,
                len(self.core.latitudes),
                len(self.core.longitudes),
                target_var=self.target_var,
            )
        elif self.target_var is None:
            y_names = feature_names
        else:
            y_names = [
                name for name in feature_names
                if name.startswith(f'{self.target_var}_')
            ]
        y_df = pd.DataFrame(y, columns=y_names)
        return x_df, y_df

    def build_split(
        self,
        split: Literal['train', 'val', 'test'],
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        from config import DATA_SPLITS

        return self.build(DATA_SPLITS[split])
