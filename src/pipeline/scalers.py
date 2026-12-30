"""Z-score scalers for ERA5 variables with persistence to disk."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr


@dataclass
class VariableScaler:
    mean: float
    std: float

    def transform_array(self, values: np.ndarray) -> np.ndarray:
        if self.std == 0:
            return values - self.mean
        return (values - self.mean) / self.std

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        if self.std == 0:
            return values + self.mean
        return values * self.std + self.mean

    def to_dict(self) -> dict[str, float]:
        return {'mean': self.mean, 'std': self.std}

    @classmethod
    def from_dict(cls, payload: dict[str, float]) -> VariableScaler:
        return cls(mean=payload['mean'], std=payload['std'])


class ScalerStore:
    """Per-variable Z-score scalers fitted on training data."""

    def __init__(self) -> None:
        self.scalers: dict[str, VariableScaler] = {}

    def fit_dataset(self, ds: xr.Dataset, variables: list[str]) -> None:
        """Fit using Dask-backed reductions — never loads full time axis at once."""
        for var in variables:
            if var not in ds:
                raise KeyError(f'Variable "{var}" not found in dataset.')

            da = ds[var]
            if hasattr(da.data, 'chunks'):
                mean = float(da.mean(skipna=True).compute())
                std = float(da.std(skipna=True).compute())
            else:
                values = da.values.astype(np.float64)
                mean = float(np.nanmean(values))
                std = float(np.nanstd(values))

            if std == 0 or np.isnan(std):
                std = 1.0
            self.scalers[var] = VariableScaler(mean=mean, std=std)
            print(f'  scaler {var}: mean={mean:.4f}, std={std:.4f}')

    def normalize_lazy(self, ds: xr.Dataset, variables: list[str]) -> xr.Dataset:
        """Return lazily normalized dataset (no full materialization)."""
        normalized = {}
        for var in variables:
            scaler = self.scalers[var]
            normalized[var] = (ds[var] - scaler.mean) / scaler.std
        return xr.Dataset(normalized, coords=ds.coords, attrs=ds.attrs)

    def inverse_transform_array(self, values: np.ndarray, var: str) -> np.ndarray:
        return self.scalers[var].inverse_transform(values)

    def save(self, path: str | Path, *, train_years: list[int] | None = None) -> None:
        payload: dict[str, Any] = {
            var: scaler.to_dict() for var, scaler in self.scalers.items()
        }
        if train_years is not None:
            payload['_meta'] = {'train_years': list(train_years)}
        Path(path).write_text(json.dumps(payload, indent=2), encoding='utf-8')

    def load(self, path: str | Path) -> None:
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
        self.scalers = {
            var: VariableScaler.from_dict(stats)
            for var, stats in payload.items()
            if var != '_meta'
        }

    def fitted_train_years(self, path: str | Path) -> list[int] | None:
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
        meta = payload.get('_meta', {})
        years = meta.get('train_years')
        return list(years) if years is not None else None

    @property
    def is_fitted(self) -> bool:
        return bool(self.scalers)
