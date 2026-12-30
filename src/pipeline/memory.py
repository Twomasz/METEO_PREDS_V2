"""Memory-efficient helpers for chunked array materialization."""

from __future__ import annotations

import gc
from typing import Sequence

import numpy as np
import xarray as xr

from config import ADAPTER_LOAD_CHUNK, PIPELINE_DTYPE, USE_CITY_OUTPUTS
from src.pipeline.cities import CityGridPoint, city_column_indices_for_grid


def _dtype_np() -> np.dtype:
    return np.dtype(PIPELINE_DTYPE)


def build_feature_names(
    variables: Sequence[str],
    latitudes: np.ndarray,
    longitudes: np.ndarray,
) -> list[str]:
    names: list[str] = []
    for var in variables:
        for lat in latitudes:
            for lon in longitudes:
                names.append(f'{var}_{float(lat):.2f}_{float(lon):.2f}')
    return names


def flatten_timeseries_chunked(
    ds: xr.Dataset,
    variables: Sequence[str],
    *,
    time_chunk: int = ADAPTER_LOAD_CHUNK,
    dtype: np.dtype | None = None,
) -> tuple[np.ndarray, list[str]]:
    """
    Materialize (time, vars, lat, lon) as (time, features) without loading
    the full time axis at once.
    """
    dtype = dtype or _dtype_np()
    n_time = ds.sizes['time']
    n_lat = ds.sizes['latitude']
    n_lon = ds.sizes['longitude']
    n_grid = n_lat * n_lon
    n_features = len(variables) * n_grid

    feature_names = build_feature_names(variables, ds.latitude.values, ds.longitude.values)
    flat = np.empty((n_time, n_features), dtype=dtype)

    for t0 in range(0, n_time, time_chunk):
        t1 = min(t0 + time_chunk, n_time)
        block_len = t1 - t0
        block = ds.isel(time=slice(t0, t1))

        for i, var in enumerate(variables):
            col0 = i * n_grid
            col1 = col0 + n_grid
            values = block[var].values.astype(dtype, copy=False)
            flat[t0:t1, col0:col1] = values.reshape(block_len, n_grid)

        del block
        gc.collect()

    return flat, feature_names


def select_target_columns(
    flat: np.ndarray,
    variables: list[str],
    feature_names: list[str],
    *,
    target_var: str | None = None,
    city_points: list[CityGridPoint] | None = None,
    n_lat: int | None = None,
    n_lon: int | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Select y columns — full grid or city points only."""
    if USE_CITY_OUTPUTS and city_points is not None and n_lat is not None and n_lon is not None:
        indices, names = city_column_indices_for_grid(
            variables,
            city_points,
            n_lat,
            n_lon,
            target_var=target_var,
        )
        return flat[:, indices], names

    if target_var is None:
        return flat, feature_names

    indices = [
        i for i, name in enumerate(feature_names)
        if name.startswith(f'{target_var}_')
    ]
    if not indices:
        raise ValueError(f'No features found for target variable "{target_var}".')
    selected_names = [feature_names[i] for i in indices]
    return flat[:, indices], selected_names


def free_arrays(*arrays: object) -> None:
    """Drop references and encourage garbage collection."""
    del arrays
    gc.collect()
