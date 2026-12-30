"""Core ERA5 data pipeline: download, cache, normalize."""

from __future__ import annotations

import gc
import os
import shutil
from typing import Sequence

import numpy as np
import xarray as xr

from config import (
    BOUNDING_BOX,
    CORE_ERA5_LONG_NAMES,
    CORE_VARS,
    CORE_ZARR_STORE_NAME,
    DATA_DIR,
    DOWNLOAD_TEMPORAL_STRIDE,
    GCP_ZARR_URL,
    SCALER_FILE_NAME,
    TARGET_CITIES,
    TEMPORAL_STRIDE,
    TRAIN_YEARS,
    USE_CITY_OUTPUTS,
    VAR_ALIASES,
    YEARS,
)
from src.pipeline.cities import CityGridPoint, resolve_city_grid_points
from src.pipeline.download import cache_is_valid, download_era5_subset, read_cache_stride
from src.pipeline.scalers import ScalerStore


class ERA5DataCore:
    """
    Central data core for spatio-temporal ERA5 workflows.

    Download: month-by-month stream via pipeline/download.py (no .load(), gcsfs cache off).
    """

    def __init__(
        self,
        data_dir: str = DATA_DIR,
        zarr_name: str = CORE_ZARR_STORE_NAME,
        variables: Sequence[str] | None = None,
        years: Sequence[str] | None = None,
        bounding_box: Sequence[float] | None = None,
        gcp_url: str = GCP_ZARR_URL,
        temporal_stride: int = TEMPORAL_STRIDE,
    ) -> None:
        self.data_dir = data_dir
        self.zarr_name = zarr_name
        self.variables = list(variables or CORE_VARS)
        self.years = list(years or YEARS)
        self.bounding_box = list(bounding_box or BOUNDING_BOX)
        self.gcp_url = gcp_url
        self.temporal_stride = max(1, temporal_stride)
        self.scalers = ScalerStore()
        self._dataset: xr.Dataset | None = None
        self._cache_stride: int = 1
        self._city_points: list[CityGridPoint] | None = None

    @property
    def zarr_path(self) -> str:
        return os.path.join(self.data_dir, self.zarr_name)

    @property
    def scaler_path(self) -> str:
        return os.path.join(self.data_dir, SCALER_FILE_NAME)

    def _long_names(self) -> list[str]:
        short_to_long = {short: long for long, short in VAR_ALIASES.items()}
        return [short_to_long[var] for var in self.variables]

    def _open_local_zarr(self) -> xr.Dataset:
        self._cache_stride = read_cache_stride(self.zarr_path)
        # Use on-disk time chunks; only materialize full lat/lon per time slice.
        # Forcing time=168 misaligns with month-sized chunks written at download.
        return xr.open_zarr(
            self.zarr_path,
            chunks={'latitude': -1, 'longitude': -1},
        )

    def _cache_is_valid(self) -> bool:
        return cache_is_valid(self.zarr_path, self.variables)

    def _ensure_scalers(self) -> None:
        if self.scalers.is_fitted:
            return
        if os.path.exists(self.scaler_path):
            self.load_scalers()
        else:
            self.fit_scalers()

    def download_and_cache(self, force: bool = False) -> xr.Dataset:
        """
        Download regional subset from GCP to local Zarr (low-memory path).

        Runs month-by-month streaming (see pipeline/download.py).
        Logs active GCP URL and supports WEATHERBENCH2_ZARR_URL A/B test via config.
        """
        os.makedirs(self.data_dir, exist_ok=True)

        if not force and self._cache_is_valid():
            return self.load()

        if force and os.path.exists(self.zarr_path):
            shutil.rmtree(self.zarr_path)

        download_era5_subset(
            zarr_path=self.zarr_path,
            variables=self.variables,
            long_names=self._long_names(),
            years=self.years,
            bounding_box=self.bounding_box,
            gcp_url=self.gcp_url,
            temporal_stride=DOWNLOAD_TEMPORAL_STRIDE,
            resume=not force,
        )

        self._dataset = self._open_local_zarr()
        gc.collect()
        return self._dataset

    def load(self) -> xr.Dataset:
        if not os.path.exists(self.zarr_path):
            raise FileNotFoundError(
                f'Local cache not found at {self.zarr_path}. '
                'Run download_and_cache() first (see notebooks/01_download.ipynb).'
            )
        self._dataset = self._open_local_zarr()
        return self._dataset

    def fit_scalers(self, train_years: Sequence[int] | None = None) -> ScalerStore:
        ds = self._dataset if self._dataset is not None else self.load()
        years = list(train_years or TRAIN_YEARS)
        ds_train = ds.sel(time=ds.time.dt.year.isin(years))

        print(f'Fitting scalers on years {years} (cache stride={self._cache_stride})...')
        self.scalers.fit_dataset(ds_train, self.variables)
        self.scalers.save(self.scaler_path, train_years=years)
        print(f'Scalers saved to {self.scaler_path}')
        return self.scalers

    def ensure_scalers_for_training(self, train_years: Sequence[int] | None = None) -> ScalerStore:
        """Load scalers or refit when missing / train split changed."""
        years = list(train_years or TRAIN_YEARS)
        if os.path.exists(self.scaler_path):
            fitted = self.scalers.fitted_train_years(self.scaler_path)
            if fitted is not None and fitted != years:
                print(
                    f'Scaler train years {fitted} != config {years} — refitting scalers.'
                )
                return self.fit_scalers(train_years=years)
            self.load_scalers()
            return self.scalers
        return self.fit_scalers(train_years=years)

    def load_scalers(self) -> ScalerStore:
        if not os.path.exists(self.scaler_path):
            raise FileNotFoundError(
                f'Scaler file not found at {self.scaler_path}. Call fit_scalers() first.'
            )
        self.scalers.load(self.scaler_path)
        return self.scalers

    def normalize(self, ds: xr.Dataset | None = None) -> xr.Dataset:
        self._ensure_scalers()
        source = ds if ds is not None else (self._dataset if self._dataset is not None else self.load())
        return self.scalers.normalize_lazy(source, self.variables)

    def get_normalized(self) -> xr.Dataset:
        return self.normalize()

    def inverse_transform(self, values: np.ndarray, var: str) -> np.ndarray:
        self._ensure_scalers()
        return self.scalers.inverse_transform_array(values, var)

    def select_years(
        self,
        years: Sequence[int],
        normalized: bool = True,
        temporal_stride: int | None = None,
    ) -> xr.Dataset:
        ds = self._dataset if self._dataset is not None else self.load()
        ds = ds.sel(time=ds.time.dt.year.isin(list(years)))

        # Stride already applied at download — do not subsample twice.
        stride = self.temporal_stride if temporal_stride is None else temporal_stride
        if stride > 1 and self._cache_stride == 1:
            ds = ds.isel(time=slice(None, None, stride))

        if normalized:
            self._ensure_scalers()
            ds = self.scalers.normalize_lazy(ds, self.variables)
        return ds

    @property
    def latitudes(self) -> np.ndarray:
        ds = self._dataset if self._dataset is not None else self.load()
        return ds.latitude.values

    @property
    def longitudes(self) -> np.ndarray:
        ds = self._dataset if self._dataset is not None else self.load()
        return ds.longitude.values

    @property
    def num_grid_points(self) -> int:
        return len(self.latitudes) * len(self.longitudes)

    @property
    def city_points(self) -> list[CityGridPoint]:
        if self._city_points is None:
            ds = self._dataset if self._dataset is not None else self.load()
            self._city_points = resolve_city_grid_points(
                ds.latitude.values,
                ds.longitude.values,
                TARGET_CITIES,
            )
        return self._city_points

    def log_city_grid_mapping(self) -> None:
        for pt in self.city_points:
            print(
                f'  {pt.name}: target=({pt.target_lat:.2f}, {pt.target_lon:.2f}) '
                f'→ grid=({pt.grid_lat:.2f}, {pt.grid_lon:.2f}) '
                f'[lat_idx={pt.lat_idx}, lon_idx={pt.lon_idx}]'
            )
