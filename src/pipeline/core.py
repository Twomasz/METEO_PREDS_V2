"""ERA5DataCore: jeden ciągły tensor stanów (T, N, V), skalery i punkty miast."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np
import xarray as xr

from config import (
    BOUNDING_BOX,
    CORE_VARS,
    HORIZONS_HOURS,
    STATIC_VARS,
    STEP_HOURS,
    TARGET_CITIES,
    DatasetSpec,
    Environment,
    hours_to_steps,
)
from src.pipeline.cities import CityGridPoint, resolve_city_grid_points
from src.pipeline.scalers import ScalerStore
from src.pipeline.storage import stage_data_to_local_ssd, validate_dataset


class ERA5DataCore:
    """Wspólne źródło danych dla wszystkich modeli. Czyta wyłącznie z dysku.

    Węzły są spłaszczone wierszami: `node = lat_idx * n_lon + lon_idx`.
    """

    def __init__(
        self,
        zarr_path: Path,
        spec: DatasetSpec,
        step_hours: int = STEP_HOURS,
        bounding_box=BOUNDING_BOX,
    ) -> None:
        self.spec = spec
        self.step_hours = step_hours
        self.variables = tuple(CORE_VARS)
        with xr.open_zarr(zarr_path, chunks=None) as ds:
            validate_dataset(ds, spec, step_hours, bounding_box)
            self.times = ds.time.values.astype('datetime64[ns]')
            self.latitudes = ds.latitude.values.astype('float64')
            self.longitudes = ds.longitude.values.astype('float64')
            n = len(self.latitudes) * len(self.longitudes)
            self.states = np.empty((len(self.times), n, len(self.variables)), dtype='float32')
            for i, var in enumerate(self.variables):
                self.states[..., i] = ds[var].values.reshape(len(self.times), n)
            self.static_fields = {v: ds[v].values.reshape(n) for v in STATIC_VARS}
        self._scalers: ScalerStore | None = None

    @classmethod
    def from_environment(
        cls, env: Environment, spec: DatasetSpec, step_hours: int = STEP_HOURS,
    ) -> ERA5DataCore:
        """Przygotowuje dane (staging w Colabie) i wczytuje zapisane skalery."""
        core = cls(stage_data_to_local_ssd(env, spec, step_hours), spec, step_hours)
        path = env.storage_dir / spec.scaler_name(step_hours)
        if path.exists():
            scalers = ScalerStore.load(path)
            if (scalers.train_years == tuple(spec.splits['train'])
                    and scalers.step_hours == step_hours
                    and scalers.variables == core.variables
                    and set(scalers.delta_std) == set(core.delta_hours)):
                core._scalers = scalers
        if core._scalers is None:
            core.fit_scalers()
            core.scalers.save(path)
        return core

    # --- skalery ---
    @property
    def delta_hours(self) -> tuple[int, ...]:
        return tuple(sorted({self.step_hours, *HORIZONS_HOURS}))

    def fit_scalers(self) -> ScalerStore:
        years = tuple(self.spec.splits['train'])
        for hours in self.delta_hours:
            hours_to_steps(hours, self.step_hours)
        self._scalers = ScalerStore.fit(
            self.states, self.times, np.isin(self.years, years), self.variables,
            years, self.step_hours, self.delta_hours,
        )
        return self._scalers

    @property
    def scalers(self) -> ScalerStore:
        if self._scalers is None:
            self.fit_scalers()
        return self._scalers

    @cached_property
    def normalized(self) -> np.ndarray:
        """Stany Z-score (T, N, V) w float32, liczone blokami."""
        out = np.empty_like(self.states)
        for t0 in range(0, len(out), 512):
            out[t0:t0 + 512] = self.scalers.transform(self.states[t0:t0 + 512])
        return out

    # --- czas i geometria ---
    @cached_property
    def years(self) -> np.ndarray:
        return self.times.astype('datetime64[Y]').astype(int) + 1970

    @property
    def num_grid_points(self) -> int:
        return self.states.shape[1]

    @cached_property
    def node_coords(self) -> np.ndarray:
        """(N, 2): szerokość i długość geograficzna każdego węzła."""
        lat, lon = np.meshgrid(self.latitudes, self.longitudes, indexing='ij')
        return np.stack([lat.ravel(), lon.ravel()], axis=1)

    @cached_property
    def static_features(self) -> np.ndarray:
        """(N, 4): lat, lon, maska lądu, wysokość; wszystko w skali ok. [-1, 1]."""
        def unit(x):
            half = (x.max() - x.min()) / 2
            return (x - (x.max() + x.min()) / 2) / (half if half > 0 else 1.0)
        lat, lon = self.node_coords.T
        return np.stack([
            unit(lat), unit(lon),
            self.static_fields['lsm'] * 2 - 1,
            self.static_fields['orography'] / 1000.0,
        ], axis=1).astype('float32')

    @cached_property
    def city_points(self) -> list[CityGridPoint]:
        return resolve_city_grid_points(self.latitudes, self.longitudes, TARGET_CITIES)

    @cached_property
    def city_nodes(self) -> np.ndarray:
        """Indeksy węzłów 5 miast — jedyne miejsce, na którym oceniamy modele."""
        return np.array([p.flat_index_for(len(self.longitudes)) for p in self.city_points])
