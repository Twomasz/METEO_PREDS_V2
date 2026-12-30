"""Małe dane syntetyczne na pełnej siatce; żaden test nie łączy się z siecią."""

import numpy as np
import pytest
import xarray as xr

from config import BOUNDING_BOX, CORE_VARS, DatasetSpec
from src.pipeline.core import ERA5DataCore
from src.pipeline.storage import expected_times, write_zarr

SPEC = DatasetSpec(
    name='synthetic',
    periods=(('2020-06-01', '2020-06-05'), ('2021-06-01', '2021-06-05'),
             ('2022-06-01', '2022-06-05')),
    splits={'train': (2020,), 'val': (2021,), 'test': (2022,)},
)
LEVEL = {'t2m': (285.0, 6.0), 'msl': (101325.0, 800.0), 'u10': (1.0, 3.0), 'v10': (0.0, 3.0)}


def make_dataset(step_hours: int, spec: DatasetSpec = SPEC) -> xr.Dataset:
    """Gładkie, przesuwające się fale z cyklem dobowym i odrobiną szumu."""
    rng = np.random.default_rng(0)
    north, west, south, east = BOUNDING_BOX
    lat = np.arange(north, south - 0.1, -0.25)
    lon = np.arange(west, east + 0.1, 0.25)
    times = expected_times(spec, step_hours)
    hours = (times - times[0]) / np.timedelta64(1, 'h')
    grid_lat, grid_lon = np.meshgrid(lat, lon, indexing='ij')
    data = {}
    for i, var in enumerate(CORE_VARS):
        mean, amp = LEVEL[var]
        wave = np.sin(grid_lon / 3 + grid_lat / 5 + i - hours[:, None, None] / 9)
        daily = np.sin(2 * np.pi * hours / 24)[:, None, None]
        noise = rng.normal(0, 0.05, size=(len(times), *grid_lat.shape))
        data[var] = (('time', 'latitude', 'longitude'),
                     (mean + amp * (wave + 0.5 * daily + noise)).astype('float32'))
    dims = ('latitude', 'longitude')
    data['lsm'] = (dims, (grid_lat < 54.5).astype('float32'))
    data['orography'] = (dims, (1000 * np.exp(-((grid_lat - 49) ** 2))).astype('float32'))
    return xr.Dataset(data, coords={'time': times, 'latitude': lat, 'longitude': lon})


@pytest.fixture(scope='session', params=[3, 1], ids=['krok3h', 'krok1h'])
def core(request, tmp_path_factory) -> ERA5DataCore:
    path = tmp_path_factory.mktemp('zarr') / f's{request.param}.zarr'
    write_zarr(make_dataset(request.param), path)
    return ERA5DataCore(path, SPEC, request.param)
