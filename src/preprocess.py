import os

"""
Legacy Parquet preprocessing (point-wise rows, pressure levels).

For the new modular pipeline (ERA5DataCore + adapters), use:
    python -m src.demo_pipeline
"""

import xarray as xr
from dask.distributed import Client, LocalCluster

from config import (
    DATA_DIR,
    DATA_SPLITS,
    FORECAST_HORIZON_HOURS,
    PRESSURE_LEVELS,
    PRESSURE_PARAMS,
    TARGET_SUFFIX,
    TARGET_VARS,
    ZARR_STORE_NAME,
)


def _load_zarr_dataset() -> xr.Dataset:
    zarr_path = os.path.join(DATA_DIR, ZARR_STORE_NAME)
    if not os.path.exists(zarr_path):
        raise FileNotFoundError(
            f'Zarr store not found at {zarr_path}. Run src.download_gcp.get_era5_data() first.'
        )
    return xr.open_zarr(zarr_path)


def _add_forecast_targets(ds: xr.Dataset) -> xr.Dataset:
    for var in TARGET_VARS:
        if var not in ds:
            raise KeyError(f'Target variable "{var}" missing from dataset.')
        ds[f'{var}{TARGET_SUFFIX}'] = ds[var].shift(time=-FORECAST_HORIZON_HOURS)
    return ds.dropna(dim='time')


def _flatten_pressure_levels(ds: xr.Dataset) -> xr.Dataset:
    flat_vars = {}

    for var in TARGET_VARS:
        flat_vars[var] = ds[var]
        flat_vars[f'{var}{TARGET_SUFFIX}'] = ds[f'{var}{TARGET_SUFFIX}']

    if 'tp' in ds and 'tp' not in TARGET_VARS:
        flat_vars['tp'] = ds['tp']

    for param in PRESSURE_PARAMS:
        for level in PRESSURE_LEVELS:
            col_name = f'{param}_{level}'
            flat_vars[col_name] = ds[param].sel(level=int(level))

    return xr.Dataset(flat_vars)


def run_preprocessing():
    cluster = LocalCluster(n_workers=2, threads_per_worker=2, memory_limit='4GB')
    client = Client(cluster)
    print(f'✅ Dask cluster initialized. Dashboard: {client.dashboard_link}')

    try:
        print('⏳ Loading regional Zarr subset...')
        ds = _load_zarr_dataset()
        ds = ds.chunk({'time': 168, 'latitude': -1, 'longitude': -1})

        print(f'⚙️  Engineering +{FORECAST_HORIZON_HOURS}h targets: {TARGET_VARS}')
        ds = _add_forecast_targets(ds)
        ds = _flatten_pressure_levels(ds)

        print('🔄 Converting to Dask DataFrame...')
        df = ds.to_dask_dataframe()
        df['year'] = df['time'].dt.year

        print('💾 Exporting chronologically split datasets to Parquet...')
        for split_name, years in DATA_SPLITS.items():
            print(f'   -> Processing {split_name} set ({years})...')
            df_split = df[df['year'].isin(years)]
            out_path = os.path.join(DATA_DIR, f'{split_name}.parquet')
            df_split.to_parquet(out_path, engine='pyarrow', write_index=False)
            print(f'   ✅ Saved {split_name}.parquet')

        print('🎉 Preprocessing complete!')
    finally:
        client.close()
        cluster.close()


if __name__ == '__main__':
    run_preprocessing()
