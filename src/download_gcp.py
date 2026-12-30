"""Backward-compatible wrapper around ERA5DataCore."""

from src.pipeline.core import ERA5DataCore

_core = ERA5DataCore()


def get_era5_data():
    """
    Load the 4-variable ERA5 core subset from local Zarr cache.
    Downloads from GCP on first run.
    """
    try:
        return _core.load()
    except FileNotFoundError:
        return _core.download_and_cache()


if __name__ == '__main__':
    dataset = get_era5_data()
    print('\n--- Dataset Summary ---')
    print(dataset)
