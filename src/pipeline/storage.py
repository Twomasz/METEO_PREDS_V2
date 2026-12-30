"""Lokalny magazyn danych: walidacja Zarra, pakowanie do .tar i staging na szybki dysk.

Ten moduł nie zna GCP, więc trening może go bezpiecznie importować.
"""

from __future__ import annotations

import json
import os
import shutil
import tarfile
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import xarray as xr

from config import BOUNDING_BOX, CORE_VARS, STATIC_VARS, DatasetSpec, Environment

GRID_DEG = 0.25


class InvalidStoreError(RuntimeError):
    """Dane na dysku nie odpowiadają temu, o co prosi konfiguracja."""


def expected_times(spec: DatasetSpec, step_hours: int) -> np.ndarray:
    """Dokładna oś czasu, jaką powinien mieć zbiór."""
    parts = [
        pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(days=1),
                      freq=f'{step_hours}h', inclusive='left')
        for start, end in spec.periods
    ]
    return np.concatenate([p.values for p in parts]).astype('datetime64[ns]')


def validate_dataset(
    ds: xr.Dataset,
    spec: DatasetSpec,
    step_hours: int,
    bounding_box: Sequence[float] = BOUNDING_BOX,
) -> None:
    """Sprawdza zmienne, obszar i pełną oś czasu (lata, krok, ciągłość)."""
    missing = [v for v in (*CORE_VARS, *STATIC_VARS) if v not in ds]
    if missing:
        raise InvalidStoreError(f'Brak zmiennych: {missing}.')

    north, west, south, east = bounding_box
    want_lat = np.arange(north, south - GRID_DEG / 2, -GRID_DEG)
    want_lon = np.arange(west, east + GRID_DEG / 2, GRID_DEG)
    for name, want in (('latitude', want_lat), ('longitude', want_lon)):
        have = ds[name].values
        if have.shape != want.shape or not np.allclose(have, want, atol=1e-4):
            raise InvalidStoreError(
                f'Inny obszar: {name} {have[0]}..{have[-1]} ({len(have)} pkt), '
                f'oczekiwano {want[0]}..{want[-1]} ({len(want)} pkt).'
            )

    have_t = ds.time.values.astype('datetime64[ns]')
    want_t = expected_times(spec, step_hours)
    if not np.array_equal(have_t, want_t):
        lost = np.setdiff1d(want_t, have_t)
        raise InvalidStoreError(
            f'Oś czasu nie pasuje do zbioru {spec.name!r} co {step_hours}h: '
            f'jest {len(have_t)} kroków, oczekiwano {len(want_t)}'
            + (f', pierwszy brakujący {str(lost[0])[:16]}' if len(lost) else '')
            + '. Pobierz dane ponownie.'
        )


def write_zarr(ds: xr.Dataset, path: Path) -> None:
    """Zapis przez katalog tymczasowy: przerwany zapis nie zostawia połowicznego Zarra."""
    tmp = path.with_name(path.name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    n_lat, n_lon = ds.sizes['latitude'], ds.sizes['longitude']
    encoding = {v: {'chunks': (min(730, ds.sizes['time']), n_lat, n_lon)} for v in CORE_VARS}
    ds.to_zarr(tmp, mode='w', zarr_format=2, consolidated=True, encoding=encoding)
    shutil.rmtree(path, ignore_errors=True)
    os.replace(tmp, path)


def pack_tar(zarr_path: Path, tar_path: Path) -> None:
    """Pakuje bez kompresji (chunki Zarra są już skompresowane)."""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_name(tar_path.name + '.tmp')
    with tarfile.open(tmp, 'w') as tar:
        tar.add(zarr_path, arcname=zarr_path.name)
    os.replace(tmp, tar_path)


def stage_data_to_local_ssd(env: Environment, spec: DatasetSpec, step_hours: int) -> Path:
    """Zwraca ścieżkę Zarra gotowego do odczytu; w Colabie najpierw rozpakowuje .tar z Drive.

    Znacznik z rozmiarem i datą archiwum sprawia, że nowy .tar jest rozpakowany ponownie.
    """
    zarr_path = env.data_dir / spec.store_name(step_hours)
    if env.data_dir == env.storage_dir:
        if not zarr_path.exists():
            raise FileNotFoundError(
                f'Brak {zarr_path}. Uruchom: python -m scripts.download_local_sample '
                f'--step-hours {step_hours}'
            )
        return zarr_path

    tar_path = env.storage_dir / spec.tar_name(step_hours)
    if not tar_path.exists():
        raise FileNotFoundError(
            f'Brak {tar_path}. Zamontuj Drive i uruchom notebooks/01_download.ipynb.'
        )
    stat = tar_path.stat()
    stamp = {'size': stat.st_size, 'mtime': int(stat.st_mtime)}
    marker = env.data_dir / f'{zarr_path.name}.stamp.json'
    if zarr_path.exists() and marker.exists() and json.loads(marker.read_text()) == stamp:
        return zarr_path

    env.data_dir.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    shutil.rmtree(zarr_path, ignore_errors=True)
    print(f'Rozpakowuję {tar_path} -> {env.data_dir}')
    with tarfile.open(tar_path) as tar:
        tar.extractall(env.data_dir, filter='data')
    marker.write_text(json.dumps(stamp))
    return zarr_path
