"""Pobieranie ERA5 z WeatherBench2 (GCP). Jedyny moduł, który łączy się z chmurą.

Każdy miesiąc trafia do osobnego pliku `.npz` w trwałym magazynie (na Colabie: Drive),
zapisywanego atomowo. Zerwana sesja kosztuje więc najwyżej jeden miesiąc, a wznowienie
pomija gotowe pliki i nie może zduplikować danych. Na końcu części są składane w jeden
Zarr, dopasowywane są scalery i powstaje archiwum `.tar`.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import xarray as xr

from config import (
    BOUNDING_BOX,
    CORE_VARS,
    DOWNLOAD_CONCURRENCY,
    ERA5_LONG_NAMES,
    ERA5_STATIC_LONG_NAMES,
    GCP_ZARR_URL,
    GCS_STORAGE_OPTIONS,
    DatasetSpec,
    Environment,
)
from src.pipeline.core import ERA5DataCore
from src.pipeline.storage import (
    InvalidStoreError,
    expected_times,
    pack_tar,
    validate_dataset,
    write_zarr,
)

GRAVITY = 9.80665
MAX_ATTEMPTS = 4


def month_chunks(spec: DatasetSpec) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Dzieli okresy zbioru na kawałki nie dłuższe niż miesiąc kalendarzowy."""
    chunks = []
    for start, end in spec.periods:
        cur, last = pd.Timestamp(start), pd.Timestamp(end)
        while cur <= last:
            stop = min(cur + pd.offsets.MonthEnd(0), last)
            chunks.append((cur, stop))
            cur = stop + pd.Timedelta(days=1)
    return chunks


def open_source(url: str = GCP_ZARR_URL) -> xr.Dataset:
    import zarr

    zarr.config.set({'async.concurrency': DOWNLOAD_CONCURRENCY})
    # chunks=None: bez Daska. Zarr sam pobiera obiekty równolegle, a w pamięci jest
    # tylko wycinek regionalny i kilkadziesiąt aktualnie dekodowanych globów.
    return xr.open_zarr(
        url, storage_options=dict(GCS_STORAGE_OPTIONS), consolidated=True, chunks=None,
    )


def _region(ds: xr.Dataset, bounding_box: Sequence[float]) -> xr.Dataset:
    north, west, south, east = bounding_box
    descending = bool(ds.latitude[0] > ds.latitude[-1])
    lat = slice(north, south) if descending else slice(south, north)
    out = ds.sel(latitude=lat, longitude=slice(west, east))
    return out if descending else out.isel(latitude=slice(None, None, -1))


def _save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def _with_retry(fn, label: str):
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return fn()
        except Exception as exc:  # błędy sieci mają wiele typów (aiohttp, gcsfs, OSError)
            if attempt == MAX_ATTEMPTS:
                raise
            wait = 5 * 2 ** (attempt - 1)
            print(f'  {label}: {type(exc).__name__}: {exc} — ponawiam za {wait}s', flush=True)
            time.sleep(wait)


def _prepare_parts_dir(parts_dir: Path, manifest: dict, force: bool) -> None:
    manifest_path = parts_dir / 'manifest.json'
    if force:
        shutil.rmtree(parts_dir, ignore_errors=True)
    if manifest_path.exists():
        found = json.loads(manifest_path.read_text())
        if found != manifest:
            raise InvalidStoreError(
                f'{parts_dir} zawiera części z innymi ustawieniami: {found}. '
                'Użyj --force, aby pobrać od nowa.'
            )
        return
    parts_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2))


def download_parts(
    spec: DatasetSpec, step_hours: int, parts_dir: Path, *, force: bool = False,
) -> list[Path]:
    """Pobiera brakujące części i zwraca pełną, chronologiczną listę plików."""
    manifest = {
        'source': GCP_ZARR_URL,
        'step_hours': step_hours,
        'variables': list(CORE_VARS),
        'bounding_box': list(BOUNDING_BOX),
    }
    _prepare_parts_dir(parts_dir, manifest, force)

    chunks = month_chunks(spec)
    paths = [parts_dir / f'{a:%Y%m%d}_{b:%Y%m%d}.npz' for a, b in chunks]
    static_path = parts_dir / 'static.npz'
    todo = [i for i, p in enumerate(paths) if not p.exists()]
    print(f'Części: {len(paths)}, do pobrania: {len(todo)} -> {parts_dir}', flush=True)
    if not todo and static_path.exists():
        return paths

    source = _region(open_source(), BOUNDING_BOX)
    if not static_path.exists():
        def fetch_static():
            out = {k: source[v].values.astype('float32')
                   for k, v in ERA5_STATIC_LONG_NAMES.items()}
            out['orography'] = out['orography'] / np.float32(GRAVITY)
            return out
        _save_npz(static_path, {
            **_with_retry(fetch_static, 'pola stałe'),
            'latitude': source.latitude.values.astype('float64'),
            'longitude': source.longitude.values.astype('float64'),
        })

    t0 = time.perf_counter()
    for done, i in enumerate(todo, start=1):
        start, end = chunks[i]
        block = source.sel(time=slice(start, end + pd.Timedelta(hours=23)))
        block = block.isel(time=np.flatnonzero(block.time.dt.hour.values % step_hours == 0))
        want = (end - start).days * (24 // step_hours) + 24 // step_hours
        if block.sizes['time'] != want:
            raise InvalidStoreError(
                f'Źródło ma {block.sizes["time"]} z {want} kroków dla {start:%Y-%m-%d}.'
            )
        arrays = {'time': block.time.values.astype('datetime64[ns]')}
        for var in CORE_VARS:
            values = _with_retry(
                lambda v=var: block[ERA5_LONG_NAMES[v]].values.astype('float32'),
                f'{start:%Y-%m} {var}',
            )
            if not np.isfinite(values).all():
                raise InvalidStoreError(f'Braki danych w {var}, {start:%Y-%m}.')
            arrays[var] = values
        _save_npz(paths[i], arrays)
        elapsed = time.perf_counter() - t0
        print(
            f'[{done}/{len(todo)}] {start:%Y-%m-%d}..{end:%Y-%m-%d} | {want} kroków | '
            f'minęło {elapsed / 60:.1f} min, zostało ~'
            f'{elapsed / done * (len(todo) - done) / 60:.1f} min',
            flush=True,
        )
    return paths


def assemble_dataset(
    paths: Sequence[Path], static_path: Path, spec: DatasetSpec, step_hours: int,
) -> xr.Dataset:
    """Składa części w jeden zbiór i sprawdza jego kompletność."""
    static = np.load(static_path)
    times = expected_times(spec, step_hours)
    shape = (len(times), len(static['latitude']), len(static['longitude']))
    data = {v: np.empty(shape, dtype='float32') for v in CORE_VARS}
    time_axis = np.empty(len(times), dtype='datetime64[ns]')
    pos = 0
    for path in paths:
        with np.load(path) as part:
            n = len(part['time'])
            time_axis[pos:pos + n] = part['time']
            for var in CORE_VARS:
                data[var][pos:pos + n] = part[var]
        pos += n
    if pos != len(times):
        raise InvalidStoreError(f'Części mają {pos} kroków, oczekiwano {len(times)}.')

    dims = ('time', 'latitude', 'longitude')
    ds = xr.Dataset(
        {
            **{v: (dims, data[v]) for v in CORE_VARS},
            **{v: (dims[1:], static[v]) for v in ERA5_STATIC_LONG_NAMES},
        },
        coords={'time': time_axis, 'latitude': static['latitude'],
                'longitude': static['longitude']},
        attrs={'dataset': spec.name, 'step_hours': step_hours, 'source': GCP_ZARR_URL},
    )
    validate_dataset(ds, spec, step_hours)
    return ds


def build_dataset(
    env: Environment, spec: DatasetSpec, step_hours: int, *, force: bool = False,
) -> Path:
    """Pełna ścieżka: części -> Zarr na szybkim dysku -> scalery -> .tar w magazynie."""
    env.storage_dir.mkdir(parents=True, exist_ok=True)
    env.data_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = env.storage_dir / f'parts_{spec.name}_{step_hours}h'
    zarr_path = env.data_dir / spec.store_name(step_hours)

    paths = download_parts(spec, step_hours, parts_dir, force=force)
    ds = assemble_dataset(paths, parts_dir / 'static.npz', spec, step_hours)
    write_zarr(ds, zarr_path)
    del ds

    core = ERA5DataCore(zarr_path, spec, step_hours)
    core.fit_scalers()
    core.scalers.save(env.storage_dir / spec.scaler_name(step_hours))

    if env.data_dir != env.storage_dir:
        tar_path = env.storage_dir / spec.tar_name(step_hours)
        print(f'Pakuję {tar_path}', flush=True)
        pack_tar(zarr_path, tar_path)
        zarr_out = tar_path
    else:
        zarr_out = zarr_path
    print(f'Gotowe: {zarr_out}. Katalog {parts_dir} można teraz usunąć.')
    return zarr_out
