"""
Low-memory GCP → local Zarr download for Colab.

OOM root cause on ARCO-ERA5 Zarr-V3:
  gcsfs listings_cache tries to index millions of bucket objects → RAM explosion.

Fixes:
  - storage_options: skip_instance_cache + use_listings_cache=False
  - WeatherBench2 (V2): consolidated=True (~3s metadata)
  - ARCO-ERA5 (V3): consolidated=False, no listings cache
  - Month-by-month to_zarr streaming (never .load())
  - Dask threads capped at 2 workers
"""

from __future__ import annotations

import gc
import json
import logging
import os
import shutil
import threading
import time
from calendar import monthrange
from typing import Any, Sequence

import dask
import xarray as xr

from config import (
    BOUNDING_BOX,
    DATA_DIR,
    DOWNLOAD_BOUNDING_BOX,
    DOWNLOAD_DASK_NUM_WORKERS,
    DOWNLOAD_DASK_SCHEDULER,
    DOWNLOAD_LOG_TO_FILE,
    DOWNLOAD_TEMPORAL_STRIDE,
    GCS_STORAGE_OPTIONS,
    GCP_ZARR_URL,
    PIPELINE_DTYPE,
    VAR_ALIASES,
    WEATHERBENCH2_ZARR_URL,
    YEARS,
)

LOG = logging.getLogger('masters.download')
LOG.propagate = False


class _FlushingStreamHandler(logging.StreamHandler):
    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


def _setup_download_logger(log_to_file: bool = DOWNLOAD_LOG_TO_FILE) -> None:
    if LOG.handlers:
        return

    LOG.setLevel(logging.INFO)
    fmt = logging.Formatter(
        '%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%H:%M:%S',
    )

    console = _FlushingStreamHandler()
    console.setFormatter(fmt)
    LOG.addHandler(console)

    if log_to_file:
        os.makedirs(DATA_DIR, exist_ok=True)
        log_path = os.path.join(DATA_DIR, 'download.log')
        file_handler = logging.FileHandler(log_path, mode='a', encoding='utf-8')
        file_handler.setFormatter(fmt)
        LOG.addHandler(file_handler)
        LOG.info('Log file: %s', log_path)


def _process_rss_mb() -> float | None:
    try:
        with open('/proc/self/status', encoding='utf-8') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def _estimate_mb(n_time: int, n_lat: int, n_lon: int, n_vars: int) -> float:
    return n_time * n_lat * n_lon * n_vars * 4 / (1024 ** 2)


def _progress_path(zarr_path: str) -> str:
    return f'{zarr_path}.download_progress.json'


def _load_download_progress(zarr_path: str) -> dict[str, Any] | None:
    path = _progress_path(zarr_path)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        LOG.warning('Could not read download progress %s: %s', path, exc)
        return None


def _save_download_progress(zarr_path: str, progress: dict[str, Any]) -> None:
    path = _progress_path(zarr_path)
    tmp_path = f'{path}.tmp'
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(progress, f, indent=2)
        f.write('\n')
    os.replace(tmp_path, path)


def _remove_download_progress(zarr_path: str) -> None:
    path = _progress_path(zarr_path)
    if os.path.isfile(path):
        os.remove(path)


def _progress_matches_request(
    progress: dict[str, Any],
    *,
    gcp_url: str,
    temporal_stride: int,
    variables: Sequence[str],
) -> bool:
    return (
        progress.get('source_gcp_url') == gcp_url
        and progress.get('temporal_stride') == temporal_stride
        and list(progress.get('variables', [])) == list(variables)
    )


def _infer_completed_months_from_zarr(zarr_path: str) -> set[str]:
    """Bootstrap resume state for partial caches created before progress tracking."""
    ds = xr.open_zarr(zarr_path)
    try:
        if ds.sizes.get('time', 0) == 0:
            return set()
        months: set[str] = set()
        for t in ds.time.values:
            month_key = str(t)[:7]
            if len(month_key) == 7 and month_key[4] == '-':
                months.add(month_key)
        return months
    finally:
        ds.close()


def _init_download_progress(
    zarr_path: str,
    *,
    gcp_url: str,
    temporal_stride: int,
    variables: Sequence[str],
    completed_months: set[str] | None = None,
) -> dict[str, Any]:
    return {
        'source_gcp_url': gcp_url,
        'temporal_stride': temporal_stride,
        'variables': list(variables),
        'completed_months': sorted(completed_months or []),
        'download_complete': False,
    }


def _mark_download_complete(zarr_path: str, progress: dict[str, Any]) -> None:
    progress['download_complete'] = True
    _save_download_progress(zarr_path, progress)
    try:
        import zarr
        root = zarr.open_group(zarr_path, mode='a')
        root.attrs['download_complete'] = True
    except Exception as exc:
        LOG.warning('Could not set download_complete on Zarr attrs: %s', exc)


def _resolve_bbox(bounding_box: Sequence[float] | None) -> list[float]:
    if bounding_box is not None:
        return list(bounding_box)
    if DOWNLOAD_BOUNDING_BOX is not None:
        return list(DOWNLOAD_BOUNDING_BOX)
    return list(BOUNDING_BOX)


def _month_time_bounds(year: str, month: int) -> tuple[str, str]:
    """Inclusive calendar-month bounds for xarray time slice selection."""
    last_day = monthrange(int(year), month)[1]
    start = f'{year}-{month:02d}-01'
    end = f'{year}-{month:02d}-{last_day:02d}'
    return start, end


def _log_source_time_coverage(ds: xr.Dataset) -> None:
    try:
        t_start = str(ds.time.min().values)[:10]
        t_end = str(ds.time.max().values)[:10]
        LOG.info('  Source time coverage: %s → %s', t_start, t_end)
    except Exception as exc:
        LOG.warning('  Could not read source time coverage: %s', exc)


def _detect_backend(gcp_url: str) -> str:
    url = gcp_url.lower()
    if 'weatherbench2' in url:
        return 'weatherbench2-v2'
    if 'arco-era5' in url or 'zarr-v3' in url:
        return 'arco-era5-v3'
    return 'generic'


def _storage_options_no_cache() -> dict[str, Any]:
    """Return a copy so callers cannot mutate config."""
    return dict(GCS_STORAGE_OPTIONS)


def _run_with_heartbeat(label: str, fn):
    """Run fn() while logging RAM heartbeat every 20s."""
    done = threading.Event()

    def _heartbeat() -> None:
        elapsed = 0
        while not done.wait(20):
            elapsed += 20
            rss = _process_rss_mb()
            msg = f'  ... {label} ({elapsed}s elapsed)'
            if rss is not None:
                msg += f', RAM={rss:.0f} MB'
            LOG.info(msg)

    thread = threading.Thread(target=_heartbeat, daemon=True)
    thread.start()
    t0 = time.perf_counter()
    try:
        return fn(), time.perf_counter() - t0
    finally:
        done.set()


def _open_gcp_dataset(gcp_url: str) -> xr.Dataset:
    """
    Smart open with backend-specific strategy and gcsfs cache disabled for V3.

    WeatherBench2 (Zarr-V2): consolidated=True — fast metadata (~3s).
    ARCO-ERA5 (Zarr-V3): consolidated=False + use_listings_cache=False — avoids OOM.
    """
    backend = _detect_backend(gcp_url)
    storage_options = _storage_options_no_cache()

    LOG.info('STEP 1/3 — Connecting to GCP Zarr (lazy, no bulk data yet)...')
    LOG.info('  Active URL: %s', gcp_url)
    LOG.info('  Detected backend: %s', backend)
    LOG.info('  storage_options: %s', storage_options)
    LOG.info(
        '  A/B test URL (WeatherBench2 V2): %s',
        WEATHERBENCH2_ZARR_URL,
    )
    LOG.info('  ⏳ Metadata fetch may take 20s–3min depending on backend.')

    if backend == 'weatherbench2-v2':
        LOG.info('  Strategy: WeatherBench2 → consolidated=True (Zarr-V2)')

        def _open_wb2():
            return xr.open_zarr(
                gcp_url,
                storage_options=storage_options,
                consolidated=True,
            )

        try:
            ds, elapsed = _run_with_heartbeat('opening WeatherBench2', _open_wb2)
            LOG.info('  ✓ Opened in %.1fs | dims: %s', elapsed, dict(ds.sizes))
            _log_source_time_coverage(ds)
            return ds
        except Exception as exc:
            LOG.warning('  consolidated=True failed (%s) — fallback without consolidation', exc)

            def _open_wb2_fallback():
                return xr.open_zarr(
                    gcp_url,
                    storage_options=storage_options,
                    consolidated=False,
                )

            ds, elapsed = _run_with_heartbeat('opening WeatherBench2 fallback', _open_wb2_fallback)
            LOG.info('  ✓ Opened (fallback) in %.1fs', elapsed)
            _log_source_time_coverage(ds)
            return ds

    # ARCO-ERA5 V3 and other stores: never use consolidated metadata or listings cache
    LOG.info('  Strategy: %s → consolidated=False, listings_cache=OFF', backend)

    def _open_v3():
        return xr.open_zarr(
            gcp_url,
            storage_options=storage_options,
            consolidated=False,
        )

    ds, elapsed = _run_with_heartbeat('opening GCP store', _open_v3)
    LOG.info('  ✓ Opened in %.1fs | dims: %s', elapsed, dict(ds.sizes))
    _log_source_time_coverage(ds)
    return ds


def download_era5_subset(
    zarr_path: str,
    variables: Sequence[str],
    long_names: Sequence[str],
    years: Sequence[str] | None = None,
    bounding_box: Sequence[float] | None = None,
    gcp_url: str = GCP_ZARR_URL,
    temporal_stride: int = DOWNLOAD_TEMPORAL_STRIDE,
    dask_scheduler: str = DOWNLOAD_DASK_SCHEDULER,
    dask_num_workers: int = DOWNLOAD_DASK_NUM_WORKERS,
    log_to_file: bool = DOWNLOAD_LOG_TO_FILE,
    resume: bool = True,
) -> None:
    """
    Stream ERA5 month-by-month to local Zarr. Never calls .load() — out-of-core via to_zarr.

    Resume: set resume=True (default) to skip months already written after a crash.
    Pass resume=False or force=True via ERA5DataCore to start from scratch.
    """
    _setup_download_logger(log_to_file=log_to_file)

    # Cap Dask parallelism before any compute (Colab RAM safety)
    dask.config.set(scheduler=dask_scheduler, num_workers=dask_num_workers)

    years = list(years or YEARS)
    north, west, south, east = _resolve_bbox(bounding_box)
    rename_map = {long: VAR_ALIASES[long] for long in long_names}
    total_months = len(years) * 12

    LOG.info('=' * 60)
    LOG.info('ERA5 DOWNLOAD START')
    LOG.info('=' * 60)
    LOG.info('Source GCP URL: %s', gcp_url)
    LOG.info('Backend: %s', _detect_backend(gcp_url))
    LOG.info(
        'Swap to WeatherBench2 for V2 speed test: GCP_ZARR_URL = WEATHERBENCH2_ZARR_URL'
    )
    LOG.info('WeatherBench2 URL: %s', WEATHERBENCH2_ZARR_URL)
    LOG.info('Output Zarr: %s', zarr_path)
    LOG.info('Variables: %s', list(variables))
    LOG.info('Years: %s (%d total)', years, len(years))
    LOG.info('Bounding box [N,W,S,E]: [%s, %s, %s, %s]', north, west, south, east)
    LOG.info(
        'Settings: stride=%d, dtype=%s, dask=%s, workers=%d',
        temporal_stride, PIPELINE_DTYPE, dask_scheduler, dask_num_workers,
    )
    rss = _process_rss_mb()
    if rss is not None:
        LOG.info('RAM at start: %.0f MB', rss)

    progress = _load_download_progress(zarr_path)
    can_resume = (
        resume
        and os.path.isdir(zarr_path)
        and progress is not None
        and not progress.get('download_complete', False)
        and _progress_matches_request(
            progress,
            gcp_url=gcp_url,
            temporal_stride=temporal_stride,
            variables=variables,
        )
    )

    if can_resume:
        completed_months = set(progress.get('completed_months', []))
        is_first_write = False
        LOG.info(
            'RESUME — continuing partial cache (%d month(s) already on disk)',
            len(completed_months),
        )
    elif resume and os.path.isdir(zarr_path):
        ds_existing = xr.open_zarr(zarr_path)
        cached_source = ds_existing.attrs.get('source_gcp_url')
        cached_stride = int(ds_existing.attrs.get('temporal_stride', temporal_stride))
        ds_existing.close()

        if cached_source and cached_source != gcp_url:
            LOG.warning(
                'Existing cache source mismatch (%s != %s) — starting fresh',
                cached_source, gcp_url,
            )
            shutil.rmtree(zarr_path)
            _remove_download_progress(zarr_path)
            progress = _init_download_progress(
                zarr_path,
                gcp_url=gcp_url,
                temporal_stride=temporal_stride,
                variables=variables,
            )
            completed_months = set()
            is_first_write = True
        elif cached_stride != temporal_stride:
            LOG.warning(
                'Existing cache stride mismatch (%d != %d) — starting fresh',
                cached_stride, temporal_stride,
            )
            shutil.rmtree(zarr_path)
            _remove_download_progress(zarr_path)
            progress = _init_download_progress(
                zarr_path,
                gcp_url=gcp_url,
                temporal_stride=temporal_stride,
                variables=variables,
            )
            completed_months = set()
            is_first_write = True
        else:
            # Partial cache from before progress tracking — bootstrap from Zarr time index.
            completed_months = _infer_completed_months_from_zarr(zarr_path)
            if completed_months:
                progress = _init_download_progress(
                    zarr_path,
                    gcp_url=gcp_url,
                    temporal_stride=temporal_stride,
                    variables=variables,
                    completed_months=completed_months,
                )
                _save_download_progress(zarr_path, progress)
                is_first_write = False
                LOG.info(
                    'RESUME — bootstrapped from existing Zarr (%d month(s) detected)',
                    len(completed_months),
                )
            else:
                LOG.warning('Removing empty cache: %s', zarr_path)
                shutil.rmtree(zarr_path)
                _remove_download_progress(zarr_path)
                progress = _init_download_progress(
                    zarr_path,
                    gcp_url=gcp_url,
                    temporal_stride=temporal_stride,
                    variables=variables,
                )
                completed_months = set()
                is_first_write = True
    else:
        if os.path.exists(zarr_path):
            LOG.warning('Removing existing cache: %s', zarr_path)
            shutil.rmtree(zarr_path)
        _remove_download_progress(zarr_path)
        progress = _init_download_progress(
            zarr_path,
            gcp_url=gcp_url,
            temporal_stride=temporal_stride,
            variables=variables,
        )
        completed_months = set()
        is_first_write = True

    ds_gcp = _open_gcp_dataset(gcp_url)

    LOG.info('STEP 2/3 — Lazy regional slice (no .load())...')
    t_slice = time.perf_counter()
    ds_regional = ds_gcp[long_names].sel(
        latitude=slice(north, south),
        longitude=slice(west, east),
    )
    ds_regional = ds_regional.rename(rename_map)
    LOG.info(
        '  ✓ Slice ready in %.1fs | lat=%d, lon=%d',
        time.perf_counter() - t_slice,
        ds_regional.sizes.get('latitude', 0),
        ds_regional.sizes.get('longitude', 0),
    )

    LOG.info('STEP 3/3 — Streaming %d months (year → month, no .load())...', total_months)

    step = 0
    skipped = 0
    resumed = 0
    t_global = time.perf_counter()

    for year_idx, year in enumerate(years):
        LOG.info('-' * 40)
        LOG.info('YEAR %s [%d/%d]', year, year_idx + 1, len(years))

        for month in range(1, 13):
            step += 1
            time_slice = f'{year}-{month:02d}'
            t_month = time.perf_counter()

            if time_slice in completed_months:
                resumed += 1
                LOG.info(
                    '[%03d/%03d] %s — SKIP (already on disk)',
                    step, total_months, time_slice,
                )
                continue

            month_start, month_end = _month_time_bounds(year, month)

            # Slice by date range — unlike sel(time='2023-02'), slice returns empty
            # when the month is outside source coverage instead of raising KeyError.
            ds_month = ds_regional.sel(time=slice(month_start, month_end))
            n_time = ds_month.sizes.get('time', 0)
            if n_time == 0:
                skipped += 1
                LOG.warning(
                    '[%03d/%03d] %s — SKIP (no data in source, %s→%s)',
                    step, total_months, time_slice, month_start, month_end,
                )
                continue

            if temporal_stride > 1:
                ds_month = ds_month.isel(time=slice(None, None, temporal_stride))
                n_time = ds_month.sizes.get('time', 0)

            n_lat = ds_month.sizes.get('latitude', 0)
            n_lon = ds_month.sizes.get('longitude', 0)
            est_mb = _estimate_mb(n_time, n_lat, n_lon, len(variables))

            LOG.info(
                '[%03d/%03d] %s | steps=%d grid=%dx%d ~%.1f MB',
                step, total_months, time_slice, n_time, n_lat, n_lon, est_mb,
            )

            ds_month = ds_month.astype(PIPELINE_DTYPE)
            ds_month = ds_month.chunk({'time': -1, 'latitude': -1, 'longitude': -1})

            # Drop GCP/Zarr source encodings so local to_zarr uses default compression
            for var in ds_month.variables:
                ds_month[var].encoding.clear()

            rss_before = _process_rss_mb()
            LOG.info('  streaming GCP → Drive via to_zarr...')

            if is_first_write:
                ds_month.attrs['temporal_stride'] = temporal_stride
                ds_month.attrs['source_gcp_url'] = gcp_url
                ds_month.to_zarr(zarr_path, mode='w')
                is_first_write = False
                action = 'CREATED'
            else:
                ds_month.to_zarr(zarr_path, mode='a', append_dim='time')
                action = 'APPENDED'

            elapsed = time.perf_counter() - t_month
            rss_after = _process_rss_mb()
            msg = f'  ✓ {action} in {elapsed:.1f}s'
            if rss_before is not None and rss_after is not None:
                msg += f' | RAM {rss_before:.0f} → {rss_after:.0f} MB'
            LOG.info(msg)

            completed_months.add(time_slice)
            progress['completed_months'] = sorted(completed_months)
            _save_download_progress(zarr_path, progress)

            del ds_month
            gc.collect()

    ds_regional.close()
    ds_gcp.close()
    gc.collect()

    total_elapsed = time.perf_counter() - t_global
    written = step - skipped - resumed

    _mark_download_complete(zarr_path, progress)

    LOG.info('=' * 60)
    LOG.info('DOWNLOAD COMPLETE')
    LOG.info(
        'Months written: %d | resumed (skipped): %d | no source data: %d | total slots: %d',
        written, resumed, skipped, total_months,
    )
    if skipped:
        LOG.warning(
            'Source store does not cover all requested months. '
            'WeatherBench2 *_01_10 datasets end around 2023-01-10; '
            'for full test year 2023 use ARCO-ERA5 V3 (GCP_ZARR_URL).'
        )
    LOG.info('Wall time: %.1f s (%.1f min)', total_elapsed, total_elapsed / 60)
    if os.path.isdir(zarr_path):
        size_mb = sum(
            os.path.getsize(os.path.join(root, f))
            for root, _, files in os.walk(zarr_path)
            for f in files
        ) / (1024 ** 2)
        LOG.info('Zarr on disk: %.1f MB', size_mb)
    rss = _process_rss_mb()
    if rss is not None:
        LOG.info('RAM at end: %.0f MB', rss)


def cache_is_valid(zarr_path: str, variables: Sequence[str]) -> bool:
    _setup_download_logger()
    if not os.path.exists(zarr_path):
        LOG.info('Cache missing: %s', zarr_path)
        return False

    progress = _load_download_progress(zarr_path)
    if progress is not None and not progress.get('download_complete', False):
        done = len(progress.get('completed_months', []))
        LOG.info('Partial download on disk — resume available (%d month(s) done)', done)
        return False

    ds = xr.open_zarr(zarr_path)
    missing = [v for v in variables if v not in ds.data_vars]
    stride = int(ds.attrs.get('temporal_stride', 1))
    n_time = ds.sizes.get('time', 0)
    source = ds.attrs.get('source_gcp_url', 'unknown')
    download_complete = ds.attrs.get('download_complete') is True
    ds.close()
    if missing:
        LOG.warning('Cache invalid — missing: %s', missing)
        return False
    if stride != DOWNLOAD_TEMPORAL_STRIDE:
        LOG.warning('Cache invalid — stride %d != %d', stride, DOWNLOAD_TEMPORAL_STRIDE)
        return False
    if progress is None and not download_complete:
        LOG.warning(
            'Cache lacks download_complete flag — treating as incomplete (will resume)'
        )
        return False
    LOG.info('Cache valid: %s (steps=%d, source=%s)', zarr_path, n_time, source)
    return True


def read_cache_stride(zarr_path: str) -> int:
    ds = xr.open_zarr(zarr_path)
    stride = int(ds.attrs.get('temporal_stride', 1))
    ds.close()
    return stride
