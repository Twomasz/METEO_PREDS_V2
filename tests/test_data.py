import dataclasses
import tarfile

import numpy as np
import pandas as pd
import pytest

from config import (
    BOUNDING_BOX, CORE_VARS, DATASETS, HORIZONS_HOURS, PROFILES, XGB_LAG_HOURS, Environment,
    hours_to_steps,
)
from src.pipeline.download import _save_npz, assemble_dataset, month_chunks
from src.pipeline.storage import (
    InvalidStoreError, expected_times, pack_tar, stage_data_to_local_ssd, validate_dataset,
    write_zarr,
)
from src.pipeline.windows import split_starts, time_features, valid_starts
from tests.conftest import SPEC, make_dataset


def test_hours_to_steps():
    assert hours_to_steps(24, 3) == 8
    assert hours_to_steps(24, 1) == 24
    with pytest.raises(ValueError):
        hours_to_steps(4, 3)
    for hours in (*HORIZONS_HOURS, *XGB_LAG_HOURS):
        assert hours_to_steps(hours, 3) * 3 == hours


def test_full_dataset_axis_has_five_years():
    times = expected_times(DATASETS['core_4var'], 3)
    assert len(times) == (365 * 4 + 366) * 8  # 2020 jest przestępny
    assert (np.diff(times) == np.timedelta64(3, 'h')).all()
    assert len(month_chunks(DATASETS['core_4var'])) == 60


def test_validation_catches_wrong_years_step_area_and_gaps():
    ds = make_dataset(3)
    validate_dataset(ds, SPEC, 3)
    with pytest.raises(InvalidStoreError, match='Oś czasu'):
        validate_dataset(ds, DATASETS['sample'], 3)
    with pytest.raises(InvalidStoreError, match='Oś czasu'):
        validate_dataset(ds, SPEC, 1)
    with pytest.raises(InvalidStoreError, match='Oś czasu'):
        validate_dataset(ds.isel(time=np.delete(np.arange(ds.sizes['time']), 7)), SPEC, 3)
    with pytest.raises(InvalidStoreError, match='Inny obszar'):
        validate_dataset(ds.isel(longitude=slice(4, None)), SPEC, 3)
    with pytest.raises(InvalidStoreError, match='Brak zmiennych'):
        validate_dataset(ds.drop_vars('lsm'), SPEC, 3)


def test_parts_assemble_to_identical_dataset(tmp_path):
    ds, paths = make_dataset(3), []
    for i, (a, b) in enumerate(month_chunks(SPEC)):
        part = ds.sel(time=slice(a, b + pd.Timedelta(hours=23)))
        paths.append(tmp_path / f'{i}.npz')
        _save_npz(paths[-1], {'time': part.time.values, **{v: part[v].values for v in CORE_VARS}})
    static = tmp_path / 'static.npz'
    _save_npz(static, {k: ds[k].values for k in ('lsm', 'orography', 'latitude', 'longitude')})
    out = assemble_dataset(paths, static, SPEC, 3)
    for v in (*CORE_VARS, 'lsm', 'orography'):
        np.testing.assert_array_equal(out[v].values, ds[v].values)
    with pytest.raises(InvalidStoreError):
        assemble_dataset(paths[:-1], static, SPEC, 3)


def test_tar_staging_roundtrip_and_refresh(tmp_path):
    env = Environment('colab', tmp_path / 'ssd', tmp_path / 'drive', tmp_path / 'res', 'x')
    env.storage_dir.mkdir()
    source = tmp_path / SPEC.store_name(3)
    write_zarr(make_dataset(3), source)
    tar_path = env.storage_dir / SPEC.tar_name(3)
    pack_tar(source, tar_path)
    with tarfile.open(tar_path) as tar:
        assert tar.getnames()[0] == SPEC.store_name(3)
    staged = stage_data_to_local_ssd(env, SPEC, 3)
    (staged / 'znacznik').touch()
    assert (stage_data_to_local_ssd(env, SPEC, 3) / 'znacznik').exists()  # bez ponownej pracy
    pack_tar(source, tar_path)
    import os
    os.utime(tar_path, (1, 1))
    assert not (stage_data_to_local_ssd(env, SPEC, 3) / 'znacznik').exists()  # nowe archiwum


def test_windows_are_contiguous_and_stay_in_split(core):
    step = np.timedelta64(core.step_hours, 'h')
    k = 24 // core.step_hours
    for year in (2020, 2021, 2022):
        starts = valid_starts(core.times, (year,), core.step_hours)
        assert len(starts) == 5 * k - 2 * k  # 5 dni minus doba historii i doba przyszłości
        for t in starts:
            window = core.times[t - k:t + k + 1]
            assert (np.diff(window) == step).all()
            assert set(pd.DatetimeIndex(window).year) == {year}


def test_gap_inside_split_removes_windows():
    times = np.delete(expected_times(SPEC, 3), 20)
    for t in valid_starts(times, (2020,), 3):
        assert (np.diff(times[t - 8:t + 9]) == np.timedelta64(3, 'h')).all()


def test_split_starts_disjoint_and_dev_guard(core):
    starts = split_starts(core, PROFILES['smoke'])
    assert not set(starts['train']) & set(starts['eval'])
    assert set(core.years[starts['eval']]) == {2022}
    dev_like = dataclasses.replace(PROFILES['smoke'], eval_split='val')
    assert set(core.years[split_starts(core, dev_like)['eval']]) == {2021}
    with pytest.raises(ValueError, match='smoke'):
        split_starts(core, PROFILES['dev'])  # lata 2019-2020 nie istnieją w tym zbiorze


def test_time_features():
    f = time_features(np.array(['2021-01-01T06:00', '2021-01-01T18:00'], 'datetime64[ns]'))
    np.testing.assert_allclose(f[:, 0], [1, -1], atol=1e-6)
    np.testing.assert_allclose(f[:, 1], [0, 0], atol=1e-6)
    np.testing.assert_allclose(f[0, 3], 1, atol=1e-3)


def test_scalers_use_train_only_and_invert(core):
    mask = core.years == 2020
    train = core.states[mask].astype('float64')
    np.testing.assert_allclose(core.scalers.mean, train.mean((0, 1)), rtol=1e-6)
    np.testing.assert_allclose(core.scalers.std, train.std((0, 1)), rtol=1e-4)
    k = hours_to_steps(6, core.step_hours)
    expected = np.sqrt(((train[k:] - train[:-k]) ** 2).mean((0, 1)))
    np.testing.assert_allclose(core.scalers.delta_std[6], expected, rtol=1e-4)
    back = core.scalers.inverse_transform(core.normalized[:4].astype('float64'))
    np.testing.assert_allclose(back, core.states[:4], rtol=1e-5, atol=1e-3)


def test_city_nodes_point_to_cities(core):
    coords = core.node_coords[core.city_nodes]
    for (lat, lon), p in zip(coords, core.city_points):
        assert abs(lat - p.target_lat) <= 0.125 and abs(lon - p.target_lon) <= 0.125
    assert core.num_grid_points == 37 * 85
    assert BOUNDING_BOX == (56, 5, 47, 26)
