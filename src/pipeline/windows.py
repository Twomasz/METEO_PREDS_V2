"""Okna czasowe i cechy zegarowe wspólne dla wszystkich modeli.

"Start" to indeks chwili t na osi czasu. Każdy model dostaje tę samą listę startów, a każdy
start ma pełną historię i pełną przyszłość, więc metryki są liczone na tych samych próbkach.
"""

from __future__ import annotations

import numpy as np

from config import HISTORY_HOURS, HORIZONS_HOURS, Profile, hours_to_steps
from src.pipeline.core import ERA5DataCore


def time_features(times: np.ndarray) -> np.ndarray:
    """(T, 4): sin/cos pory doby (UTC) i pory roku."""
    times = times.astype('datetime64[s]')
    hour = (times - times.astype('datetime64[D]')).astype(float) / 3600.0
    day = (times - times.astype('datetime64[Y]').astype('datetime64[s]')).astype(float) / 86400.0
    daily, yearly = 2 * np.pi * hour / 24.0, 2 * np.pi * day / 365.25
    return np.stack(
        [np.sin(daily), np.cos(daily), np.sin(yearly), np.cos(yearly)], axis=1,
    ).astype('float32')


def valid_starts(
    times: np.ndarray,
    split_years: tuple[int, ...],
    step_hours: int,
    history_hours: int = HISTORY_HOURS,
    future_hours: int = max(HORIZONS_HOURS),
) -> np.ndarray:
    """Starty, których całe okno [t-historia, t+przyszłość] jest ciągłe i leży w splicie.

    Okno nie przechodzi między splitami, więc żaden cel treningowy nie pochodzi z roku
    walidacyjnego, a historia walidacji nie sięga do treningu.
    """
    back = hours_to_steps(history_hours, step_hours)
    ahead = hours_to_steps(future_hours, step_hours)
    idx = np.arange(back, len(times) - ahead)
    first, last = times[idx - back], times[idx + ahead]
    contiguous = (last - first) == np.timedelta64(history_hours + future_hours, 'h')
    years_first = first.astype('datetime64[Y]').astype(int) + 1970
    years_last = last.astype('datetime64[Y]').astype(int) + 1970
    ok = contiguous & np.isin(years_first, split_years) & np.isin(years_last, split_years)
    return idx[ok]


def subsample_evenly(starts: np.ndarray, limit: int | None) -> np.ndarray:
    if limit is None or len(starts) <= limit:
        return starts
    return starts[np.linspace(0, len(starts) - 1, limit).round().astype(int)]


def split_starts(core: ERA5DataCore, profile: Profile) -> dict[str, np.ndarray]:
    """Starty dla `train`, `val` (podzbiór do walidacji po epoce) i `eval` (wynik końcowy)."""
    splits = core.spec.splits
    train_years = profile.train_years or splits['train']
    if not set(train_years) <= set(splits['train']):
        raise ValueError(
            f'Profil {profile.name!r} trenuje na {train_years}, a zbiór {core.spec.name!r} '
            f'ma w train {splits["train"]}. Użyj --dataset core_4var albo profilu smoke.'
        )

    def starts(years):
        found = valid_starts(core.times, tuple(years), core.step_hours)
        if len(found) == 0:
            raise ValueError(f'Brak pełnych okien czasowych dla lat {years}.')
        return subsample_evenly(found, profile.max_samples)

    return {
        'train': starts(train_years),
        'val': starts(splits['val'])[::profile.val_every],
        'eval': starts(splits[profile.eval_split]),
    }
