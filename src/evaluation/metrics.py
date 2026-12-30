"""Jedyny ewaluator w projekcie: 5 miast, jednostki fizyczne, wspólne starty prognoz.

Kontrakt: każdy model oddaje tablicę `(start, horyzont, miasto, zmienna)` w jednostkach
raportu (K, hPa, m/s, m/s). Kolejność osi wynika z HORIZONS_HOURS, TARGET_CITIES, CORE_VARS.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from config import HORIZONS_HOURS, REPORT_UNITS, hours_to_steps
from src.pipeline.core import ERA5DataCore


def unit_factors(core: ERA5DataCore) -> np.ndarray:
    return np.array([REPORT_UNITS[v][1] for v in core.variables])


def city_states(core: ERA5DataCore, idx: np.ndarray) -> np.ndarray:
    """Stany ERA5 w miastach dla podanych indeksów czasu, w jednostkach raportu."""
    return core.states[idx][:, core.city_nodes].astype('float64') * unit_factors(core)


def city_truth(core, starts, horizons=HORIZONS_HOURS) -> np.ndarray:
    return np.stack(
        [city_states(core, starts + hours_to_steps(h, core.step_hours)) for h in horizons],
        axis=1)


def persistence(core, starts, horizons=HORIZONS_HOURS) -> np.ndarray:
    """„Będzie tak jak teraz”: prognoza na t+h to stan z chwili t."""
    now = city_states(core, starts)
    return np.repeat(now[:, None], len(horizons), axis=1)


def diurnal_persistence(core, starts, horizons=HORIZONS_HOURS) -> np.ndarray:
    """„Będzie tak jak o tej samej porze ostatniej znanej doby”."""
    out = []
    for h in horizons:
        days_back = -(-h // 24)  # zaokrąglenie w górę: nigdy nie sięgamy poza chwilę t
        shift = hours_to_steps(24 * days_back - h, core.step_hours)
        out.append(city_states(core, starts - shift))
    return np.stack(out, axis=1)


def from_normalized(core: ERA5DataCore, z: np.ndarray) -> np.ndarray:
    """Z-score -> jednostki raportu (ostatni wymiar to zmienne)."""
    return core.scalers.inverse_transform(np.asarray(z, dtype='float64')) * unit_factors(core)


def from_scaled_delta(core, starts, delta: np.ndarray, horizons=HORIZONS_HOURS) -> np.ndarray:
    """Przeskalowane przyrosty (S, H, C, V) -> prognoza w jednostkach raportu."""
    scale = np.stack([core.scalers.delta_std[h] for h in horizons])[None, :, None, :]
    return persistence(core, starts, horizons) + delta * scale * unit_factors(core)


def rmse(err: np.ndarray, axis=None) -> np.ndarray:
    return np.sqrt(np.mean(err ** 2, axis=axis))


def selection_score(core, starts, pred, horizons) -> tuple[float, np.ndarray]:
    """Kryterium wyboru checkpointu i RMSE (H, V) w jednostkach raportu.

    RMSE dzielimy przez typowy przyrost danej zmiennej i horyzontu, żeby żadna zmienna ani
    horyzont nie dominowały. Wartość 1.0 to w przybliżeniu poziom persistence.
    """
    per_var = rmse(pred - city_truth(core, starts, horizons), axis=(0, 2))
    typical = np.stack([core.scalers.delta_std[h] for h in horizons]) * unit_factors(core)
    return float(np.mean(per_var / typical)), per_var


def evaluate(core: ERA5DataCore, starts: np.ndarray, pred: np.ndarray) -> list[dict[str, Any]]:
    """Metryki jako płaska lista rekordów: miasto (`all` = łącznie) x zmienna x horyzont.

    skill = 1 - RMSE_modelu / RMSE_odniesienia; > 0 oznacza model lepszy od odniesienia.
    """
    truth = city_truth(core, starts)
    if pred.shape != truth.shape:
        raise ValueError(f'Predykcje mają kształt {pred.shape}, oczekiwano {truth.shape}.')
    if not np.isfinite(pred).all():
        raise ValueError('Predykcje zawierają NaN lub inf.')

    err = pred - truth
    refs = {
        'skill_vs_persistence': persistence(core, starts) - truth,
        'skill_vs_diurnal': diurnal_persistence(core, starts) - truth,
    }
    cities = [('all', slice(None))] + [(p.key, [c]) for c, p in enumerate(core.city_points)]
    rows = []
    for city, c in cities:
        for v, var in enumerate(core.variables):
            for h, hours in enumerate(HORIZONS_HOURS):
                e = err[:, h, c, v]
                model_rmse = float(rmse(e))
                row = {
                    'city': city, 'var': var, 'unit': REPORT_UNITS[var][0], 'horizon_h': hours,
                    'rmse': model_rmse,
                    'mae': float(np.mean(np.abs(e))),
                    'bias': float(np.mean(e)),
                }
                for name, ref in refs.items():
                    row[name] = 1.0 - model_rmse / float(rmse(ref[:, h, c, v]))
                rows.append(row)
    return rows
