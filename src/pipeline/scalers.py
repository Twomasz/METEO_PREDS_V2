"""Skalery Z-score stanów oraz odchylenia przyrostów, dopasowane tylko na latach train.

Dlaczego dwa rodzaje: modele przewidują przyrost X_{t+h} - X_t. W skali Z-score przyrosty
ciśnienia są kilka razy mniejsze niż wiatru, więc MSE prawie by je pomijało. Dzielenie
przez `delta_std` (osobne dla każdego horyzontu) wyrównuje wagi zmiennych.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STD_FLOOR = 1e-6


@dataclass
class ScalerStore:
    variables: tuple[str, ...]
    mean: np.ndarray                  # (V,)
    std: np.ndarray                   # (V,)
    delta_std: dict[int, np.ndarray]  # godziny -> (V,), w jednostkach ERA5
    train_years: tuple[int, ...]
    step_hours: int

    @classmethod
    def fit(
        cls,
        states: np.ndarray,
        times: np.ndarray,
        train_mask: np.ndarray,
        variables: tuple[str, ...],
        train_years: tuple[int, ...],
        step_hours: int,
        delta_hours: tuple[int, ...],
    ) -> ScalerStore:
        """`states` ma kształt (T, N, V) w jednostkach ERA5."""
        train = states[train_mask]
        if len(train) == 0:
            raise ValueError(f'Brak danych dla lat treningowych {train_years}.')
        n_vars = states.shape[-1]
        # float64 liczone per zmienna: float32 traci dokładność przy msl ~ 1e5 Pa.
        mean = np.array([train[..., v].mean(dtype='float64') for v in range(n_vars)])
        std = np.array([train[..., v].std(dtype='float64') for v in range(n_vars)])

        delta_std = {}
        for hours in delta_hours:
            k = hours // step_hours
            gap = times[k:] - times[:-k]
            ok = train_mask[k:] & train_mask[:-k] & (gap == np.timedelta64(hours, 'h'))
            idx = np.flatnonzero(ok)
            if len(idx) == 0:
                raise ValueError(f'Za mało ciągłych danych na przyrosty {hours}h.')
            delta_std[hours] = np.array([
                np.sqrt(np.mean(
                    (states[idx + k, :, v] - states[idx, :, v]) ** 2, dtype='float64'))
                for v in range(n_vars)
            ])
        return cls(
            tuple(variables), mean, np.maximum(std, STD_FLOOR),
            {h: np.maximum(d, STD_FLOOR) for h, d in delta_std.items()},
            tuple(train_years), step_hours,
        )

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Ostatni wymiar to zmienne."""
        return ((values - self.mean) / self.std).astype('float32')

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean

    def delta_scale(self, hours: int) -> np.ndarray:
        """Odchylenie przyrostu wyrażone w jednostkach Z-score."""
        return self.delta_std[hours] / self.std

    def save(self, path: Path) -> None:
        payload = {
            'variables': list(self.variables),
            'mean': self.mean.tolist(),
            'std': self.std.tolist(),
            'delta_std': {str(h): d.tolist() for h, d in self.delta_std.items()},
            'train_years': list(self.train_years),
            'step_hours': self.step_hours,
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding='utf-8')

    @classmethod
    def load(cls, path: Path) -> ScalerStore:
        p = json.loads(Path(path).read_text(encoding='utf-8'))
        return cls(
            tuple(p['variables']), np.array(p['mean']), np.array(p['std']),
            {int(h): np.array(d) for h, d in p['delta_std'].items()},
            tuple(p['train_years']), p['step_hours'],
        )
