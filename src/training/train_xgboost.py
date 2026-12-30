"""XGBoost: osobny model dla każdej pary (zmienna, horyzont), 5 miast na wyjściu.

XGBoost przewiduje tylko miasta, więc nie da się go odpytać autoregresyjnie. Dlatego każdy
horyzont ma własny model bezpośredni.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from config import HORIZONS_HOURS, Profile, XGBConfig
from src.evaluation.metrics import from_scaled_delta
from src.pipeline.adapters.xgboost import XGBoostDatasetAdapter
from src.pipeline.core import ERA5DataCore
from src.training.common import write_history


def _params(cfg: XGBConfig, seed: int) -> dict:
    params = asdict(cfg)
    params.pop('early_stopping_rounds')
    return {
        **params, 'seed': seed, 'tree_method': 'hist', 'objective': 'reg:squarederror',
        'eval_metric': 'rmse', 'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    }


class XGBoostTrainer:
    def __init__(self, core: ERA5DataCore, cfg: XGBConfig, seed: int) -> None:
        self.core, self.cfg, self.seed = core, cfg, seed
        self.data = XGBoostDatasetAdapter(core)
        self.targets = [(v, h) for v in core.variables for h in HORIZONS_HOURS]
        self.boosters: dict[tuple[str, int], xgb.Booster] = {}

    def _matrices(self, starts: dict[str, np.ndarray]):
        """Skwantowane macierze są wspólne; między celami podmieniamy tylko etykiety."""
        dtrain = xgb.QuantileDMatrix(self.data.features(starts['train']))
        dval = xgb.QuantileDMatrix(self.data.features(starts['val']), ref=dtrain)
        return dtrain, dval

    def _train_one(self, dtrain, dval, starts, var, hours, rounds):
        dtrain.set_label(self.data.target(starts['train'], var, hours))
        dval.set_label(self.data.target(starts['val'], var, hours))
        log: dict = {}
        booster = xgb.train(
            _params(self.cfg, self.seed), dtrain, num_boost_round=rounds,
            evals=[(dtrain, 'train'), (dval, 'val')], evals_result=log, verbose_eval=False,
            early_stopping_rounds=self.cfg.early_stopping_rounds,
        )
        return booster, log

    def fit(self, starts: dict[str, np.ndarray], profile: Profile, run_dir: Path) -> dict:
        model_dir = run_dir / 'models'
        model_dir.mkdir(exist_ok=True)
        history_path = run_dir / 'history.csv'
        history = pd.read_csv(history_path).to_dict('records') if history_path.exists() else []
        t0, matrices = time.perf_counter(), None
        for i, (var, hours) in enumerate(self.targets, start=1):
            path = model_dir / f'{var}_{hours}h.ubj'
            if path.exists():
                booster = xgb.Booster(model_file=path)
                print(f'  [{i}/{len(self.targets)}] {var} +{hours}h: wczytany z dysku')
            else:
                matrices = matrices or self._matrices(starts)
                t1 = time.perf_counter()
                booster, log = self._train_one(*matrices, starts, var, hours,
                                               profile.num_boost_round)
                history = [r for r in history if (r['var'], r['horizon_h']) != (var, hours)] + [
                    {'var': var, 'horizon_h': hours, 'round': r + 1,
                     'train_rmse': tr, 'val_rmse': va}
                    for r, (tr, va) in enumerate(zip(log['train']['rmse'], log['val']['rmse']))
                ]
                write_history(history_path, history)
                tmp = path.with_name('tmp_' + path.name)
                booster.save_model(tmp)
                tmp.replace(path)
                print(f'  [{i}/{len(self.targets)}] {var} +{hours}h: '
                      f'{time.perf_counter() - t1:.1f}s, najlepsza runda '
                      f'{booster.best_iteration + 1}, val {booster.best_score:.4f}', flush=True)
            self.boosters[var, hours] = booster
        return {
            'train_minutes': (time.perf_counter() - t0) / 60,
            'best_rounds': {f'{v}_{h}h': b.best_iteration + 1
                            for (v, h), b in self.boosters.items()},
        }

    def predict(self, starts: np.ndarray) -> np.ndarray:
        x = xgb.DMatrix(self.data.features(starts))
        core = self.core
        delta = np.empty(
            (len(starts), len(HORIZONS_HOURS), len(core.city_nodes), len(core.variables)))
        for (var, hours), booster in self.boosters.items():
            # Booster.predict domyślnie używa WSZYSTKICH drzew, także tych po najlepszej rundzie.
            out = booster.predict(x, iteration_range=(0, booster.best_iteration + 1))
            delta[:, HORIZONS_HOURS.index(hours), :, core.variables.index(var)] = out
        return from_scaled_delta(core, starts, delta)

    def estimate(self, starts, profile: Profile, rounds: int = 5) -> dict[str, float]:
        matrices = self._matrices(starts)
        var, hours = self.targets[0]
        self._train_one(*matrices, starts, var, hours, 1)
        t0 = time.perf_counter()
        self._train_one(*matrices, starts, var, hours, rounds)
        per_round = (time.perf_counter() - t0) / rounds
        return {'total_s': per_round * profile.num_boost_round * len(self.targets)}
