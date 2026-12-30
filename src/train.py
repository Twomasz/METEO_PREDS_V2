"""XGBoost benchmark training via the modular pipeline adapter."""

from __future__ import annotations

import gc
import json
import logging
import os
import time
from typing import Any

import numpy as np
import xgboost as xgb
from xgboost.callback import TrainingCallback

from config import (
    CORE_VARS,
    DATA_DIR,
    PRESSURE_LEVELS,
    TEST_YEARS,
    TRAIN_YEARS,
    USE_CITY_OUTPUTS,
    VAL_YEARS,
)
from src.evaluation.metrics import evaluate_predictions
from src.pipeline.adapters.xgboost import XGBoostDatasetAdapter
from src.pipeline.core import ERA5DataCore
from src.pipeline.memory import free_arrays

LOG = logging.getLogger('masters.train')
LOG.propagate = False

XGB_PARAMS = {
    'device': 'cuda',
    'tree_method': 'hist',
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'max_depth': 6,
    'learning_rate': 0.1,
}

NUM_BOOST_ROUND = 500
EARLY_STOPPING_ROUNDS = 20
LOG_EVERY_N_ROUNDS = 25


class _FlushingStreamHandler(logging.StreamHandler):
    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


def _setup_train_logger() -> None:
    if LOG.handlers:
        return
    LOG.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s', datefmt='%H:%M:%S')
    handler = _FlushingStreamHandler()
    handler.setFormatter(fmt)
    LOG.addHandler(handler)


def _process_rss_mb() -> float | None:
    try:
        with open('/proc/self/status', encoding='utf-8') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def _format_shape(x: np.ndarray, y: np.ndarray) -> str:
    x_mb = x.nbytes / (1024 ** 2)
    y_mb = y.nbytes / (1024 ** 2)
    return f'X={x.shape} ({x_mb:.1f} MB), y={y.shape} ({y_mb:.1f} MB)'


def _estimate_target_seconds(n_rows: int, n_features: int, n_targets: int) -> float:
    """
    Rough ETA for one target on Colab T4 (hist + cuda).

    Heuristic calibrated for ~12k features and multi-year hourly/3h ERA5 grids.
    """
    rows_k = max(n_rows, 1) / 1000
    feat_k = max(n_features, 1) / 1000
    build_sec = 0.015 * rows_k * feat_k
    train_sec = 0.35 * rows_k * feat_k
    eval_sec = 0.05 * rows_k * (n_features / 4)
    return build_sec + train_sec + eval_sec


class _RoundProgressCallback(TrainingCallback):
    def __init__(self, target: str, num_boost_round: int, log_every: int) -> None:
        self.target = target
        self.num_boost_round = num_boost_round
        self.log_every = log_every
        self.t0 = time.perf_counter()

    def after_iteration(self, model, epoch: int, evals_log: dict | None) -> bool:
        if evals_log is None:
            return False
        round_no = epoch + 1
        if round_no != 1 and round_no % self.log_every != 0:
            return False

        train_rmse = evals_log.get('train', {}).get('rmse', [float('nan')])[-1]
        val_rmse = evals_log.get('val', {}).get('rmse', [float('nan')])[-1]
        elapsed = time.perf_counter() - self.t0
        eta = (elapsed / round_no) * (self.num_boost_round - round_no)
        LOG.info(
            '  [%s] round %d/%d | train_rmse=%.4f val_rmse=%.4f | '
            'elapsed=%.0fs ETA~%.0fs',
            self.target, round_no, self.num_boost_round,
            train_rmse, val_rmse, elapsed, max(eta, 0),
        )
        return False


def _persistence_baseline(last_row: np.ndarray, n_steps: int) -> np.ndarray:
    return np.tile(last_row, (n_steps, 1))


def run_training(target_vars: list[str] | None = None) -> dict:
    """
    Train one XGBoost model per target variable using XGBoostDatasetAdapter.

    Loads one split at a time and frees memory between targets.
    """
    _setup_train_logger()
    t_run = time.perf_counter()
    targets = target_vars or CORE_VARS
    n_targets = len(targets)

    LOG.info('=' * 60)
    LOG.info('XGBOOST TRAINING START')
    LOG.info('=' * 60)
    LOG.info(
        'Splits: train=%s, val=%s, test=%s',
        TRAIN_YEARS, VAL_YEARS, TEST_YEARS,
    )
    LOG.info('Targets (%d): %s', n_targets, targets)
    LOG.info(
        'XGB params: device=%s, tree_method=%s, max_depth=%d, lr=%s, rounds=%d, early_stop=%d',
        XGB_PARAMS['device'], XGB_PARAMS['tree_method'], XGB_PARAMS['max_depth'],
        XGB_PARAMS['learning_rate'], NUM_BOOST_ROUND, EARLY_STOPPING_ROUNDS,
    )
    rss = _process_rss_mb()
    if rss is not None:
        LOG.info('RAM at start: %.0f MB', rss)

    core = ERA5DataCore()
    LOG.info('Loading local Zarr cache...')
    t0 = time.perf_counter()
    core.load()
    LOG.info('Cache loaded in %.1fs | grid points=%d', time.perf_counter() - t0, core.num_grid_points)
    if USE_CITY_OUTPUTS:
        LOG.info('Model outputs: %d city grid points (USE_CITY_OUTPUTS=True)', len(core.city_points))
        for pt in core.city_points:
            LOG.info(
                '  %s → grid (%.2f, %.2f) idx [%d, %d]',
                pt.name, pt.grid_lat, pt.grid_lon, pt.lat_idx, pt.lon_idx,
            )
    LOG.info('Pressure levels in config (for future vertical stack): %s', PRESSURE_LEVELS)

    core.ensure_scalers_for_training(TRAIN_YEARS)

    metrics: dict[str, Any] = {}
    per_target_seconds: list[float] = []

    for idx, var in enumerate(targets, start=1):
        LOG.info('-' * 60)
        LOG.info('TARGET %d/%d: %s', idx, n_targets, var)
        t_target = time.perf_counter()
        adapter = XGBoostDatasetAdapter(core, target_var=var, horizon=1)

        LOG.info('Building train matrix (years=%s)...', TRAIN_YEARS)
        t0 = time.perf_counter()
        x_train, y_train, feature_names = adapter.build(TRAIN_YEARS)
        LOG.info(
            '  train ready in %.1fs | %s | features=%d',
            time.perf_counter() - t0, _format_shape(x_train, y_train), len(feature_names),
        )

        LOG.info('Building val matrix (years=%s)...', VAL_YEARS)
        t0 = time.perf_counter()
        x_val, y_val, _ = adapter.build(VAL_YEARS)
        LOG.info('  val ready in %.1fs | %s', time.perf_counter() - t0, _format_shape(x_val, y_val))

        if idx == 1:
            est_one = _estimate_target_seconds(x_train.shape[0], x_train.shape[1], n_targets)
            est_total = est_one * n_targets
            LOG.info(
                'Rough ETA (Colab T4, all %d targets): %.0f–%.0f min '
                '(~%.0f min/target at current matrix size)',
                n_targets, est_total * 0.7 / 60, est_total * 1.4 / 60, est_one / 60,
            )

        last_train_row = y_train[-1].copy()

        LOG.info('Creating DMatrix (GPU)...')
        t0 = time.perf_counter()
        dtrain = xgb.DMatrix(x_train, label=y_train)
        dval = xgb.DMatrix(x_val, label=y_val)
        free_arrays(x_train, y_train, x_val, y_val)
        LOG.info('  DMatrix ready in %.1fs', time.perf_counter() - t0)
        rss = _process_rss_mb()
        if rss is not None:
            LOG.info('  RAM after DMatrix: %.0f MB', rss)

        LOG.info('Training booster...')
        t0 = time.perf_counter()
        booster = xgb.train(
            XGB_PARAMS,
            dtrain,
            num_boost_round=NUM_BOOST_ROUND,
            evals=[(dtrain, 'train'), (dval, 'val')],
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            verbose_eval=False,
            callbacks=[
                _RoundProgressCallback(var, NUM_BOOST_ROUND, LOG_EVERY_N_ROUNDS),
            ],
        )
        best_round = booster.best_iteration + 1 if booster.best_iteration is not None else NUM_BOOST_ROUND
        best_score_raw = booster.attributes().get('best_score')
        try:
            best_val_rmse = float(best_score_raw)
        except (TypeError, ValueError):
            best_val_rmse = float('nan')
        LOG.info(
            '  training done in %.1fs | best_round=%d | best_val_rmse=%.4f',
            time.perf_counter() - t0,
            best_round,
            best_val_rmse,
        )
        free_arrays(dtrain, dval)

        model_path = os.path.join(DATA_DIR, f'xgboost_{var}.json')
        booster.save_model(model_path)
        LOG.info('Model saved: %s', model_path)

        LOG.info('Evaluating on test years=%s...', TEST_YEARS)
        t0 = time.perf_counter()
        x_test, y_test, _ = adapter.build(TEST_YEARS)
        dtest = xgb.DMatrix(x_test)
        y_pred = booster.predict(dtest)

        model_m = evaluate_predictions(y_test.ravel(), y_pred.ravel())
        base_pred = _persistence_baseline(last_train_row, y_test.shape[0])
        base_m = evaluate_predictions(y_test.ravel(), base_pred.ravel())
        LOG.info(
            '  test eval in %.1fs | RMSE=%.4f (persistence %.4f) | MAE=%.4f',
            time.perf_counter() - t0,
            model_m['rmse'], base_m['rmse'], model_m['mae'],
        )

        metrics[var] = {'model': model_m, 'persistence_baseline': base_m}

        target_elapsed = time.perf_counter() - t_target
        per_target_seconds.append(target_elapsed)
        avg = sum(per_target_seconds) / len(per_target_seconds)
        remaining = avg * (n_targets - idx)
        LOG.info(
            'Target %s finished in %.1f min | overall progress %d/%d | ETA remaining ~%.1f min',
            var, target_elapsed / 60, idx, n_targets, remaining / 60,
        )

        free_arrays(x_test, y_test, dtest, y_pred, base_pred)
        gc.collect()

    metrics_path = os.path.join(DATA_DIR, 'metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    total_elapsed = time.perf_counter() - t_run
    LOG.info('=' * 60)
    LOG.info('TRAINING COMPLETE in %.1f min', total_elapsed / 60)
    LOG.info('Metrics saved: %s', metrics_path)
    rss = _process_rss_mb()
    if rss is not None:
        LOG.info('RAM at end: %.0f MB', rss)
    return metrics


if __name__ == '__main__':
    run_training()
