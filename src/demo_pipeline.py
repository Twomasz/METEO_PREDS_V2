"""
Demonstration script for the modular ERA5 spatio-temporal pipeline.

Usage (from repo root on Colab or locally):
    python -m src.demo_pipeline
"""

from __future__ import annotations

from config import CORE_VARS, DATA_SPLITS, TEMPORAL_STRIDE, TRAIN_YEARS, VAL_YEARS
from src.pipeline.adapters.gnn import GNNDatasetAdapter
from src.pipeline.adapters.lstm import LSTMDataLoaderAdapter
from src.pipeline.adapters.xgboost import XGBoostDatasetAdapter
from src.pipeline.core import ERA5DataCore


def main() -> None:
    print('=' * 60)
    print('ERA5 Spatio-Temporal Pipeline Demo')
    print(f'TEMPORAL_STRIDE={TEMPORAL_STRIDE} (increase in config if RAM errors)')
    print('=' * 60)

    core = ERA5DataCore()
    core.download_and_cache()
    core.fit_scalers(train_years=TRAIN_YEARS)

    print(f'\nCore variables: {CORE_VARS}')
    print(f'Grid points: {core.num_grid_points}')

    # --- XGBoost adapter (val split only — lighter demo) ---
    print('\n--- XGBoostDatasetAdapter ---')
    xgb_adapter = XGBoostDatasetAdapter(core, target_var='t2m', horizon=1)
    x_val, y_val, feature_names = xgb_adapter.build(VAL_YEARS)
    print(f'X val shape: {x_val.shape}')
    print(f'y val shape: {y_val.shape}')
    print(f'Feature example: {feature_names[0]}')

    # --- LSTM adapter (val split) ---
    print('\n--- LSTMDataLoaderAdapter ---')
    lstm_adapter = LSTMDataLoaderAdapter(core, seq_len=12, batch_size=16)
    lstm_loader = lstm_adapter.get_dataloader(VAL_YEARS)
    batch_x, batch_y = next(iter(lstm_loader))
    print(f'Batch X shape: {tuple(batch_x.shape)}')
    print(f'Batch y shape: {tuple(batch_y.shape)}')

    # --- GNN adapter (limited samples) ---
    print('\n--- GNNDatasetAdapter ---')
    gnn_adapter = GNNDatasetAdapter(
        core, horizon=1, graph_mode='8', batch_size=16, max_samples=128,
    )
    gnn_loader = gnn_adapter.get_dataloader(VAL_YEARS)
    sample = next(iter(gnn_loader))
    print(f'edge_index shape: {tuple(gnn_adapter.edge_index.shape)}')
    print(f'Node features x: {tuple(sample.x.shape)}')

    # --- Inverse transform on one timestep only ---
    print('\n--- Inverse transform (single timestep) ---')
    ds = core.select_years(VAL_YEARS, normalized=False).isel(time=0)
    ds_norm = core.normalize(ds)
    raw = ds['t2m'].values
    norm = ds_norm['t2m'].values
    restored = core.inverse_transform(norm, 't2m')
    print(f'Max reconstruction error (t2m, 1 step): {abs(raw - restored).max():.6f}')

    print('\n--- Splits ---')
    for split, years in DATA_SPLITS.items():
        ds_split = core.select_years(years, normalized=False)
        print(f'{split:5s}: years={years}, timesteps={ds_split.sizes["time"]}')

    print('\nDemo complete.')


if __name__ == '__main__':
    main()
