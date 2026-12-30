"""Spatio-temporal ERA5 pipeline: core, download, adapters."""

from src.pipeline.core import ERA5DataCore

__all__ = ['ERA5DataCore']


def __getattr__(name: str):
    """Lazy-load heavy adapters (torch, torch_geometric) on first use."""
    if name == 'XGBoostDatasetAdapter':
        from src.pipeline.adapters.xgboost import XGBoostDatasetAdapter
        return XGBoostDatasetAdapter
    if name == 'LSTMDataLoaderAdapter':
        from src.pipeline.adapters.lstm import LSTMDataLoaderAdapter
        return LSTMDataLoaderAdapter
    if name == 'GNNDatasetAdapter':
        from src.pipeline.adapters.gnn import GNNDatasetAdapter
        return GNNDatasetAdapter
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
