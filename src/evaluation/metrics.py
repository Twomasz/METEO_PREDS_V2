import numpy as np


def evaluate_predictions(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        'rmse': float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        'mae': float(np.mean(np.abs(y_true - y_pred))),
    }


def persistence_baseline(df, var: str, target_suffix: str = '_next'):
    """Use value at time t to predict value at t+1."""
    return df[var]
