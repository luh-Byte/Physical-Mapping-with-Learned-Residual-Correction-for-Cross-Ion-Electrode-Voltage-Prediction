from __future__ import annotations

import numpy as np


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred.astype(np.float64) - y_true.astype(np.float64)
    centered = y_true.astype(np.float64) - float(np.mean(y_true))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum(centered**2))
    r2 = float("nan") if ss_tot <= 0 else 1.0 - ss_res / ss_tot
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
        "r2": r2,
    }
