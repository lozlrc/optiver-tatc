"""Evaluation metrics. The competition metric is plain MAE on the target (bps)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def zero_baseline_mae(y_true: np.ndarray) -> float:
    """MAE of always predicting 0 — the sanity floor any model must beat."""
    return float(np.mean(np.abs(y_true)))
