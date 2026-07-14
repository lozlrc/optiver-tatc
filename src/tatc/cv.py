"""Purged walk-forward cross-validation over date_id.

The target is a 60-second forward return, so information can bleed across
adjacent days through overnight effects and through any feature that is serially
correlated. Splits are therefore purged: an `embargo` block of dates between
the end of each training window and the start of its validation block is
dropped entirely.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass(frozen=True)
class Fold:
    train_dates: np.ndarray
    val_dates: np.ndarray


def walk_forward_splits(
    dates: np.ndarray,
    n_folds: int = 4,
    val_size: int | None = None,
    embargo: int = 3,
) -> list[Fold]:
    """Expanding-window folds: n_folds consecutive validation blocks at the tail.

    For each fold: train on every date strictly before (val block start - embargo),
    skip the embargo dates, validate on the block.
    """
    dates = np.unique(np.asarray(dates))
    if val_size is None:
        # Leave at least half the dates for the first fold's training window.
        val_size = max(1, len(dates) // (2 * n_folds))

    folds: list[Fold] = []
    for i in range(n_folds):
        val_start = len(dates) - (n_folds - i) * val_size
        train_end = val_start - embargo
        if train_end < 1:
            raise ValueError(
                f"fold {i}: no training dates left "
                f"(n_dates={len(dates)}, n_folds={n_folds}, val_size={val_size}, embargo={embargo})"
            )
        folds.append(
            Fold(
                train_dates=dates[:train_end],
                val_dates=dates[val_start : val_start + val_size],
            )
        )
    return folds


def holdout_split(
    dates: np.ndarray,
    holdout_frac: float = 81 / 481,
    embargo: int = 3,
) -> Fold:
    """Final chronological holdout, mirroring the competition's ~400/81-day split
    between the training file and the (private) forecasting period."""
    dates = np.unique(np.asarray(dates))
    holdout_size = max(1, round(len(dates) * holdout_frac))
    train_end = len(dates) - holdout_size - embargo
    if train_end < 1:
        raise ValueError("not enough dates for the requested holdout + embargo")
    return Fold(train_dates=dates[:train_end], val_dates=dates[-holdout_size:])


def split_frame(df: pl.DataFrame, fold: Fold) -> tuple[pl.DataFrame, pl.DataFrame]:
    train = df.filter(pl.col("date_id").is_in(fold.train_dates.tolist()))
    val = df.filter(pl.col("date_id").is_in(fold.val_dates.tolist()))
    return train, val
