import numpy as np
import polars as pl
import pytest

from tatc.cv import holdout_split, split_frame, walk_forward_splits

EMBARGO = 3


def test_walk_forward_purged_and_ordered():
    dates = np.arange(60)
    folds = walk_forward_splits(dates, n_folds=4, val_size=6, embargo=EMBARGO)
    assert len(folds) == 4
    for f in folds:
        # strict chronology and an embargo-sized gap between train and val
        assert f.train_dates.max() < f.val_dates.min()
        assert f.val_dates.min() - f.train_dates.max() > EMBARGO
        assert len(np.intersect1d(f.train_dates, f.val_dates)) == 0
        assert len(f.val_dates) == 6
    # expanding train windows, forward-marching non-overlapping val blocks
    for a, b in zip(folds, folds[1:]):
        assert len(b.train_dates) > len(a.train_dates)
        assert b.val_dates.min() > a.val_dates.max()
    assert folds[-1].val_dates.max() == dates.max()


def test_walk_forward_default_val_size():
    folds = walk_forward_splits(np.arange(60), n_folds=4, embargo=EMBARGO)
    assert len(folds) == 4
    assert all(f.train_dates.size > 0 for f in folds)


def test_walk_forward_raises_when_no_train_left():
    with pytest.raises(ValueError):
        walk_forward_splits(np.arange(10), n_folds=3, val_size=3, embargo=3)


def test_holdout_matches_competition_pattern():
    # 481 dates -> 81-day holdout, like the real train/forecasting split
    f = holdout_split(np.arange(481), embargo=EMBARGO)
    assert len(f.val_dates) == 81
    assert f.val_dates.max() == 480
    assert f.val_dates.min() - f.train_dates.max() > EMBARGO


def test_split_frame_disjoint_rows(small_df: pl.DataFrame):
    dates = small_df["date_id"].unique().sort().to_numpy()
    fold = holdout_split(dates, holdout_frac=0.25, embargo=1)
    train, val = split_frame(small_df, fold)
    assert train.height + val.height < small_df.height  # embargo rows dropped
    assert set(train["row_id"]).isdisjoint(set(val["row_id"]))
    assert train["date_id"].max() < val["date_id"].min()
