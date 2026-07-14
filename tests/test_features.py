"""Leakage tests: features must be computable from the information the Kaggle
inference API exposes at prediction time — the current stock-day up to the
current bucket, plus other stocks at exactly the same timestamp."""

import numpy as np
import polars as pl

from tatc.features import FEATURES, build_features

CS_FEATURES = ["signed_imb_cs_z", "spread_cs_z", "wap_ret_1_cs_rank", "wap_ret_1_cs_dm"]


def _feature_matrix(df: pl.DataFrame) -> np.ndarray:
    return df.select(FEATURES).to_numpy().astype(np.float64)


def _assert_same_features(a: pl.DataFrame, b: pl.DataFrame) -> None:
    a = a.sort("row_id")
    b = b.sort("row_id")
    assert a["row_id"].to_list() == b["row_id"].to_list()
    np.testing.assert_allclose(
        _feature_matrix(a), _feature_matrix(b), rtol=0, atol=0, equal_nan=True
    )


def test_no_lookahead_within_day(small_df: pl.DataFrame):
    """Truncating every day at bucket t must not change features for rows <= t."""
    full = build_features(small_df)
    for cut in (0, 100, 300):
        trunc = build_features(small_df.filter(pl.col("seconds_in_bucket") <= cut))
        _assert_same_features(
            full.filter(pl.col("seconds_in_bucket") <= cut), trunc
        )


def test_no_lookahead_across_days(small_df: pl.DataFrame):
    """Dropping future days must not change features for earlier days."""
    max_date = small_df["date_id"].max()
    kept = small_df.filter(pl.col("date_id") <= max_date - 2)
    full = build_features(small_df)
    trunc = build_features(kept)
    _assert_same_features(full.filter(pl.col("date_id") <= max_date - 2), trunc)


def test_cross_sectional_uses_same_timestamp_only(small_df: pl.DataFrame):
    """Perturbing one stock's book at one timestamp may only touch other stocks'
    cross-sectional features at that exact timestamp."""
    base = build_features(small_df)
    perturbed_input = small_df.with_columns(
        pl.when((pl.col("stock_id") == 0) & (pl.col("seconds_in_bucket") == 300))
        .then(pl.col("ask_price") * 1.01)
        .otherwise(pl.col("ask_price"))
        .alias("ask_price")
    )
    pert = build_features(perturbed_input)

    others = pl.col("stock_id") != 0
    at_ts = pl.col("seconds_in_bucket") == 300

    # other stocks, other timestamps: nothing changes at all
    _assert_same_features(base.filter(others & ~at_ts), pert.filter(others & ~at_ts))

    # other stocks at the perturbed timestamp: only cross-sectional features move
    non_cs = [f for f in FEATURES if f not in CS_FEATURES]
    b, p = base.filter(others & at_ts).sort("row_id"), pert.filter(others & at_ts).sort("row_id")
    np.testing.assert_allclose(
        b.select(non_cs).to_numpy().astype(np.float64),
        p.select(non_cs).to_numpy().astype(np.float64),
        rtol=0, atol=0, equal_nan=True,
    )
    assert not np.allclose(
        b.select("spread_cs_z").to_numpy(),
        p.select("spread_cs_z").to_numpy(),
        equal_nan=True,
    )

    # the perturbed stock itself: strictly earlier buckets are untouched
    before = (pl.col("stock_id") == 0) & (pl.col("seconds_in_bucket") < 300)
    _assert_same_features(base.filter(before), pert.filter(before))


def test_feature_columns_present_and_numeric(small_df: pl.DataFrame):
    out = build_features(small_df)
    assert set(FEATURES) <= set(out.columns)
    mat = _feature_matrix(out)
    assert mat.shape == (small_df.height, len(FEATURES))
    assert np.isfinite(mat[np.isnan(mat) == False]).all()  # noqa: E712
