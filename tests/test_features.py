"""Leakage tests: features must be computable from the information the Kaggle
inference API exposes at prediction time — the current stock-day up to the
current bucket, plus other stocks at exactly the same timestamp."""

import numpy as np
import polars as pl

from tatc.features import CS_FEATURES, FEATURES, build_features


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


def test_cs_features_are_registered():
    """Every cross-sectional feature must be in CS_FEATURES so the leakage tests
    know which columns may move when another stock's book moves. Any name ending
    in a cross-sectional suffix that slips out of the list is a latent bug."""
    assert set(CS_FEATURES) <= set(FEATURES)
    suffixes = ("_cs_z", "_cs_rank", "_cs_std", "_cs_dm")
    for f in FEATURES:
        if f.endswith(suffixes) or f == "market_wap_ret":
            assert f in CS_FEATURES, f


def test_cum_wap_ret_zero_at_open(small_df: pl.DataFrame):
    """cum_wap_ret is the return since the auction open, so it is exactly 0 on
    the first bucket of every stock-day and uses only the (past) open price."""
    out = build_features(small_df)
    opens = out.filter(pl.col("seconds_in_bucket") == 0)
    np.testing.assert_allclose(opens["cum_wap_ret"].to_numpy(), 0.0, atol=1e-6)


def test_near_far_dislocations_follow_null_pattern(small_df: pl.DataFrame):
    """near/far prices are null before 300s, so the dislocations built off them
    must be null before 300s and populated once the crossing prices appear."""
    out = build_features(small_df)
    pre = out.filter(pl.col("seconds_in_bucket") < 300)
    post = out.filter(pl.col("seconds_in_bucket") >= 300)
    for col in ("near_wap_diff", "far_wap_diff"):
        assert pre[col].is_null().all()
        assert post[col].is_not_null().all()


def test_new_dynamics_are_backward_only(small_df: pl.DataFrame):
    """Perturbing a stock's book at a late bucket must not move any of the v2
    within-day dynamics at strictly earlier buckets of that same stock."""
    dynamics = [
        "wap_ret_6",
        "cum_wap_ret",
        "log_imbalance_size_d1",
        "signed_imb_ratio_roll_mean_6",
        "wap_ret_1_roll_std_12",
        "spread_roll_std_6",
        "signed_imb_x_time",
    ]
    base = build_features(small_df)
    perturbed_input = small_df.with_columns(
        pl.when((pl.col("stock_id") == 0) & (pl.col("seconds_in_bucket") == 400))
        .then(pl.col("wap") * 1.02)
        .otherwise(pl.col("wap"))
        .alias("wap")
    )
    pert = build_features(perturbed_input)
    before = (pl.col("stock_id") == 0) & (pl.col("seconds_in_bucket") < 400)
    b = base.filter(before).sort("row_id")
    p = pert.filter(before).sort("row_id")
    np.testing.assert_allclose(
        b.select(dynamics).to_numpy().astype(np.float64),
        p.select(dynamics).to_numpy().astype(np.float64),
        rtol=0, atol=0, equal_nan=True,
    )
