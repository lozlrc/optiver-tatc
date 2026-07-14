"""Feature engineering (v1) for the closing-auction prediction task.

Design constraints:
  * Every feature for a row at (date_id, seconds_in_bucket) uses only information
    from the same stock-day at the same or earlier buckets, or from other stocks
    at exactly the same (date_id, seconds_in_bucket). This matches what the
    Kaggle inference API exposes at prediction time, so features computed on a
    day truncated at bucket t are bit-identical to the full-day computation
    (enforced by tests/test_features.py).
  * notebooks/submission_template.py carries a pandas mirror of this pipeline
    for the pinned Kaggle image; tests/test_inference_parity.py keeps the two
    implementations in sync.
"""

from __future__ import annotations

import polars as pl

EPS = 1e-9

# Groupings: within-stock-day time series vs. cross-sectional snapshot.
_GRP = ["stock_id", "date_id"]
_CS = ["date_id", "seconds_in_bucket"]

FEATURES: list[str] = [
    # raw / near-raw
    "stock_id",
    "seconds_in_bucket",
    "imbalance_buy_sell_flag",
    "log_imbalance_size",
    "log_matched_size",
    "log_book_size",
    # order-book and auction state (instantaneous)
    "imb_ratio",
    "signed_imb_ratio",
    "imb_matched_diff_ratio",
    "spread",
    "size_imb",
    "wap_mid_diff",
    "ref_wap_diff",
    "far_near_spread",
    "near_ref_diff",
    # within stock-day dynamics (strictly past-or-current)
    "wap_ret_1",
    "wap_ret_3",
    "signed_imb_ratio_lag1",
    "signed_imb_ratio_d1",
    "matched_size_chg",
    "wap_ret_1_roll_mean_6",
    "wap_ret_1_roll_std_6",
    "spread_roll_mean_6",
    # cross-sectional (same date_id + seconds_in_bucket only)
    "signed_imb_cs_z",
    "spread_cs_z",
    "wap_ret_1_cs_rank",
    "wap_ret_1_cs_dm",
]


def build_features(df: pl.DataFrame) -> pl.DataFrame:
    """Return df sorted by (stock_id, date_id, seconds_in_bucket) with FEATURES added."""
    df = df.sort(["stock_id", "date_id", "seconds_in_bucket"])

    df = df.with_columns(
        pl.col("imbalance_size").log1p().alias("log_imbalance_size"),
        pl.col("matched_size").log1p().alias("log_matched_size"),
        (pl.col("bid_size") + pl.col("ask_size")).log1p().alias("log_book_size"),
        (pl.col("imbalance_size") / (pl.col("matched_size") + EPS)).alias("imb_ratio"),
        (
            pl.col("imbalance_size")
            * pl.col("imbalance_buy_sell_flag")
            / (pl.col("matched_size") + EPS)
        ).alias("signed_imb_ratio"),
        (
            (pl.col("imbalance_size") - pl.col("matched_size"))
            / (pl.col("imbalance_size") + pl.col("matched_size") + EPS)
        ).alias("imb_matched_diff_ratio"),
        (pl.col("ask_price") - pl.col("bid_price")).alias("spread"),
        (
            (pl.col("bid_size") - pl.col("ask_size"))
            / (pl.col("bid_size") + pl.col("ask_size") + EPS)
        ).alias("size_imb"),
        (pl.col("wap") - (pl.col("ask_price") + pl.col("bid_price")) / 2).alias(
            "wap_mid_diff"
        ),
        (pl.col("reference_price") - pl.col("wap")).alias("ref_wap_diff"),
        (pl.col("far_price") - pl.col("near_price")).alias("far_near_spread"),
        (pl.col("near_price") - pl.col("reference_price")).alias("near_ref_diff"),
    )

    df = df.with_columns(
        (pl.col("wap") / pl.col("wap").shift(1).over(_GRP) - 1).alias("wap_ret_1"),
        (pl.col("wap") / pl.col("wap").shift(3).over(_GRP) - 1).alias("wap_ret_3"),
        pl.col("signed_imb_ratio").shift(1).over(_GRP).alias("signed_imb_ratio_lag1"),
        (
            pl.col("signed_imb_ratio") - pl.col("signed_imb_ratio").shift(1).over(_GRP)
        ).alias("signed_imb_ratio_d1"),
        (
            pl.col("matched_size") / (pl.col("matched_size").shift(1).over(_GRP) + EPS)
            - 1
        ).alias("matched_size_chg"),
    )

    # Trailing rolling stats within the stock-day; windows never reach forward.
    df = df.with_columns(
        pl.col("wap_ret_1")
        .rolling_mean(window_size=6, min_samples=1)
        .over(_GRP)
        .alias("wap_ret_1_roll_mean_6"),
        pl.col("wap_ret_1")
        .rolling_std(window_size=6, min_samples=2)
        .over(_GRP)
        .alias("wap_ret_1_roll_std_6"),
        pl.col("spread")
        .rolling_mean(window_size=6, min_samples=1)
        .over(_GRP)
        .alias("spread_roll_mean_6"),
    )

    # Cross-sectional standardization across stocks at the same timestamp.
    df = df.with_columns(
        (
            (pl.col("signed_imb_ratio") - pl.col("signed_imb_ratio").mean().over(_CS))
            / (pl.col("signed_imb_ratio").std().over(_CS) + EPS)
        ).alias("signed_imb_cs_z"),
        (
            (pl.col("spread") - pl.col("spread").mean().over(_CS))
            / (pl.col("spread").std().over(_CS) + EPS)
        ).alias("spread_cs_z"),
        (
            pl.col("wap_ret_1").rank(method="average").over(_CS)
            / pl.col("wap_ret_1").count().over(_CS)
        ).alias("wap_ret_1_cs_rank"),
        (pl.col("wap_ret_1") - pl.col("wap_ret_1").mean().over(_CS)).alias(
            "wap_ret_1_cs_dm"
        ),
    )

    return df
