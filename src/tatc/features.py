"""Feature engineering (v2) for the closing-auction prediction task.

Design constraints:
  * Every feature for a row at (date_id, seconds_in_bucket) uses only information
    from the same stock-day at the same or earlier buckets, or from other stocks
    at exactly the same (date_id, seconds_in_bucket). This matches what the
    Kaggle inference API exposes at prediction time, so features computed on a
    day truncated at bucket t are bit-identical to the full-day computation
    (enforced by tests/test_features.py).
  * No feature reaches across days. The inference notebook processes one auction
    day at a time with a fresh cache, so every feature must be reconstructible
    from a single day's rows. That deliberately excludes cross-day / revealed-
    target rolling stats (a known winner lever) — they cannot be mirrored leak
    free in the single-day inference path, so they stay out.
  * notebooks/submission_template.py carries a pandas mirror of this pipeline
    for the pinned Kaggle image; tests/test_inference_parity.py keeps the two
    implementations in sync.

v2 over v1: deeper instantaneous microstructure (micro-price dislocation, book
position, imbalance-vs-depth ratios, near/far/reference dislocations vs wap),
more within-stock-day dynamics (60s momentum, cumulative auction return, rolling
imbalance and volatility), a richer cross-sectional block (ranks/z-scores/
dispersion across stocks at the same timestamp), and one time-weighted imbalance
interaction. The target is index-relative, so the cross-sectional block carries
most of the new signal.
"""

from __future__ import annotations

import polars as pl

EPS = 1e-9

# Groupings: within-stock-day time series vs. cross-sectional snapshot.
_GRP = ["stock_id", "date_id"]
_CS = ["date_id", "seconds_in_bucket"]

# Cross-sectional features: computed across stocks at the same (date_id,
# seconds_in_bucket). Kept as an explicit list so the leakage test knows exactly
# which features may move when another stock's book at the same timestamp moves.
CS_FEATURES: list[str] = [
    "signed_imb_cs_z",
    "spread_cs_z",
    "wap_ret_1_cs_rank",
    "wap_ret_1_cs_dm",
    "signed_imb_cs_rank",
    "imb_depth_ratio_cs_z",
    "wap_mid_diff_cs_z",
    "size_imb_cs_z",
    "market_wap_ret",
    "wap_ret_1_cs_std",
]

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
    # deeper instantaneous microstructure (v2)
    "rel_spread",
    "ref_mid_diff",
    "near_wap_diff",
    "far_wap_diff",
    "imb_depth_ratio",
    "matched_depth_ratio",
    "book_pressure",
    "micro_price_diff",
    "signed_imb_x_time",
    # within stock-day dynamics (strictly past-or-current)
    "wap_ret_1",
    "wap_ret_3",
    "wap_ret_6",
    "cum_wap_ret",
    "signed_imb_ratio_lag1",
    "signed_imb_ratio_d1",
    "log_imbalance_size_d1",
    "matched_size_chg",
    "wap_ret_1_roll_mean_6",
    "wap_ret_1_roll_std_6",
    "wap_ret_1_roll_std_12",
    "signed_imb_ratio_roll_mean_6",
    "spread_roll_mean_6",
    "spread_roll_std_6",
    # cross-sectional (same date_id + seconds_in_bucket only)
    *CS_FEATURES,
]


def build_features(df: pl.DataFrame) -> pl.DataFrame:
    """Return df sorted by (stock_id, date_id, seconds_in_bucket) with FEATURES added."""
    df = df.sort(["stock_id", "date_id", "seconds_in_bucket"])

    mid = (pl.col("ask_price") + pl.col("bid_price")) / 2
    book = pl.col("bid_size") + pl.col("ask_size")

    # Instantaneous state derived from the current row only.
    df = df.with_columns(
        pl.col("imbalance_size").log1p().alias("log_imbalance_size"),
        pl.col("matched_size").log1p().alias("log_matched_size"),
        book.log1p().alias("log_book_size"),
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
        (pl.col("wap") - mid).alias("wap_mid_diff"),
        (pl.col("reference_price") - pl.col("wap")).alias("ref_wap_diff"),
        (pl.col("far_price") - pl.col("near_price")).alias("far_near_spread"),
        (pl.col("near_price") - pl.col("reference_price")).alias("near_ref_diff"),
        # v2 microstructure
        ((pl.col("ask_price") - pl.col("bid_price")) / (mid + EPS)).alias("rel_spread"),
        (pl.col("reference_price") - mid).alias("ref_mid_diff"),
        (pl.col("near_price") - pl.col("wap")).alias("near_wap_diff"),
        (pl.col("far_price") - pl.col("wap")).alias("far_wap_diff"),
        (pl.col("imbalance_size") / (book + EPS)).alias("imb_depth_ratio"),
        (pl.col("matched_size") / (book + EPS)).alias("matched_depth_ratio"),
        ((pl.col("wap") - pl.col("bid_price")) / (pl.col("ask_price") - pl.col("bid_price") + EPS)).alias(
            "book_pressure"
        ),
        (
            (pl.col("bid_price") * pl.col("ask_size") + pl.col("ask_price") * pl.col("bid_size"))
            / (book + EPS)
            - pl.col("wap")
        ).alias("micro_price_diff"),
    )

    # Within stock-day dynamics: shifts, diffs, cumulative-since-open.
    df = df.with_columns(
        (pl.col("wap") / pl.col("wap").shift(1).over(_GRP) - 1).alias("wap_ret_1"),
        (pl.col("wap") / pl.col("wap").shift(3).over(_GRP) - 1).alias("wap_ret_3"),
        (pl.col("wap") / pl.col("wap").shift(6).over(_GRP) - 1).alias("wap_ret_6"),
        (pl.col("wap") / pl.col("wap").first().over(_GRP) - 1).alias("cum_wap_ret"),
        pl.col("signed_imb_ratio").shift(1).over(_GRP).alias("signed_imb_ratio_lag1"),
        (
            pl.col("signed_imb_ratio") - pl.col("signed_imb_ratio").shift(1).over(_GRP)
        ).alias("signed_imb_ratio_d1"),
        (
            pl.col("log_imbalance_size") - pl.col("log_imbalance_size").shift(1).over(_GRP)
        ).alias("log_imbalance_size_d1"),
        (
            pl.col("matched_size") / (pl.col("matched_size").shift(1).over(_GRP) + EPS)
            - 1
        ).alias("matched_size_chg"),
        (pl.col("signed_imb_ratio") * pl.col("seconds_in_bucket") / 540).alias(
            "signed_imb_x_time"
        ),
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
        pl.col("wap_ret_1")
        .rolling_std(window_size=12, min_samples=2)
        .over(_GRP)
        .alias("wap_ret_1_roll_std_12"),
        pl.col("signed_imb_ratio")
        .rolling_mean(window_size=6, min_samples=1)
        .over(_GRP)
        .alias("signed_imb_ratio_roll_mean_6"),
        pl.col("spread")
        .rolling_mean(window_size=6, min_samples=1)
        .over(_GRP)
        .alias("spread_roll_mean_6"),
        pl.col("spread")
        .rolling_std(window_size=6, min_samples=2)
        .over(_GRP)
        .alias("spread_roll_std_6"),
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
        # v2 cross-sectional
        (
            pl.col("signed_imb_ratio").rank(method="average").over(_CS)
            / pl.col("signed_imb_ratio").count().over(_CS)
        ).alias("signed_imb_cs_rank"),
        (
            (pl.col("imb_depth_ratio") - pl.col("imb_depth_ratio").mean().over(_CS))
            / (pl.col("imb_depth_ratio").std().over(_CS) + EPS)
        ).alias("imb_depth_ratio_cs_z"),
        (
            (pl.col("wap_mid_diff") - pl.col("wap_mid_diff").mean().over(_CS))
            / (pl.col("wap_mid_diff").std().over(_CS) + EPS)
        ).alias("wap_mid_diff_cs_z"),
        (
            (pl.col("size_imb") - pl.col("size_imb").mean().over(_CS))
            / (pl.col("size_imb").std().over(_CS) + EPS)
        ).alias("size_imb_cs_z"),
        pl.col("wap_ret_1").mean().over(_CS).alias("market_wap_ret"),
        pl.col("wap_ret_1").std().over(_CS).alias("wap_ret_1_cs_std"),
    )

    return df
