"""Kaggle inference notebook source for Optiver - Trading at the Close (late submission).

HOW TO USE (see also KAGGLE_HANDOFF.md):
  1. Do NOT create a fresh notebook. Fresh notebooks get the py3.12 image, where
     `optiver2023.make_env()` crashes with ModuleNotFoundError
     ('optiver2023.competition'). Instead open
     https://www.kaggle.com/code/sohier/optiver-2023-basic-submission-demo
     and click "Copy & Edit" -- the fork inherits the pinned py3.10 environment.
  2. Replace the notebook body with this file.
  3. Upload models/model.txt + models/features.json as a private Kaggle Dataset
     and attach it to the notebook; set MODEL_DIR below to its input path.
  4. Keep Internet OFF, Save Version (full run), then Submit.
  5. Late submissions show a PUBLIC score of 0.0000 -- expected. Only the
     private score is meaningful.

Inference strategy: the API serves one (date_id, seconds_in_bucket) batch at a
time. We cache all raw batches of the current day and recompute features on the
day-so-far frame with a pandas mirror of src/tatc/features.py (kept in sync by
tests/test_inference_parity.py). Because every feature is past-or-current within
the day, partial-day features equal full-day features -- max ~11k rows per
recompute, comfortably inside the API time budget.
"""

import json

import numpy as np
import pandas as pd

EPS = 1e-9

MODEL_DIR = "/kaggle/input/optiver-tatc-model"  # dataset with model.txt + features.json

# Raw inputs the feature pipeline needs from each served test batch.
INPUT_COLUMNS = [
    "row_id",
    "date_id",
    "stock_id",
    "seconds_in_bucket",
    "imbalance_size",
    "imbalance_buy_sell_flag",
    "reference_price",
    "matched_size",
    "far_price",
    "near_price",
    "bid_price",
    "bid_size",
    "ask_price",
    "ask_size",
    "wap",
]

# Training downcasts these to float32 (src/tatc/data.py SCHEMA) but the Kaggle
# API serves float64 frames. Each served batch is downcast before feature
# building so inference computes at the same precision as training; otherwise
# predictions can flip near LightGBM split thresholds.
FLOAT32_COLUMNS = [
    "imbalance_size",
    "reference_price",
    "matched_size",
    "far_price",
    "near_price",
    "bid_price",
    "bid_size",
    "ask_price",
    "ask_size",
    "wap",
]


def build_features_pd(day: pd.DataFrame) -> pd.DataFrame:
    """pandas mirror of tatc.features.build_features for a single day of raw rows.

    Must stay in sync with src/tatc/features.py -- tests/test_inference_parity.py
    enforces exact parity on synthetic data.
    """
    df = day.sort_values(["stock_id", "seconds_in_bucket"], kind="mergesort").reset_index(
        drop=True
    )

    mid = (df["ask_price"] + df["bid_price"]) / 2
    book = df["bid_size"] + df["ask_size"]

    df["log_imbalance_size"] = np.log1p(df["imbalance_size"])
    df["log_matched_size"] = np.log1p(df["matched_size"])
    df["log_book_size"] = np.log1p(book)
    df["imb_ratio"] = df["imbalance_size"] / (df["matched_size"] + EPS)
    df["signed_imb_ratio"] = (
        df["imbalance_size"] * df["imbalance_buy_sell_flag"] / (df["matched_size"] + EPS)
    )
    df["imb_matched_diff_ratio"] = (df["imbalance_size"] - df["matched_size"]) / (
        df["imbalance_size"] + df["matched_size"] + EPS
    )
    df["spread"] = df["ask_price"] - df["bid_price"]
    df["size_imb"] = (df["bid_size"] - df["ask_size"]) / (book + EPS)
    df["wap_mid_diff"] = df["wap"] - mid
    df["ref_wap_diff"] = df["reference_price"] - df["wap"]
    df["far_near_spread"] = df["far_price"] - df["near_price"]
    df["near_ref_diff"] = df["near_price"] - df["reference_price"]

    # v2 microstructure
    df["rel_spread"] = (df["ask_price"] - df["bid_price"]) / (mid + EPS)
    df["ref_mid_diff"] = df["reference_price"] - mid
    df["near_wap_diff"] = df["near_price"] - df["wap"]
    df["far_wap_diff"] = df["far_price"] - df["wap"]
    df["imb_depth_ratio"] = df["imbalance_size"] / (book + EPS)
    df["matched_depth_ratio"] = df["matched_size"] / (book + EPS)
    df["book_pressure"] = (df["wap"] - df["bid_price"]) / (
        df["ask_price"] - df["bid_price"] + EPS
    )
    df["micro_price_diff"] = (
        df["bid_price"] * df["ask_size"] + df["ask_price"] * df["bid_size"]
    ) / (book + EPS) - df["wap"]

    g = df.groupby("stock_id", sort=False)
    df["wap_ret_1"] = df["wap"] / g["wap"].shift(1) - 1
    df["wap_ret_3"] = df["wap"] / g["wap"].shift(3) - 1
    df["wap_ret_6"] = df["wap"] / g["wap"].shift(6) - 1
    df["cum_wap_ret"] = df["wap"] / g["wap"].transform("first") - 1
    df["signed_imb_ratio_lag1"] = g["signed_imb_ratio"].shift(1)
    df["signed_imb_ratio_d1"] = df["signed_imb_ratio"] - df["signed_imb_ratio_lag1"]
    df["log_imbalance_size_d1"] = df["log_imbalance_size"] - g["log_imbalance_size"].shift(1)
    df["matched_size_chg"] = df["matched_size"] / (g["matched_size"].shift(1) + EPS) - 1
    df["signed_imb_x_time"] = df["signed_imb_ratio"] * df["seconds_in_bucket"] / 540

    g2 = df.groupby("stock_id", sort=False)
    df["wap_ret_1_roll_mean_6"] = g2["wap_ret_1"].transform(
        lambda s: s.rolling(6, min_periods=1).mean()
    )
    df["wap_ret_1_roll_std_6"] = g2["wap_ret_1"].transform(
        lambda s: s.rolling(6, min_periods=2).std()
    )
    df["wap_ret_1_roll_std_12"] = g2["wap_ret_1"].transform(
        lambda s: s.rolling(12, min_periods=2).std()
    )
    df["signed_imb_ratio_roll_mean_6"] = g2["signed_imb_ratio"].transform(
        lambda s: s.rolling(6, min_periods=1).mean()
    )
    df["spread_roll_mean_6"] = g2["spread"].transform(
        lambda s: s.rolling(6, min_periods=1).mean()
    )
    df["spread_roll_std_6"] = g2["spread"].transform(
        lambda s: s.rolling(6, min_periods=2).std()
    )

    cs = df.groupby("seconds_in_bucket", sort=False)
    df["signed_imb_cs_z"] = (
        df["signed_imb_ratio"] - cs["signed_imb_ratio"].transform("mean")
    ) / (cs["signed_imb_ratio"].transform("std") + EPS)
    df["spread_cs_z"] = (df["spread"] - cs["spread"].transform("mean")) / (
        cs["spread"].transform("std") + EPS
    )
    df["wap_ret_1_cs_rank"] = cs["wap_ret_1"].rank(method="average") / cs[
        "wap_ret_1"
    ].transform("count")
    df["wap_ret_1_cs_dm"] = df["wap_ret_1"] - cs["wap_ret_1"].transform("mean")

    # v2 cross-sectional
    df["signed_imb_cs_rank"] = cs["signed_imb_ratio"].rank(method="average") / cs[
        "signed_imb_ratio"
    ].transform("count")
    df["imb_depth_ratio_cs_z"] = (
        df["imb_depth_ratio"] - cs["imb_depth_ratio"].transform("mean")
    ) / (cs["imb_depth_ratio"].transform("std") + EPS)
    df["wap_mid_diff_cs_z"] = (
        df["wap_mid_diff"] - cs["wap_mid_diff"].transform("mean")
    ) / (cs["wap_mid_diff"].transform("std") + EPS)
    df["size_imb_cs_z"] = (df["size_imb"] - cs["size_imb"].transform("mean")) / (
        cs["size_imb"].transform("std") + EPS
    )
    df["market_wap_ret"] = cs["wap_ret_1"].transform("mean")
    df["wap_ret_1_cs_std"] = cs["wap_ret_1"].transform("std")
    return df


def main() -> None:
    import lightgbm as lgb
    import optiver2023

    booster = lgb.Booster(model_file=f"{MODEL_DIR}/model.txt")
    with open(f"{MODEL_DIR}/features.json") as f:
        features = json.load(f)

    env = optiver2023.make_env()
    day_cache: list[pd.DataFrame] = []
    current_date = None

    for test, revealed_targets, sample_prediction in env.iter_test():
        date_id = int(test["date_id"].iloc[0])
        if date_id != current_date:
            day_cache, current_date = [], date_id
        batch = test[[c for c in INPUT_COLUMNS if c in test.columns]].copy()
        f32 = [c for c in FLOAT32_COLUMNS if c in batch.columns]
        batch[f32] = batch[f32].astype(np.float32)
        day_cache.append(batch)

        day = pd.concat(day_cache, ignore_index=True)
        feats = build_features_pd(day)

        sec = int(test["seconds_in_bucket"].iloc[0])
        current = feats[feats["seconds_in_bucket"] == sec]
        # align to the served row order (stock_id is unique within a timestamp)
        aligned = test[["stock_id"]].merge(current, on="stock_id", how="left")
        preds = booster.predict(aligned[features].to_numpy(dtype=np.float32))
        sample_prediction["target"] = np.nan_to_num(preds, nan=0.0)
        env.predict(sample_prediction)


if __name__ == "__main__":
    main()
