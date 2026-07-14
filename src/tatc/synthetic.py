"""Synthetic replica of the competition training data.

This is SCAFFOLDING, not a claim about real market behaviour: it reproduces the
exact train.csv schema (columns, dtypes, null pattern, magnitudes) so the whole
pipeline can be developed and tested without the 611MB competition download.

A weak signal is planted on purpose: each stock's next-bucket WAP return gets a
small drift proportional to its current signed auction-imbalance ratio
(imbalance_size / matched_size * flag). Since the target is the 60s forward
index-relative WAP return, features that read the imbalance state genuinely
predict the synthetic target, which lets the end-to-end test assert that the
trained model beats a zero-prediction baseline for a real reason.

Approximate real-data conventions mirrored here:
  * prices normalized to ~1.0; target in basis points
  * far_price / near_price null before seconds_in_bucket 300
  * time_id increments once per (date_id, seconds_in_bucket) pair
  * row_id = "{date_id}_{seconds_in_bucket}_{stock_id}"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from tatc.data import SCHEMA

N_BUCKETS = 55  # seconds_in_bucket 0..540 step 10
_TARGET_HORIZON = 6  # 60 seconds = 6 buckets
_KAPPA = 1.5e-3  # planted drift per unit of signed imbalance ratio


def generate(n_dates: int = 60, n_stocks: int = 50, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t_ext = N_BUCKETS + _TARGET_HORIZON  # extra buckets so tail rows get targets
    frames: list[pl.DataFrame] = []

    for d in range(n_dates):
        s = n_stocks
        sigma = np.exp(rng.normal(np.log(3.5e-4), 0.3, size=(s, 1)))

        # Persistent buy/sell imbalance flag in {-1, 0, 1}.
        flags = np.empty((s, t_ext), dtype=np.int8)
        flags[:, 0] = rng.choice([-1, 0, 1], size=s, p=[0.4, 0.2, 0.4])
        for t in range(1, t_ext):
            redraw = rng.random(s) > 0.75
            flags[:, t] = np.where(
                redraw, rng.choice([-1, 0, 1], size=s, p=[0.4, 0.2, 0.4]), flags[:, t - 1]
            )

        stock_scale = np.exp(rng.normal(0.0, 0.8, size=(s, 1)))
        imb_size = np.exp(rng.normal(13.5, 1.2, size=(s, t_ext))) * stock_scale
        matched = (
            np.exp(rng.normal(15.5, 1.0, size=(s, 1)))
            * stock_scale
            * (0.5 + np.arange(t_ext) / N_BUCKETS)
            * np.exp(rng.normal(0.0, 0.15, size=(s, t_ext)))
        )
        signed_ratio = np.clip(imb_size / matched, 0.0, 2.0) * flags

        # WAP path: noise + planted drift from the previous bucket's imbalance.
        rets = sigma * rng.standard_normal((s, t_ext))
        rets[:, 1:] += _KAPPA * signed_ratio[:, :-1]
        rets[:, 0] = 0.0
        wap = np.cumprod(1.0 + rets, axis=1)
        index = wap.mean(axis=0)

        h = _TARGET_HORIZON
        target = 1e4 * (
            wap[:, h:] / wap[:, :-h] - (index[h:] / index[:-h])[None, :]
        )  # (s, N_BUCKETS + ...); keep first N_BUCKETS columns below

        wap = wap[:, :N_BUCKETS]
        flags = flags[:, :N_BUCKETS]
        imb_size = imb_size[:, :N_BUCKETS]
        matched = matched[:, :N_BUCKETS]
        target = target[:, :N_BUCKETS]

        half_spread = wap * np.exp(rng.normal(np.log(2e-4), 0.4, size=(s, N_BUCKETS))) / 2
        bid = wap - half_spread * rng.uniform(0.5, 1.5, size=(s, N_BUCKETS))
        ask = wap + half_spread * rng.uniform(0.5, 1.5, size=(s, N_BUCKETS))
        ref = np.clip(wap + rng.normal(0.0, 1e-4, size=(s, N_BUCKETS)), bid, ask)

        near = wap * (1.0 + rng.normal(0.0, 3e-4, size=(s, N_BUCKETS)))
        far = near * (1.0 + rng.normal(0.0, 8e-4, size=(s, N_BUCKETS)))
        pre_300 = (np.arange(N_BUCKETS) * 10 < 300)[None, :]
        near = np.where(pre_300, np.nan, near)
        far = np.where(pre_300, np.nan, far)

        bid_size = np.exp(rng.normal(10.0, 1.0, size=(s, N_BUCKETS)))
        ask_size = np.exp(rng.normal(10.0, 1.0, size=(s, N_BUCKETS)))

        stock_ids = np.repeat(np.arange(s), N_BUCKETS)
        seconds = np.tile(np.arange(N_BUCKETS) * 10, s)
        frames.append(
            pl.DataFrame(
                {
                    "stock_id": stock_ids,
                    "date_id": np.full(s * N_BUCKETS, d),
                    "seconds_in_bucket": seconds,
                    "imbalance_size": imb_size.ravel(),
                    "imbalance_buy_sell_flag": flags.ravel(),
                    "reference_price": ref.ravel(),
                    "matched_size": matched.ravel(),
                    "far_price": far.ravel(),
                    "near_price": near.ravel(),
                    "bid_price": bid.ravel(),
                    "bid_size": bid_size.ravel(),
                    "ask_price": ask.ravel(),
                    "ask_size": ask_size.ravel(),
                    "wap": wap.ravel(),
                    "target": target.ravel(),
                    "time_id": d * N_BUCKETS + seconds // 10,
                    "row_id": [
                        f"{d}_{sec}_{st}"
                        for st, sec in zip(stock_ids.tolist(), seconds.tolist())
                    ],
                }
            )
        )

    df = pl.concat(frames)
    # Match the real file: NaN-marked missing values become proper nulls.
    df = df.with_columns(
        pl.col("far_price").fill_nan(None),
        pl.col("near_price").fill_nan(None),
    )
    df = df.cast(SCHEMA).sort(["date_id", "seconds_in_bucket", "stock_id"])
    return df.select(list(SCHEMA))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-dates", type=int, default=60)
    parser.add_argument("--n-stocks", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--out", type=Path, default=Path("data/synthetic/train.parquet")
    )
    args = parser.parse_args()

    df = generate(args.n_dates, args.n_stocks, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(args.out, compression="zstd")
    print(f"wrote {df.height:,} rows ({args.n_dates} dates x {args.n_stocks} stocks) -> {args.out}")


if __name__ == "__main__":
    main()
