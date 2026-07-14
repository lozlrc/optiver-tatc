# optiver-tatc

Late-submission project for the Kaggle competition
[Optiver - Trading at the Close](https://www.kaggle.com/competitions/optiver-trading-at-the-close):
predict the 60-second forward index-relative WAP return (in basis points) for
~200 NASDAQ stocks during the closing auction, scored by MAE.

The competition is closed (3,225 teams), but late submissions still return a
private-leaderboard score. Goal: a single LightGBM with careful features scoring
**~5.48–5.53 private MAE**, which would have placed around the top 25%. For
scale: 1st place scored 5.4030, and the winner's ablation shows a single
CatBoost with strong features (no online learning) at 5.4523.

## Quickstart

```sh
uv sync

# without the real data: synthetic replica (see below)
uv run tatc-make-synthetic
uv run tatc-train

# with the real data (needs Kaggle credentials, see KAGGLE_HANDOFF.md)
./scripts/download_data.sh
uv run tatc-train

uv run pytest
```

## Layout

```
src/tatc/
  data.py       exact train.csv schema, CSV->parquet conversion, loader
  features.py   v1 feature pipeline (polars), strictly leak-free
  cv.py         purged walk-forward CV over date_id + final chronological holdout
  train.py      LightGBM training, CV report, model artifacts
  metrics.py    MAE + zero-prediction baseline
  synthetic.py  synthetic data replica with a planted signal
scripts/        download_data.sh, make_synthetic.py
notebooks/      submission_template.py (Kaggle inference notebook source)
tests/          leakage, CV, schema, inference-parity, and e2e tests
```

## Method

- **Features (27):** auction-imbalance ratios (`imbalance_size/matched_size`,
  signed and normalized variants), bid-ask spread and WAP/mid dynamics, size
  imbalance, far/near/reference price spreads, within-stock-day lags and
  trailing rolling stats, and cross-sectional z-scores/ranks across stocks at
  the same timestamp. Every feature uses only past-or-current information
  within its group — enforced by tests, not by convention.
- **Validation:** purged walk-forward CV over `date_id` (expanding train
  window, 3-day embargo, tail validation blocks), plus a final chronological
  holdout mirroring the competition's ~400/81-day split. The holdout is carved
  out first and the CV folds run only over the dates before it, so nothing —
  including iteration-count selection — ever sees the holdout period. No
  shuffled CV anywhere.
- **Model:** single LightGBM, MAE objective, early stopping on the purged
  folds; the CV-selected iteration count is reused for the holdout evaluation
  and the final refit on all dates.
- **Inference:** the Kaggle API serves one `(date_id, seconds_in_bucket)` batch
  at a time. The notebook downcasts each served batch to the float32 training
  schema, caches the raw day-so-far rows, and recomputes features with a pandas
  mirror of the polars pipeline; `tests/test_inference_parity.py` keeps the two
  implementations in sync by streaming a synthetic day through the mirror
  bucket-by-bucket and comparing at float32 precision.

## Synthetic data

`tatc.synthetic` generates a statistically plausible replica of the exact
train.csv schema (60 dates x 50 stocks x 55 buckets by default): normalized
prices around 1.0, autocorrelated per-stock WAP paths, lognormal sizes,
persistent imbalance flags, far/near prices null before 300s. A weak signal is
planted (next-bucket WAP drift proportional to the signed imbalance ratio) so
the pipeline provably learns something end-to-end. **It is scaffolding for
development and testing — none of the numbers below transfer to the real data.**

## Status

- [x] Pipeline, tests (15 passing), and Kaggle submission template
- [x] End-to-end run on synthetic data (60 dates x 50 stocks, 165,000 rows):

  | metric | value |
  |---|---|
  | purged CV MAE (4 folds, pre-holdout dates only) | 17.70 +/- 0.88 |
  | holdout MAE (10 dates) | 18.38 |
  | zero-prediction baseline | 22.99 |
  | improvement over baseline | 20.1% |

  Feature importance is dominated by the signed-imbalance features, i.e. the
  model recovers exactly the planted signal. These numbers validate the
  plumbing only; they say nothing about leaderboard performance.
- [ ] Real-data download + training (blocked on Kaggle credentials,
  see `KAGGLE_HANDOFF.md`)
- [ ] Calibration late-submissions of known public notebooks
- [ ] First real late submission
