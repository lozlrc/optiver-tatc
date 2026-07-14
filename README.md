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

- **Features (48, v2):** auction-imbalance ratios (`imbalance_size/matched_size`,
  signed and normalized variants, imbalance-vs-book-depth), bid-ask spread and
  WAP/mid dynamics, order-book pressure (micro-price dislocation, book position),
  far/near/reference dislocations vs WAP and mid, within-stock-day lags, returns
  (1/3/6-bucket and cumulative-since-open) and trailing rolling mean/std of
  returns, imbalance and spread, plus a cross-sectional block (z-scores, ranks,
  market return/dispersion) across stocks at the same timestamp — the target is
  index-relative, so that block carries most of the signal. Every feature uses
  only past-or-current information within its group, and nothing crosses days —
  enforced by property tests, not by convention. (v1 was 27 features; v2 adds 21
  microstructure/dynamics/cross-sectional features.)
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

- [x] Pipeline, tests (19 passing), and Kaggle submission template
- [x] Real-data run on the full competition `train.csv` (481 dates x ~200 stocks,
  5.24M labeled rows). Purged walk-forward CV (4 folds, pre-holdout dates only)
  and a final chronological 81-day holdout, before vs. after the v2 feature +
  tuning pass:

  | metric | v1 (27 feat, untuned) | v2 (48 feat, tuned) |
  |---|---|---|
  | purged CV MAE | 6.265 +/- 0.240 | 6.255 +/- 0.241 |
  | holdout MAE (81 dates) | 5.873 | 5.861 |
  | holdout zero-baseline MAE | 5.994 | 5.994 |
  | holdout improvement over zero | +2.0% | +2.2% |

  Honest read: the v2 pass (21 added microstructure / within-day-dynamics /
  cross-sectional features + a small purged-CV hyperparameter sweep) moved the
  offline metrics only marginally (CV -0.010, holdout -0.012). The CV folds
  turned out nearly insensitive to the LightGBM knobs — every config in the
  sweep landed within ~0.003 CV MAE — so the small gain is mostly from the
  features, not tuning. The model still captures only a modest edge over the
  zero-prediction baseline; the ~10% edge the leaderboard leaders reached (1st =
  5.403, ~top-25% ~5.46, zero-baseline ~5.99) came largely from online learning
  on `revealed_targets` and heterogeneous ensembles, neither of which this
  single offline LightGBM uses. The holdout is the tail of the training file,
  not the private-leaderboard period, so it is a directional offline check, not
  an LB-equivalent number.
- [ ] Calibration late-submissions of known public notebooks
- [ ] First real late submission

Earlier synthetic-only end-to-end numbers (plumbing proof, no bearing on the
leaderboard) are kept in git history; the "Synthetic data" section above still
describes that scaffolding.
