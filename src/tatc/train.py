"""Train the LightGBM baseline with purged walk-forward CV.

Usage:
    uv run tatc-train [--data-dir data] [--out-dir models] [--n-folds 4] [--embargo 3]

Outputs under --out-dir:
    model.txt        final booster trained on all dates (for the Kaggle notebook)
    features.json    feature list the model expects, in order
    importance.csv   gain/split importance of the final model
    cv_report.json   per-fold and holdout MAE numbers
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from tatc.cv import Fold, holdout_split, split_frame, walk_forward_splits
from tatc.data import load_train
from tatc.features import FEATURES, build_features
from tatc.metrics import mae, zero_baseline_mae

# Tuned on the purged pre-holdout folds (small grid over learning_rate,
# num_leaves, min_data_in_leaf, feature_fraction, lambda_l1/l2). The folds turned
# out nearly insensitive to these knobs -- every config landed within ~0.003 CV
# MAE of the others -- so this is the marginal CV winner, not a large lever.
DEFAULT_PARAMS: dict = {
    "objective": "mae",
    "learning_rate": 0.02,
    "num_leaves": 127,
    "min_data_in_leaf": 300,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l1": 0.5,
    "lambda_l2": 1.5,
    "verbosity": -1,
    "seed": 42,
}


def to_xy(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = df.select(FEATURES).to_numpy().astype(np.float32)
    y = df["target"].to_numpy().astype(np.float32)
    return x, y


def load_features(data_dir: Path | str) -> pl.DataFrame:
    """Load training data, build features on the FULL frame, then drop unlabeled rows.

    The Kaggle inference path computes features over every served row, so training
    must too: dropping null-target rows before build_features() would punch holes
    into the lag/rolling/cross-sectional windows and skew train vs. inference
    features (real train.csv has null targets; the synthetic replica does not).
    """
    df = load_train(data_dir, drop_null_target=False)
    df = build_features(df)
    return df.filter(pl.col("target").is_not_null() & pl.col("target").is_not_nan())


def fit_fold(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    params: dict,
    num_boost_round: int,
    early_stopping_rounds: int,
) -> tuple[lgb.Booster, float]:
    x_tr, y_tr = to_xy(train_df)
    x_va, y_va = to_xy(val_df)
    dtrain = lgb.Dataset(x_tr, y_tr, feature_name=FEATURES)
    dval = lgb.Dataset(x_va, y_va, reference=dtrain)
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dval],
        callbacks=[
            lgb.early_stopping(early_stopping_rounds, verbose=False),
            lgb.log_evaluation(0),
        ],
    )
    fold_mae = mae(y_va, booster.predict(x_va, num_iteration=booster.best_iteration))
    return booster, fold_mae


def run(
    data_dir: Path,
    out_dir: Path,
    n_folds: int = 4,
    embargo: int = 3,
    val_size: int | None = None,
    num_boost_round: int = 2000,
    early_stopping_rounds: int = 100,
    params: dict | None = None,
) -> dict:
    params = {**DEFAULT_PARAMS, **(params or {})}
    df = load_features(data_dir)
    dates = df["date_id"].unique().sort().to_numpy()
    print(f"loaded {df.height:,} rows, {len(dates)} dates, {len(FEATURES)} features")

    # Carve out the final chronological holdout (~400/81 pattern) first so that
    # nothing below — including the iteration-count selection — sees its dates.
    ho = holdout_split(dates, embargo=embargo)

    # Purged walk-forward CV over pre-holdout dates only: measures generalization
    # and picks the iteration count without touching the holdout period.
    folds = walk_forward_splits(
        ho.train_dates, n_folds=n_folds, val_size=val_size, embargo=embargo
    )
    fold_maes: list[float] = []
    best_iters: list[int] = []
    for i, fold in enumerate(folds):
        train_df, val_df = split_frame(df, fold)
        booster, fold_mae = fit_fold(
            train_df, val_df, params, num_boost_round, early_stopping_rounds
        )
        fold_maes.append(fold_mae)
        best_iters.append(booster.best_iteration)
        print(
            f"fold {i}: train dates [{fold.train_dates[0]}..{fold.train_dates[-1]}] "
            f"val [{fold.val_dates[0]}..{fold.val_dates[-1]}] "
            f"best_iter={booster.best_iteration} mae={fold_mae:.4f}"
        )
    cv_mean, cv_std = float(np.mean(fold_maes)), float(np.std(fold_maes))
    n_rounds = int(np.mean(best_iters))
    print(f"cv mae: {cv_mean:.4f} +/- {cv_std:.4f} (n_rounds={n_rounds})")

    # Holdout evaluation: train without peeking, using the CV-selected
    # iteration count instead of early stopping.
    ho_train, ho_val = split_frame(df, ho)
    x_tr, y_tr = to_xy(ho_train)
    x_ho, y_ho = to_xy(ho_val)
    booster = lgb.train(
        params, lgb.Dataset(x_tr, y_tr, feature_name=FEATURES), num_boost_round=n_rounds
    )
    holdout_mae = mae(y_ho, booster.predict(x_ho))
    zero_mae = zero_baseline_mae(y_ho)
    print(
        f"holdout ({len(ho.val_dates)} dates): mae={holdout_mae:.4f} "
        f"zero-baseline={zero_mae:.4f} "
        f"improvement={100 * (1 - holdout_mae / zero_mae):.1f}%"
    )

    # Submission model: refit on every date, slightly longer to match more data.
    x_all, y_all = to_xy(df)
    final = lgb.train(
        params,
        lgb.Dataset(x_all, y_all, feature_name=FEATURES),
        num_boost_round=max(1, int(n_rounds * 1.1)),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    final.save_model(out_dir / "model.txt")
    (out_dir / "features.json").write_text(json.dumps(FEATURES, indent=2))
    pl.DataFrame(
        {
            "feature": FEATURES,
            "gain": final.feature_importance("gain"),
            "split": final.feature_importance("split"),
        }
    ).sort("gain", descending=True).write_csv(out_dir / "importance.csv")

    report = {
        "n_rows": df.height,
        "n_dates": len(dates),
        "n_features": len(FEATURES),
        "fold_maes": fold_maes,
        "cv_mae_mean": cv_mean,
        "cv_mae_std": cv_std,
        "cv_val_date_ranges": [
            [int(f.val_dates[0]), int(f.val_dates[-1])] for f in folds
        ],
        "holdout_val_date_range": [int(ho.val_dates[0]), int(ho.val_dates[-1])],
        "embargo": embargo,
        "n_rounds": n_rounds,
        "holdout_mae": holdout_mae,
        "holdout_zero_baseline_mae": zero_mae,
        "params": params,
    }
    (out_dir / "cv_report.json").write_text(json.dumps(report, indent=2))
    print(f"artifacts written to {out_dir}/")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    parser.add_argument("--n-folds", type=int, default=4)
    parser.add_argument("--embargo", type=int, default=3)
    parser.add_argument("--val-size", type=int, default=None)
    parser.add_argument("--num-boost-round", type=int, default=2000)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    args = parser.parse_args()
    run(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        n_folds=args.n_folds,
        embargo=args.embargo,
        val_size=args.val_size,
        num_boost_round=args.num_boost_round,
        early_stopping_rounds=args.early_stopping_rounds,
    )


if __name__ == "__main__":
    main()
