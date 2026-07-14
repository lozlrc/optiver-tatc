"""End-to-end smoke test on the synthetic replica: the full pipeline must run
and the model must beat a zero-prediction baseline on the planted signal."""

import json
from pathlib import Path

from tatc.features import FEATURES
from tatc.synthetic import generate
from tatc.train import run


def test_pipeline_beats_zero_baseline(tmp_path: Path):
    syn_dir = tmp_path / "synthetic"
    syn_dir.mkdir(parents=True)
    generate(n_dates=20, n_stocks=15, seed=5).write_parquet(syn_dir / "train.parquet")

    report = run(
        data_dir=tmp_path,
        out_dir=tmp_path / "models",
        n_folds=3,
        embargo=2,
        num_boost_round=300,
        early_stopping_rounds=30,
    )

    # planted imbalance signal is strong enough that 5% is a conservative bar
    assert report["holdout_mae"] < 0.95 * report["holdout_zero_baseline_mae"]
    assert len(report["fold_maes"]) == 3

    # holdout hygiene: iteration-count selection must never see holdout dates,
    # so every CV validation block ends before the embargoed holdout period
    max_cv_val_date = max(hi for _, hi in report["cv_val_date_ranges"])
    holdout_start = report["holdout_val_date_range"][0]
    assert max_cv_val_date < holdout_start - report["embargo"]

    out = tmp_path / "models"
    assert (out / "model.txt").exists()
    assert json.loads((out / "features.json").read_text()) == FEATURES
    assert (out / "importance.csv").exists()
    assert (out / "cv_report.json").exists()
