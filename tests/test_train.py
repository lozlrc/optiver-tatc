"""Train-path regression tests: the frame fed to the model must carry the same
features the inference path would compute."""

import numpy as np
import polars as pl

from tatc.features import FEATURES, build_features
from tatc.train import load_features


def test_features_built_on_full_frame_despite_null_targets(tmp_path, small_df):
    """Real train.csv has null targets sprinkled through the day. Knock one
    mid-day bucket out for one stock: every remaining row's features must match
    the inference path, which computes on the full frame. (Dropping null-target
    rows before build_features would shift that stock-day's lag/rolling windows
    and the timestamp's cross-sectional stats.)"""
    hole = (
        (pl.col("stock_id") == 2)
        & (pl.col("date_id") == 3)
        & (pl.col("seconds_in_bucket") == 250)
    )
    holed = small_df.with_columns(
        pl.when(hole).then(None).otherwise(pl.col("target")).alias("target")
    )
    syn_dir = tmp_path / "synthetic"
    syn_dir.mkdir(parents=True)
    holed.write_parquet(syn_dir / "train.parquet")

    got = load_features(tmp_path).sort("row_id")

    # Inference path: features over the full frame, then keep the labeled rows.
    expected = (
        build_features(holed)
        .filter(pl.col("target").is_not_null() & pl.col("target").is_not_nan())
        .sort("row_id")
    )

    assert got.height == small_df.height - 1
    assert got["row_id"].to_list() == expected["row_id"].to_list()
    np.testing.assert_array_equal(
        got.select(FEATURES).to_numpy(), expected.select(FEATURES).to_numpy()
    )
