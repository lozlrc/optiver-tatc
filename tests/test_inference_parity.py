"""The Kaggle notebook recomputes features with a pandas mirror of the polars
pipeline. This test streams a synthetic day bucket-by-bucket exactly like the
inference API and checks the mirror's output matches build_features()."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from tatc.features import FEATURES, build_features

_TEMPLATE = Path(__file__).parent.parent / "notebooks" / "submission_template.py"
_spec = importlib.util.spec_from_file_location("submission_template", _TEMPLATE)
template = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(template)


def test_streaming_pandas_features_match_polars(small_df: pl.DataFrame):
    # compute in float64 on both sides so any mismatch is logic, not precision
    day_pl = small_df.filter(pl.col("date_id") == 3).with_columns(
        pl.col(c).cast(pl.Float64) for c, t in small_df.schema.items() if t.is_float()
    )
    expected = build_features(day_pl).select(["row_id", *FEATURES]).sort("row_id")

    day_pd = day_pl.to_pandas()
    cache: list[pd.DataFrame] = []
    got_rows: list[pd.DataFrame] = []
    for sec in sorted(day_pd["seconds_in_bucket"].unique()):
        batch = day_pd[day_pd["seconds_in_bucket"] == sec]  # one API batch
        cache.append(batch[template.INPUT_COLUMNS])
        feats = template.build_features_pd(pd.concat(cache, ignore_index=True))
        got_rows.append(feats[feats["seconds_in_bucket"] == sec])

    got = pd.concat(got_rows, ignore_index=True).sort_values("row_id").reset_index(drop=True)

    assert got["row_id"].tolist() == expected["row_id"].to_list()
    np.testing.assert_allclose(
        got[FEATURES].to_numpy(dtype=np.float64),
        expected.select(FEATURES).to_numpy().astype(np.float64),
        rtol=1e-9,
        atol=1e-12,
        equal_nan=True,
    )
