"""The Kaggle notebook recomputes features with a pandas mirror of the polars
pipeline. This test streams a synthetic day bucket-by-bucket exactly like the
inference API and checks the mirror's output matches build_features().

Precision matters here: training computes features on the float32-downcast
SCHEMA (src/tatc/data.py) while the Kaggle API serves float64 frames, so the
template downcasts each served batch to float32 before feature building. The
test feeds the polars side float32 (train path) and the pandas side float64
batches run through the template's downcast (inference path), then compares at
float32 -- no casting both sides to float64 first, which would mask the skew.
"""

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
    # train path: features on the native float32 frame
    day_pl = small_df.filter(pl.col("date_id") == 3)
    expected = build_features(day_pl).select(["row_id", *FEATURES]).sort("row_id")

    # inference path: the API serves float64 frames ...
    day_pd = day_pl.to_pandas()
    served_f64 = [c for c in day_pd.columns if day_pd[c].dtype == np.float32]
    day_pd[served_f64] = day_pd[served_f64].astype(np.float64)

    cache: list[pd.DataFrame] = []
    got_rows: list[pd.DataFrame] = []
    for sec in sorted(day_pd["seconds_in_bucket"].unique()):
        batch = day_pd[day_pd["seconds_in_bucket"] == sec]  # one API batch
        # ... and the template downcasts each batch back to float32
        batch = batch[template.INPUT_COLUMNS].copy()
        batch[template.FLOAT32_COLUMNS] = batch[template.FLOAT32_COLUMNS].astype(
            np.float32
        )
        cache.append(batch)
        feats = template.build_features_pd(pd.concat(cache, ignore_index=True))
        got_rows.append(feats[feats["seconds_in_bucket"] == sec])

    got = pd.concat(got_rows, ignore_index=True).sort_values("row_id").reset_index(drop=True)

    assert got["row_id"].tolist() == expected["row_id"].to_list()
    # Compare at float32, the precision the model is fed on both paths, and
    # strictly relatively: near-zero features (e.g. wap_mid_diff ~1e-7) are
    # where float64-computed inference visibly diverges from float32 training,
    # so a loose atol would mask exactly the skew this test exists to catch.
    # rtol allows the 1-2 ulp drift from pandas rolling/groupby internals
    # accumulating in float64 where polars stays in float32.
    np.testing.assert_allclose(
        got[FEATURES].to_numpy(dtype=np.float32),
        expected.select(FEATURES).to_numpy().astype(np.float32),
        rtol=1e-5,
        atol=1e-12,
        equal_nan=True,
    )
