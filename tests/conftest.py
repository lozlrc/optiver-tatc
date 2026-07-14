import polars as pl
import pytest

from tatc.synthetic import generate


@pytest.fixture(scope="session")
def small_df() -> pl.DataFrame:
    return generate(n_dates=8, n_stocks=10, seed=42)
