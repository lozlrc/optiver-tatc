"""Schema definitions and data loading for the Optiver Trading at the Close dataset.

train.csv layout (one row per stock per 10-second auction bucket):
    ~5.24M rows = 481 date_ids x ~200 stocks x 55 buckets (seconds 0..540).
far_price / near_price are null before seconds_in_bucket == 300, and a handful
of target values are null in the real file.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

# Exact train.csv columns, downcast where lossless enough for feature work.
# Prices are normalized to ~1.0 so float32 keeps ~1e-7 absolute resolution;
# sizes are USD notionals where float32's ~7 significant digits are ample.
SCHEMA: dict[str, pl.DataType] = {
    "stock_id": pl.Int16,
    "date_id": pl.Int16,
    "seconds_in_bucket": pl.Int16,
    "imbalance_size": pl.Float32,
    "imbalance_buy_sell_flag": pl.Int8,
    "reference_price": pl.Float32,
    "matched_size": pl.Float32,
    "far_price": pl.Float32,
    "near_price": pl.Float32,
    "bid_price": pl.Float32,
    "bid_size": pl.Float32,
    "ask_price": pl.Float32,
    "ask_size": pl.Float32,
    "wap": pl.Float32,
    "target": pl.Float32,
    "time_id": pl.Int32,
    "row_id": pl.Utf8,
}

RAW_COLUMNS: list[str] = list(SCHEMA)

# Columns the inference API serves (train columns minus target; the served test
# frames also carry an extra `currently_scored` flag we never rely on).
API_INPUT_COLUMNS: list[str] = [c for c in RAW_COLUMNS if c != "target"]


def convert_csv_to_parquet(csv_path: Path, parquet_path: Path) -> None:
    """Stream-convert train.csv to a zstd parquet with the downcast schema."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    (
        pl.scan_csv(csv_path, schema_overrides=SCHEMA)
        .sink_parquet(parquet_path, compression="zstd")
    )


def load_train(data_dir: Path | str, drop_null_target: bool = True) -> pl.DataFrame:
    """Load training data, preferring real competition data over the synthetic replica.

    Resolution order:
      1. data/raw/train.parquet (cached conversion)
      2. data/raw/train.csv     (converted to parquet on first use)
      3. data/synthetic/train.parquet (synthetic scaffolding, see tatc.synthetic)
    """
    data_dir = Path(data_dir)
    raw_parquet = data_dir / "raw" / "train.parquet"
    raw_csv = data_dir / "raw" / "train.csv"
    synthetic = data_dir / "synthetic" / "train.parquet"

    if raw_parquet.exists():
        df = pl.read_parquet(raw_parquet)
    elif raw_csv.exists():
        convert_csv_to_parquet(raw_csv, raw_parquet)
        df = pl.read_parquet(raw_parquet)
    elif synthetic.exists():
        print(f"[tatc] real data not found, using synthetic replica: {synthetic}")
        df = pl.read_parquet(synthetic)
    else:
        raise FileNotFoundError(
            f"No training data under {data_dir}. Run scripts/download_data.sh for the "
            "real data (see KAGGLE_HANDOFF.md) or scripts/make_synthetic.py for the "
            "synthetic replica."
        )

    if drop_null_target:
        df = df.filter(pl.col("target").is_not_null() & pl.col("target").is_not_nan())
    return df
