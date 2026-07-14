from pathlib import Path

import polars as pl

from tatc.data import RAW_COLUMNS, SCHEMA, convert_csv_to_parquet, load_train

CSV_ROWS = """\
stock_id,date_id,seconds_in_bucket,imbalance_size,imbalance_buy_sell_flag,reference_price,matched_size,far_price,near_price,bid_price,bid_size,ask_price,ask_size,wap,target,time_id,row_id
0,0,0,3180602.69,1,0.999812,13380276.64,,,0.999812,60651.5,1.000026,8493.03,1.0,-3.029704,0,0_0_0
1,0,0,166603.91,-1,0.999896,1642214.25,,,0.999896,3233.04,1.000660,20605.09,0.999896,-5.519986,0,0_0_1
0,0,300,2981436.10,1,0.999561,13483191.63,1.000026,0.999812,0.999403,37956.0,0.999561,18995.0,0.999561,,30,0_300_0
"""


def test_csv_conversion_schema_and_nulls(tmp_path: Path):
    csv = tmp_path / "train.csv"
    csv.write_text(CSV_ROWS)
    pq = tmp_path / "train.parquet"
    convert_csv_to_parquet(csv, pq)

    df = pl.read_parquet(pq)
    assert df.columns == RAW_COLUMNS
    assert dict(df.schema) == SCHEMA
    # far/near null before 300s, populated after; null target preserved
    assert df["far_price"].null_count() == 2
    assert df["near_price"].null_count() == 2
    assert df["target"].null_count() == 1
    assert df["row_id"].to_list() == ["0_0_0", "0_0_1", "0_300_0"]


def test_load_train_prefers_raw_and_drops_null_targets(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "train.csv").write_text(CSV_ROWS)
    df = load_train(tmp_path)
    assert df.height == 2  # null-target row dropped
    assert (tmp_path / "raw" / "train.parquet").exists()  # conversion cached


def test_load_train_falls_back_to_synthetic(tmp_path: Path, small_df: pl.DataFrame):
    syn = tmp_path / "synthetic"
    syn.mkdir()
    small_df.write_parquet(syn / "train.parquet")
    df = load_train(tmp_path)
    assert df.height == small_df.height
    assert dict(df.schema) == SCHEMA
