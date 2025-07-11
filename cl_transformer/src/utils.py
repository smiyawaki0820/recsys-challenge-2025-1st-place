import os
from datetime import datetime

import polars as pl
import psutil


def convert_timestamp_to_descending_timeunit(
    df: pl.DataFrame,
    end_datetime: datetime,
    time_unit: int,
) -> pl.DataFrame:
    """
    Convert timestamp to time difference from end_datetime

    """
    assert "timestamp" in df.columns
    df = df.with_columns(
        pl.col("timestamp")
        .dt.epoch(time_unit="s")
        .sub(end_datetime.timestamp())
        .neg()
        .cast(pl.Float32)
        .truediv(time_unit)
    )
    assert df["timestamp"].min() >= 0.0
    return df


def get_memory_usage() -> int:
    process = psutil.Process(os.getpid())
    return process.memory_info().rss
