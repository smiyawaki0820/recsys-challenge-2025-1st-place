import argparse
from pathlib import Path

import polars as pl
from loguru import logger

from src.constants import EventType


def get_event_id(event_name: str) -> pl.Expr:
    if "product_buy" in event_name:
        return pl.lit(EventType.PRODUCT_BUY.value, dtype=pl.UInt8)
    elif "add_to_cart" in event_name:
        return pl.lit(EventType.ADD_TO_CART.value, dtype=pl.UInt8)
    elif "remove_from_cart" in event_name:
        return pl.lit(EventType.REMOVE_FROM_CART.value, dtype=pl.UInt8)
    elif "page_visit" in event_name:
        return pl.lit(EventType.PAGE_VISIT.value, dtype=pl.UInt8)
    elif "search_query" in event_name:
        return pl.lit(EventType.SEARCH_QUERY.value, dtype=pl.UInt8)
    else:
        raise ValueError(f"Unknown event name: {event_name}")


def load_client_events_df(input_dir: str | Path) -> pl.DataFrame:
    input_dir = Path(input_dir)

    schema = {
        "client_id": pl.UInt32,
        "timestamp": pl.Datetime,
        "event_id": pl.UInt8,
        "sku": pl.UInt32,
        "url": pl.UInt32,
        "query": pl.String,
    }
    df = pl.DataFrame(schema=schema)
    filenames = [
        "product_buy.parquet",
        "add_to_cart.parquet",
        "remove_from_cart.parquet",
        "page_visit.parquet",
        "search_query.parquet",
    ]
    for filename in filenames:
        _path = input_dir / filename
        _df = pl.read_parquet(_path)
        _df = _df.with_columns(get_event_id(_path.stem).alias("event_id"))
        if _df.get_column("timestamp").dtype == pl.String:
            _df = _df.with_columns(pl.col("timestamp").str.to_datetime())
        _schema = {col: dtype for col, dtype in schema.items() if col in _df.columns}
        _df = _df.cast(_schema)

        df = pl.concat([df, _df], how="diagonal")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=Path, default="./input/ubc_data/")
    parser.add_argument("--output_dir", type=Path, default="./output/")
    parser.add_argument("--output_filename", type=str, default="client_events.parquet")
    args = parser.parse_args()

    df = load_client_events_df(args.input_dir)

    n_rows = len(df)
    uu = df.get_column("client_id").n_unique()
    logger.info(f"Number of rows: {n_rows:,}")
    logger.info(f"Number of unique users: {uu:,}")
    logger.info(f"DataFrame: {df}")

    tmp = df.group_by("event_id").agg(
        pl.col("event_id").count().alias("count"),
        pl.col("client_id").n_unique().alias("UU"),
        pl.col("timestamp").min().alias("min_ts"),
        pl.col("timestamp").max().alias("max_ts"),
        pl.col("sku").n_unique().alias("n_unique_sku"),
        pl.col("url").n_unique().alias("n_unique_url"),
        pl.col("query").n_unique().alias("n_unique_query"),
    )
    logger.info(f"Summary: {tmp}")

    output_path = args.output_dir / args.output_filename
    df.write_parquet(output_path)
