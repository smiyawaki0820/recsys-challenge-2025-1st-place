from dataclasses import dataclass
from datetime import datetime
from logging import Logger
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

from src.constants import EventType


@dataclass
class Id2IndexMapperCreatorFromEventParquet:
    page_visit_path: str | Path
    product_buy_path: str | Path
    product_properties_path: str | Path
    end_timestamp: datetime
    propensity_category_path: str | Path | None
    propensity_sku_path: str | Path | None
    logger: Logger = logger
    start_timestamp: datetime | None = None

    def _process(
        self,
        df: pl.DataFrame,
        column: str,
        min_cnt: int | None = None,
        min_uu: int | None = None,
    ) -> dict[int, int]:
        """
        Create mapping dictionary for column from df
        - timestamp < end_timestamp
        - COUNT(client) >= min_cnt
        - UNIQUE(client) >= min_uu

        Returns:
            dict[int, int]: {id: 1-origin-index}

        """
        if df.get_column("timestamp").dtype == pl.String:
            df = df.with_columns(pl.col("timestamp").str.to_datetime())

        if self.start_timestamp is not None:
            df = df.filter(pl.col("timestamp") >= self.start_timestamp)

        df = (
            df.filter(pl.col("timestamp") < self.end_timestamp)
            .group_by(column)
            .agg(
                pl.col("client_id").count().alias("cnt"),
                pl.col("client_id").n_unique().alias("uu"),
            )
        )
        if min_cnt is not None:
            df = df.filter(pl.col("cnt") >= min_cnt)
        if min_uu is not None:
            df = df.filter(pl.col("uu") >= min_uu)

        id2index_mapping: dict[str, int] = {}
        for i, row in enumerate(df.sort(column).to_dicts()):
            id2index_mapping[row[column]] = i + 1

        logger.info(f"{column} mapping: {len(id2index_mapping):,}")

        return id2index_mapping

    def create_event_id2index_mapping(self) -> dict[int, int]:
        id2index_mapping = {
            EventType.PRODUCT_BUY.value: 1,
            EventType.ADD_TO_CART.value: 2,
            EventType.REMOVE_FROM_CART.value: 3,
            EventType.PAGE_VISIT.value: 4,
            EventType.SEARCH_QUERY.value: 5,
        }
        return id2index_mapping

    def create_url_id2index_mapping(
        self,
        min_cnt: int | None = None,
        min_uu: int | None = None,
    ) -> dict[int, int]:
        id2index_mapping = self._process(
            df=pl.read_parquet(self.page_visit_path),
            column="url",
            min_cnt=min_cnt,
            min_uu=min_uu,
        )
        return id2index_mapping

    def create_sku_id2index_mapping(
        self,
        min_cnt: int | None = None,
        min_uu: int | None = None,
    ) -> dict[int, int]:
        id2index_mapping = self._process(
            df=pl.read_parquet(self.product_buy_path),
            column="sku",
            min_cnt=min_cnt,
            min_uu=min_uu,
        )
        if self.propensity_sku_path is not None:
            propensity_sku = np.load(self.propensity_sku_path)
            intersection_sku = [sku for sku in propensity_sku if sku in id2index_mapping]
            logger.info(f"propensity sku: {len(intersection_sku):,}/{len(propensity_sku):,} included.")
        return id2index_mapping

    def create_category_id2index_mapping(
        self,
        min_cnt: int | None = None,
        min_uu: int | None = None,
    ) -> dict[int, int]:
        df = pl.read_parquet(self.product_buy_path)
        product_df = pl.read_parquet(self.product_properties_path, columns=["sku", "category"])
        df = df.join(product_df, on="sku", how="left", validate="m:1")
        id2index_mapping = self._process(
            df=df,
            column="category",
            min_cnt=min_cnt,
            min_uu=min_uu,
        )
        if self.propensity_category_path is not None:
            propensity_category = np.load(self.propensity_category_path)
            intersection_category = [cat for cat in propensity_category if cat in id2index_mapping]
            logger.info(f"propensity category: {len(intersection_category):,}/{len(propensity_category):,} included.")
        return id2index_mapping


@dataclass
class Str2IndexMapVector:
    str2index: dict[str, int]
    vectors: np.ndarray

    @classmethod
    def from_query(cls, query_series: pl.Series) -> "Str2IndexMapVector":
        queries = query_series.drop_nulls().unique().to_list()
        str2index = {q: i + 1 for i, q in enumerate(queries)}
        vectors = np.zeros((1 + len(queries), 16), dtype=np.uint8)
        for q, idx in str2index.items():
            vectors[idx, :] = np.fromstring(q.lstrip("[").rstrip("]"), dtype=np.uint8, sep=" ")
        mem = vectors.nbytes / 1024**2
        logger.info(f"Str2IndexMapVector: {len(str2index):,} queries, {vectors.shape} shape, {mem:.2f} MB")
        return cls(str2index, vectors)

    @classmethod
    def from_name(cls, name_series: pl.Series) -> "Str2IndexMapVector":
        names = name_series.drop_nulls().unique().to_list()
        str2index = {n: i + 1 for i, n in enumerate(names)}
        vectors = np.zeros((1 + len(names), 16), dtype=np.uint8)
        for n, idx in str2index.items():
            vectors[idx, :] = np.fromstring(n.lstrip("[").rstrip("]"), dtype=np.uint8, sep=" ")
        mem = vectors.nbytes / 1024**2
        logger.info(f"Str2IndexMapVector: {len(str2index):,} names, {vectors.shape} shape, {mem:.2f} MB")
        return cls(str2index, vectors)
