import gc
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import hydra
import numpy as np
import polars as pl
import polars.selectors as cs
import pytorch_lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics
from hydra.core.hydra_config import HydraConfig
from loguru import logger
from omegaconf import DictConfig
from pytorch_lightning.callbacks import RichModelSummary, TQDMProgressBar, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from schedulefree import RAdamScheduleFree
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset

from src.utils import convert_timestamp_to_descending_timeunit, get_memory_usage
from src.mapper import Id2IndexMapperCreatorFromEventParquet, Str2IndexMapVector
from src.torch.models.ple import PLEConfig, PiecewiseLinearEncoding
from src.constants import TIMESTAMP_DIVIDER, SEED, EMBEDDING_DTYPE, MAX_EMBEDDING_DIM
from src.torch.models.flash_attn_v2 import FlashAttentionTransformerEncoder
from src.torch.data_collator import EventDataCollatorContrastive
from src.svd import SVDCollection, get_svd_collection


PADDING = "longest"
TIMESTAMP_ORDER = "ascending"  # "ascending" or "descending"


@dataclass
class SplitConfig:
    input_end_datetime: datetime | None = None
    target_end_datetime: datetime | None = None
    include_irrelevant: bool = False


@dataclass
class SplitConfigCollection:
    do_train: bool
    do_pred: bool
    train: SplitConfig | None
    pred: SplitConfig | None


@dataclass
class Id2IndexMappingCollection:
    event_id: dict[int, int]
    url: dict[int, int]
    sku: dict[int, int]
    category: dict[int, int]


@dataclass
class SVDCollections:
    sku: SVDCollection
    url: SVDCollection


@dataclass
class Data:
    df: pl.DataFrame
    svd_sku_vectors: np.ndarray
    svd_url_vectors: np.ndarray
    id2index: Id2IndexMappingCollection


@dataclass
class TrainingData:
    client_ids: np.ndarray
    data_input: Data
    data_target: Data
    input_end_datetime: datetime


@dataclass
class PredictionData:
    client_ids: np.ndarray
    data_input: Data
    input_end_datetime: datetime


@dataclass
class DataCollection:
    relevant_client_ids: np.ndarray
    query_vectors: np.ndarray
    name_vectors: np.ndarray
    train: TrainingData
    predict: PredictionData
    target_buy_categories: np.ndarray
    target_buy_skus: np.ndarray
    client_weight_df: pl.DataFrame


@dataclass
class EventTransformerBoneOutputs:
    pooled_output: torch.Tensor
    last_hidden_state: torch.Tensor
    attention_mask: torch.Tensor


def load_split_config_collection(
    do_train: bool,
    do_pred: bool,
    train_input_end_datetime_str: str | None,
    train_target_end_datetime_str: str | None,
    train_include_irrelevant: bool,
    pred_input_end_datetime_str: str | None,
) -> SplitConfigCollection:
    """
    Return a dataclass that consolidates the split configuration for training and prediction.

    """
    train_split_config: SplitConfig | None = None
    pred_split_config: SplitConfig | None = None

    if do_train:
        assert train_input_end_datetime_str is not None
        assert train_target_end_datetime_str is not None
        train_split_config = SplitConfig(
            input_end_datetime=datetime.strptime(train_input_end_datetime_str, "%Y-%m-%d %H:%M:%S"),
            target_end_datetime=datetime.strptime(train_target_end_datetime_str, "%Y-%m-%d %H:%M:%S"),
            include_irrelevant=train_include_irrelevant,
        )
        assert train_split_config.input_end_datetime < train_split_config.target_end_datetime
        logger.debug(
            f"train_split_config: input < {train_split_config.input_end_datetime}, "
            f"target < {train_split_config.target_end_datetime}"
        )
    if do_pred:
        assert pred_input_end_datetime_str is not None
        pred_split_config = SplitConfig(
            input_end_datetime=datetime.strptime(pred_input_end_datetime_str, "%Y-%m-%d %H:%M:%S"),
            include_irrelevant=False,
        )
        logger.debug(f"pred_split_config: input < {pred_split_config.input_end_datetime}")

    split_config_collection = SplitConfigCollection(
        do_train=do_train,
        do_pred=do_pred,
        train=train_split_config,
        pred=pred_split_config,
    )
    return split_config_collection


def load_mapping_collection(
    page_visit_path: str | Path,
    product_buy_path: str | Path,
    product_properties_path: str | Path,
    end_timestamp: datetime,
    start_timestamp: datetime | None,
    propensity_category_path: str | Path,
    propensity_sku_path: str | Path,
    url_kwargs: dict[str, Any],
    sku_kwargs: dict[str, Any],
    category_kwargs: dict[str, Any],
) -> Id2IndexMappingCollection:
    """
    Create dictionaries to convert IDs to Indices based on event data up to end_timestamp.

    """
    if start_timestamp is not None:
        assert end_timestamp > start_timestamp
        logger.debug(f"load_mapping_collection: {start_timestamp} <= timestamp < {end_timestamp}")
    else:
        logger.debug(f"load_mapping_collection: < {end_timestamp}")

    id2index_mapper_creator = Id2IndexMapperCreatorFromEventParquet(
        page_visit_path=page_visit_path,
        product_buy_path=product_buy_path,
        product_properties_path=product_properties_path,
        end_timestamp=end_timestamp,
        start_timestamp=start_timestamp,
        propensity_category_path=propensity_category_path,
        propensity_sku_path=propensity_sku_path,
    )
    id2index_mapping_collection = Id2IndexMappingCollection(
        event_id=id2index_mapper_creator.create_event_id2index_mapping(),
        url=id2index_mapper_creator.create_url_id2index_mapping(**url_kwargs),
        sku=id2index_mapper_creator.create_sku_id2index_mapping(**sku_kwargs),
        category=id2index_mapper_creator.create_category_id2index_mapping(**category_kwargs),
    )
    return id2index_mapping_collection


def load_svd_collections(
    event_data_path: str | Path,
    end_datetime_str: str,
    start_datetime_str: str | None,
    svd_sku_kwargs: dict[str, Any],
    svd_url_kwargs: dict[str, Any],
) -> SVDCollections:
    df = pl.read_parquet(event_data_path).cast(
        {
            "client_id": pl.UInt32,
            "timestamp": pl.Datetime,
            "event_id": pl.UInt8,
            "sku": pl.UInt32,
            "url": pl.UInt32,
            "query": pl.String,
        }
    )

    if start_datetime_str is not None:
        start_datetime = datetime.strptime(start_datetime_str, "%Y-%m-%d %H:%M:%S")
        end_datetime = datetime.strptime(end_datetime_str, "%Y-%m-%d %H:%M:%S")
        df = df.filter(
            pl.col("timestamp") >= start_datetime,
            pl.col("timestamp") < end_datetime,
        )
        logger.debug(f"get_svd_collection: {start_datetime} <= timestamp < {end_datetime}")
    else:
        end_datetime = datetime.strptime(end_datetime_str, "%Y-%m-%d %H:%M:%S")
        df = df.filter(pl.col("timestamp") < end_datetime)
        logger.debug(f"get_svd_collection: < {end_datetime}")

    svd_sku_collection = get_svd_collection(df, item_column="sku", **svd_sku_kwargs)
    svd_url_collection = get_svd_collection(df, item_column="url", **svd_url_kwargs)

    return SVDCollections(
        sku=svd_sku_collection,
        url=svd_url_collection,
    )


def load_data(
    event_data_path: str | Path,
    product_properties_path: str | Path,
    relevant_client_ids_path: str | Path,
    split_config_collection: SplitConfigCollection,
    id2index_mapping_collection_input: Id2IndexMappingCollection,
    id2index_mapping_collection_target: Id2IndexMappingCollection,
    svd_collections_input: SVDCollections,
    svd_collections_target: SVDCollections,
    propensity_category_path: str | Path,
    propensity_sku_path: str | Path,
    sampling: float | None = None,
    client_weight_path: str | Path | None = None,
) -> DataCollection:
    df = pl.read_parquet(event_data_path).cast(
        {
            "client_id": pl.UInt32,
            "timestamp": pl.Datetime,
            "event_id": pl.UInt8,
            "sku": pl.UInt32,
            "url": pl.UInt32,
            "query": pl.String,
        }
    )
    properties_df = pl.read_parquet(product_properties_path).cast(
        {
            "sku": pl.UInt32,
            "category": pl.UInt16,
            "price": pl.UInt8,
            "name": pl.String,
        }
    )
    relevant_client_ids = np.load(relevant_client_ids_path).astype(np.uint32)

    if sampling is not None:
        df = df.sample(fraction=sampling, seed=SEED)
    logger.info(f"{len(df)=:,}")
    logger.info(f"{len(properties_df)=:,}")
    logger.info(f"{len(relevant_client_ids)=:,}")

    # Preprocess
    # For query and name, separate the actual vectors and then maintain indices
    query_map_vector = Str2IndexMapVector.from_query(df["query"])
    name_map_vector = Str2IndexMapVector.from_name(properties_df["name"])
    df = df.join(properties_df, on="sku", how="left", validate="m:1").with_columns(
        # convert str to index
        pl.col("query").replace_strict(query_map_vector.str2index, default=0, return_dtype=pl.UInt32),
        pl.col("name").replace_strict(name_map_vector.str2index, default=0, return_dtype=pl.UInt32),
    )
    df = df.with_columns(pl.col("price").fill_null(0))

    # Preprocess separately for input period and target period
    def _preprocess(
        df: pl.DataFrame,
        id2index_mapping_collection: Id2IndexMappingCollection,
        svd_collections: SVDCollections,
    ) -> pl.DataFrame:
        # Maintain indices for referencing SVD vectors
        df = df.with_columns(
            pl.col("sku")
            .replace_strict(svd_collections.sku.id_to_idx_map, default=0, return_dtype=pl.UInt32)
            .alias("svd_sku_idx"),
            pl.col("url")
            .replace_strict(svd_collections.url.id_to_idx_map, default=0, return_dtype=pl.UInt32)
            .alias("svd_url_idx"),
        )
        # convert ids to indices
        sku_dtype = pl.UInt16 if len(id2index_mapping_collection.sku) + 1 < 2**16 else pl.UInt32
        url_dtype = pl.UInt16 if len(id2index_mapping_collection.url) + 1 < 2**16 else pl.UInt32
        df = df.with_columns(
            pl.col("event_id").replace_strict(id2index_mapping_collection.event_id, default=0, return_dtype=pl.UInt8),
            pl.col("sku").replace_strict(id2index_mapping_collection.sku, default=0, return_dtype=sku_dtype),
            pl.col("url").replace_strict(id2index_mapping_collection.url, default=0, return_dtype=url_dtype),
            pl.col("category").replace_strict(id2index_mapping_collection.category, default=0, return_dtype=pl.UInt16),
            # Keep IDs for target label creation
            pl.col("category").alias("category_id"),
            pl.col("sku").alias("sku_id"),
        )
        return df

    # Split training data into input period and target period
    assert split_config_collection.do_train
    assert split_config_collection.train is not None
    split_config = split_config_collection.train
    assert split_config.input_end_datetime < split_config.target_end_datetime
    train_df_input = df.filter(pl.col("timestamp") < split_config.input_end_datetime)
    train_df_target = df.filter(
        pl.col("timestamp") >= split_config.input_end_datetime,
        pl.col("timestamp") < split_config.target_end_datetime,
    )
    train_input_client_ids = train_df_input["client_id"].unique().sort().to_numpy()
    if not split_config.include_irrelevant:
        train_input_client_ids = np.intersect1d(train_input_client_ids, relevant_client_ids)
    train_df_input = train_df_input.filter(pl.col("client_id").is_in(train_input_client_ids))
    train_df_target = train_df_target.filter(pl.col("client_id").is_in(train_input_client_ids))
    train_df_input = _preprocess(train_df_input, id2index_mapping_collection_input, svd_collections_input)
    train_df_target = _preprocess(train_df_target, id2index_mapping_collection_target, svd_collections_target)
    train_data = TrainingData(
        client_ids=train_input_client_ids,
        data_input=Data(
            df=train_df_input,
            svd_sku_vectors=svd_collections_input.sku.svd_embeddings,
            svd_url_vectors=svd_collections_input.url.svd_embeddings,
            id2index=id2index_mapping_collection_input,
        ),
        data_target=Data(
            df=train_df_target,
            svd_sku_vectors=svd_collections_target.sku.svd_embeddings,
            svd_url_vectors=svd_collections_target.url.svd_embeddings,
            id2index=id2index_mapping_collection_target,
        ),
        input_end_datetime=split_config.input_end_datetime,
    )
    logger.info(f"{len(train_data.client_ids)=:,}")
    logger.debug(f"{len(train_data.data_input.df)=:,}, {len(train_data.data_target.df)=:,}")

    # Split prediction data
    assert split_config_collection.do_pred
    assert split_config_collection.pred is not None
    assert not split_config_collection.pred.include_irrelevant
    pred_df_input = df.filter(pl.col("timestamp") < split_config_collection.pred.input_end_datetime)
    pred_client_ids = pred_df_input["client_id"].unique().sort().to_numpy()
    # Prediction is performed only for relevant_client_ids
    pred_client_ids = np.intersect1d(pred_client_ids, relevant_client_ids)
    pred_df_input = pred_df_input.filter(pl.col("client_id").is_in(pred_client_ids))
    # Preprocessing is executed using the same method as the training input period
    pred_df_input = _preprocess(pred_df_input, id2index_mapping_collection_input, svd_collections_input)
    pred_data = PredictionData(
        client_ids=pred_client_ids,
        data_input=Data(
            df=pred_df_input,
            svd_sku_vectors=svd_collections_input.sku.svd_embeddings,
            svd_url_vectors=svd_collections_input.url.svd_embeddings,
            id2index=id2index_mapping_collection_input,
        ),
        input_end_datetime=split_config_collection.pred.input_end_datetime,
    )
    logger.info(f"{len(pred_data.client_ids)=:,}")
    logger.debug(f"{len(pred_data.data_input.df)=:,}")

    def _get_target_items_array(item_ids: np.ndarray, column: str, event_id: int) -> np.ndarray:
        # Extract items from {item_ids} that have {event_id} history by relevant_client in the target period
        target_event_item_ids = (
            train_data.data_target.df.filter(
                pl.col(column).is_in(item_ids),
                pl.col("client_id").is_in(relevant_client_ids),
                pl.col("event_id").eq(event_id),
            )
            .get_column(column)
            .unique()
            .to_numpy()
        )
        assert len(target_event_item_ids) > 0
        return target_event_item_ids

    # Preprocessing for category purchase prediction label creation
    propensity_category_ids = np.load(propensity_category_path).astype(np.uint16)
    target_buy_categories = _get_target_items_array(propensity_category_ids, "category_id", event_id=1)
    logger.info(
        f"target buy categories: reference={len(propensity_category_ids):,}, target={len(target_buy_categories):,}"
    )

    # Preprocessing for sku purchase prediction label creation
    propensity_sku_ids = np.load(propensity_sku_path).astype(np.uint32)
    target_buy_skus = _get_target_items_array(propensity_sku_ids, "sku_id", event_id=1)
    logger.info(f"target buy skus: reference={len(propensity_sku_ids):,}, target={len(target_buy_skus):,}")

    # Set weights for each client
    if client_weight_path is not None:
        client_weight_df = (
            pl.read_csv(client_weight_path)
            .cast(
                {
                    "client_id": pl.UInt32,
                    "proba": pl.Float32,
                    "flag_relevant": pl.UInt8,
                }
            )
            .select(
                "client_id",
                "flag_relevant",
                # weight:
                # When flag_relevant=1, fix the weight to 1.0
                # For others, use proba as is
                pl.when(pl.col("flag_relevant").eq(1))
                .then(pl.lit(1.0, dtype=pl.Float32))
                .otherwise(pl.col("proba"))
                .alias("weight"),
            )
        )
        assert np.all(np.isin(train_data.client_ids, client_weight_df["client_id"].to_numpy()))
        assert np.all(
            np.isin(
                relevant_client_ids,
                client_weight_df.filter(pl.col("flag_relevant").eq(1))["client_id"].to_numpy(),
            )
        )
        logger.info(f"{len(client_weight_df)=:,}")
    else:
        client_weight_df = pl.DataFrame(
            {
                "client_id": train_data.client_ids.astype(np.uint32),
                "flag_relevant": np.isin(train_data.client_ids, relevant_client_ids).astype(np.uint8),
                "weight": np.ones(len(train_data.client_ids), dtype=np.float32),
            }
        )

    return DataCollection(
        relevant_client_ids=relevant_client_ids,
        query_vectors=query_map_vector.vectors,
        name_vectors=name_map_vector.vectors,
        train=train_data,
        predict=pred_data,
        target_buy_categories=target_buy_categories,
        target_buy_skus=target_buy_skus,
        client_weight_df=client_weight_df,
    )


class EventDataset(Dataset):
    def __init__(
        self,
        client_ids: np.ndarray,
        query_vectors: np.ndarray,
        name_vectors: np.ndarray,
        data_input: Data,
        input_end_datetime: datetime,
        data_target: Data | None = None,
        target_buy_categories: np.ndarray | None = None,
        target_buy_skus: np.ndarray | None = None,
        max_length: int = 256,
        client_weight_df: pl.DataFrame | None = None,
    ):
        super().__init__()
        self.query_vectors = torch.from_numpy(query_vectors)
        self.name_vectors = torch.from_numpy(name_vectors)

        # data_input to tensor
        input_tensor_dict = self._get_input_tensor_dict(client_ids, data_input, input_end_datetime, max_length)
        self.client_ids = input_tensor_dict["client_ids"]
        self.input_client_indices = input_tensor_dict["client_indices"]
        self.input_timestamps = input_tensor_dict["timestamps"]
        self.input_event_ids = input_tensor_dict["event_ids"]
        self.input_skus = input_tensor_dict["skus"]
        self.input_urls = input_tensor_dict["urls"]
        self.input_queries = input_tensor_dict["queries"]
        self.input_categories = input_tensor_dict["categories"]
        self.input_prices = input_tensor_dict["prices"]
        self.input_names = input_tensor_dict["names"]
        self.input_svd_sku_indices = input_tensor_dict["svd_sku_indices"]
        self.input_svd_url_indices = input_tensor_dict["svd_url_indices"]
        self.input_svd_sku_vectors = torch.from_numpy(data_input.svd_sku_vectors)
        self.input_svd_url_vectors = torch.from_numpy(data_input.svd_url_vectors)

        # data_target to tensor
        self.has_target = data_target is not None
        if self.has_target:
            target_tensor_dict = self._get_target_tensor_dict(data_target, max_length)
            assert torch.equal(self.client_ids, target_tensor_dict["client_ids"])
            self.target_client_indices = target_tensor_dict["client_indices"]
            self.target_event_ids = target_tensor_dict["event_ids"]
            self.target_skus = target_tensor_dict["skus"]
            self.target_urls = target_tensor_dict["urls"]
            self.target_queries = target_tensor_dict["queries"]
            self.target_categories = target_tensor_dict["categories"]
            self.target_prices = target_tensor_dict["prices"]
            self.target_names = target_tensor_dict["names"]
            self.target_svd_sku_indices = target_tensor_dict["svd_sku_indices"]
            self.target_svd_url_indices = target_tensor_dict["svd_url_indices"]
            self.target_is_null = target_tensor_dict["is_null"]
            self.target_svd_sku_vectors = torch.from_numpy(data_target.svd_sku_vectors)
            self.target_svd_url_vectors = torch.from_numpy(data_target.svd_url_vectors)
            # labels
            assert target_buy_categories is not None
            assert target_buy_skus is not None
            target_labels_dict = self._get_target_labels_dict(data_target, target_buy_categories, target_buy_skus)
            self.labels_churn = target_labels_dict["labels_churn"]
            self.labels_buy_category = target_labels_dict["labels_buy_category"]
            self.labels_buy_sku = target_labels_dict["labels_buy_sku"]

        if self.has_target:
            assert client_weight_df is not None
            client_weights_dict = self._get_client_weights_dict(client_weight_df)
            self.client_weights = client_weights_dict["client_weights"]
            self.labels_relevant = client_weights_dict["labels_relevant"]

    def _get_input_tensor_dict(
        self,
        client_ids: np.ndarray,
        data_input: Data,
        input_end_datetime: datetime,
        max_length: int,
    ) -> dict[str, torch.Tensor]:
        # preprocess
        client_ids_df = pl.from_numpy(client_ids.reshape(-1, 1).astype(np.uint32), schema=["client_id"])
        event_df = client_ids_df.join(data_input.df, on="client_id", how="inner", validate="1:m")
        # Truncate from the end time for each client to limit sequence length
        event_df = event_df.sort(["client_id", "timestamp"], descending=[False, True])
        event_df = event_df.filter(pl.col("timestamp").cum_count().over("client_id") <= max_length)
        # Convert timestamp to time difference from the end time
        event_df = convert_timestamp_to_descending_timeunit(event_df, input_end_datetime, TIMESTAMP_DIVIDER)
        # sort again
        if TIMESTAMP_ORDER == "ascending":
            # Ascending time order = descending order of time difference from end time
            event_df = event_df.sort(["client_id", "timestamp"], descending=[False, True])
        elif TIMESTAMP_ORDER == "descending":
            # Descending time order = ascending order of time difference from end time
            event_df = event_df.sort(["client_id", "timestamp"], descending=[False, False])
        else:
            raise ValueError(f"invalid TIMESTAMP_ORDER: {TIMESTAMP_ORDER}")

        # Create input tensors
        # The ID of the i-th client: client_id = client_ids[i]
        # The position of the i-th client's vector sequence in the overall data: start, end = input_indices[i]
        assert event_df["client_id"].is_sorted(descending=False), "event data must be sorted by client_id."
        input_client_ids = event_df["client_id"].unique(maintain_order=True).to_torch()
        input_indices_df = (
            event_df.with_row_index("index")
            .group_by("client_id", maintain_order=True)
            .agg(
                pl.col("index").min().alias("start"),
                pl.col("index").max().alias("end"),
            )
            .select(
                "client_id",
                "start",
                "end",
            )
        )
        input_indices = input_indices_df.select("start", "end").to_numpy()
        # Check client_id alignment just to be sure
        _input_client_ids = input_indices_df["client_id"].to_torch()
        assert torch.equal(input_client_ids, _input_client_ids), "indices of client_id are not aligned."
        # Check start, end alignment just to be sure
        for i in range(len(input_indices)):
            assert input_indices[i, 0] <= input_indices[i, 1], "expects start <= end"
            if i + 1 < len(input_indices):
                assert input_indices[i, 1] < input_indices[i + 1, 0], "expects end < next start"

        return {
            "client_ids": input_client_ids,
            "client_indices": torch.from_numpy(input_indices),
            "timestamps": event_df["timestamp"].to_torch(),
            "event_ids": event_df["event_id"].to_torch(),
            "skus": event_df["sku"].to_torch(),
            "urls": event_df["url"].to_torch(),
            "queries": event_df["query"].to_torch(),
            "categories": event_df["category"].to_torch(),
            "prices": event_df["price"].to_torch(),
            "names": event_df["name"].to_torch(),
            "svd_sku_indices": event_df["svd_sku_idx"].to_torch(),
            "svd_url_indices": event_df["svd_url_idx"].to_torch(),
        }

    def _get_target_tensor_dict(
        self,
        data_target: Data,
        max_length: int,
    ) -> dict[str, torch.Tensor]:
        # preprocess
        client_ids_df = pl.from_numpy(self.client_ids.unsqueeze(1).numpy().astype(np.uint32), schema=["client_id"])
        event_df = client_ids_df.join(data_target.df, on="client_id", how="left", validate="1:m")
        # Sort in ascending chronological order
        event_df = event_df.sort(["client_id", "timestamp"], descending=[False, False])
        # Limit sequence length for each client
        event_df = event_df.filter(pl.col("timestamp").cum_count().over("client_id") <= max_length)

        # Create input tensors
        # The ID of the i-th client: client_id = client_ids[i]
        # The position of the i-th client's vector sequence in the overall data: start, end = input_indices[i]
        assert event_df["client_id"].is_sorted(descending=False), "event data must be sorted by client_id."
        input_client_ids = event_df["client_id"].unique(maintain_order=True).to_torch()
        input_indices_df = (
            event_df.with_row_index("index")
            .group_by("client_id", maintain_order=True)
            .agg(
                pl.col("index").min().alias("start"),
                pl.col("index").max().alias("end"),
            )
            .select(
                "client_id",
                "start",
                "end",
            )
        )
        input_indices = input_indices_df.select("start", "end").to_numpy()
        # Check client_id alignment just to be sure
        _input_client_ids = input_indices_df["client_id"].to_torch()
        assert torch.equal(input_client_ids, _input_client_ids), "indices of client_id are not aligned."
        # Check start, end alignment just to be sure
        for i in range(len(input_indices)):
            assert input_indices[i, 0] <= input_indices[i, 1], "expects start <= end"
            if i + 1 < len(input_indices):
                assert input_indices[i, 1] < input_indices[i + 1, 0], "expects end < next start"

        # Fill missing values for clients that exist in the input period but not in the target period
        event_df = event_df.with_columns(
            pl.col("event_id").fill_null(0),
            pl.col("sku").fill_null(0),
            pl.col("url").fill_null(0),
            pl.col("query").fill_null(0),
            pl.col("category").fill_null(0),
            pl.col("price").fill_null(0),
            pl.col("name").fill_null(0),
            pl.col("svd_sku_idx").fill_null(0),
            pl.col("svd_url_idx").fill_null(0),
            pl.col("event_id").is_null().alias("is_null").cast(pl.UInt8),
        )
        # As a check, output the percentage of clients that do not exist in the target period
        rate = event_df.group_by("client_id").agg(pl.col("is_null").eq(1).all().alias("is_empty"))["is_empty"].mean()
        logger.info(f"rate of empty clients in target period: {rate:.4f}")

        return {
            "client_ids": input_client_ids,
            "client_indices": torch.from_numpy(input_indices),
            "event_ids": event_df["event_id"].to_torch(),
            "skus": event_df["sku"].to_torch(),
            "urls": event_df["url"].to_torch(),
            "queries": event_df["query"].to_torch(),
            "categories": event_df["category"].to_torch(),
            "prices": event_df["price"].to_torch(),
            "names": event_df["name"].to_torch(),
            "svd_sku_indices": event_df["svd_sku_idx"].to_torch(),
            "svd_url_indices": event_df["svd_url_idx"].to_torch(),
            "is_null": event_df["is_null"].to_torch(),
        }

    def _get_target_labels_dict(
        self,
        data_target: Data,
        target_buy_categories: np.ndarray,
        target_buy_skus: np.ndarray,
    ) -> dict[str, torch.Tensor]:
        # Create labels for clients that exist in the target period
        raw_target_df = data_target.df.group_by("client_id").agg(
            # churn: No purchase events exist at all (True/False)
            pl.col("event_id").eq(1).any().not_().alias("churn"),
            # category_{idx}_buy: Whether one or more purchase events for target_buy_categories[idx] exist (True/False)
            *[
                (pl.col("category_id").eq(cat) & pl.col("event_id").eq(1)).any().alias(f"category_{idx}_buy")
                for idx, cat in enumerate(target_buy_categories)
            ],
            # sku_{idx}_buy: Whether one or more purchase events for target_buy_sku_ids[idx] exist (True/False)
            *[
                (pl.col("sku_id").eq(sku) & pl.col("event_id").eq(1)).any().alias(f"sku_{idx}_buy")
                for idx, sku in enumerate(target_buy_skus)
            ],
        )

        # Create labels for self.client_ids
        client_ids_df = pl.from_numpy(self.client_ids.unsqueeze(1).numpy().astype(np.uint32), schema=["client_id"])
        target_df = client_ids_df.join(raw_target_df, on="client_id", how="left", validate="1:1")
        target_df = target_df.select(
            "client_id",
            # churn: For clients that do not exist in the target period, purchase events naturally do not exist either, so fill missing values with True
            pl.col("churn").fill_null(True).cast(pl.UInt8),
            *[
                pl.col(f"category_{idx}_buy").fill_null(False).cast(pl.UInt8)
                for idx in range(len(target_buy_categories))
            ],
            *[pl.col(f"sku_{idx}_buy").fill_null(False).cast(pl.UInt8) for idx in range(len(target_buy_skus))],
        )
        # Check client_id alignment just to be sure
        assert torch.equal(self.client_ids, target_df["client_id"].to_torch()), "indices of client_id are not aligned."

        labels_churn = target_df["churn"].to_torch()
        labels_buy_category = target_df.select(cs.matches(r"^category_(\d+)_buy$")).to_torch()
        labels_buy_sku = target_df.select(cs.matches(r"^sku_(\d+)_buy$")).to_torch()

        # Check if AUC can be defined just to be sure
        assert labels_churn.unique().shape[0] == 2, "expects AUC to be defined"
        for i in range(labels_buy_category.shape[1]):
            assert labels_buy_category[:, i].unique().shape[0] == 2, "expects AUC to be defined"
        for i in range(labels_buy_sku.shape[1]):
            assert labels_buy_sku[:, i].unique().shape[0] == 2, "expects AUC to be defined"

        return {
            "labels_churn": labels_churn,
            "labels_buy_category": labels_buy_category,
            "labels_buy_sku": labels_buy_sku,
        }

    def _get_client_weights_dict(self, client_weight_df: pl.DataFrame) -> dict[str, torch.Tensor]:
        # Create weights for self.client_ids
        client_ids_df = pl.from_numpy(self.client_ids.unsqueeze(1).numpy().astype(np.uint32), schema=["client_id"])
        client_weight_df = client_ids_df.join(client_weight_df, on="client_id", how="left", validate="1:1")
        assert client_weight_df["weight"].is_not_null().all()
        # Check client_id alignment just to be sure
        assert torch.equal(self.client_ids, client_weight_df["client_id"].to_torch())

        client_weights = client_weight_df["weight"].to_torch()
        labels_relevant = client_weight_df["flag_relevant"].to_torch()

        # Check the proportion of relevant clients as confirmation
        rate = client_weight_df["flag_relevant"].mean()
        logger.info(f"rate of relevant clients in input period: {rate:.4f}")

        return {
            "client_weights": client_weights,
            "labels_relevant": labels_relevant,
        }

    def __len__(self) -> int:
        return self.client_ids.shape[0]

    def __getitem__(self, idx: int) -> tuple[dict[str, torch.Tensor], dict[str, Any] | None]:
        # from data_input
        indices = self.input_client_indices[idx]
        start = indices[0].item()
        end = indices[1].item() + 1

        features1: dict[str, torch.Tensor] = {}
        features1["timestamp"] = self.input_timestamps[start:end].to(dtype=torch.float32)
        features1["event_id"] = self.input_event_ids[start:end].to(dtype=torch.long)
        features1["sku"] = self.input_skus[start:end].to(dtype=torch.long)
        features1["url"] = self.input_urls[start:end].to(dtype=torch.long)
        features1["query"] = self.query_vectors[self.input_queries[start:end]].to(dtype=torch.float32) / 255.0
        features1["category"] = self.input_categories[start:end].to(dtype=torch.long)
        features1["price"] = self.input_prices[start:end].to(dtype=torch.float32) / 100.0
        features1["name"] = self.name_vectors[self.input_names[start:end]].to(dtype=torch.float32) / 255.0
        features1["svd_sku"] = self.input_svd_sku_vectors[self.input_svd_sku_indices[start:end]].to(dtype=torch.float32)
        features1["svd_url"] = self.input_svd_url_vectors[self.input_svd_url_indices[start:end]].to(dtype=torch.float32)

        if TIMESTAMP_ORDER == "ascending":
            start = features1["timestamp"][0]
            end = features1["timestamp"][-1]
            assert start >= end
        elif TIMESTAMP_ORDER == "descending":
            start = features1["timestamp"][0]
            end = features1["timestamp"][-1]
            assert start <= end
        else:
            raise ValueError(f"invalid TIMESTAMP_ORDER: {TIMESTAMP_ORDER}")

        if not self.has_target:
            return (features1, None, None)

        # from data_target
        indices = self.target_client_indices[idx]
        start = indices[0].item()
        end = indices[1].item() + 1

        features2: dict[str, torch.Tensor] = {}
        features2["event_id"] = self.target_event_ids[start:end].to(dtype=torch.long)
        features2["sku"] = self.target_skus[start:end].to(dtype=torch.long)
        features2["url"] = self.target_urls[start:end].to(dtype=torch.long)
        features2["query"] = self.query_vectors[self.target_queries[start:end]].to(dtype=torch.float32) / 255.0
        features2["category"] = self.target_categories[start:end].to(dtype=torch.long)
        features2["price"] = self.target_prices[start:end].to(dtype=torch.float32) / 100.0
        features2["name"] = self.name_vectors[self.target_names[start:end]].to(dtype=torch.float32) / 255.0
        features2["svd_sku"] = self.target_svd_sku_vectors[self.target_svd_sku_indices[start:end]].to(
            dtype=torch.float32
        )
        features2["svd_url"] = self.target_svd_url_vectors[self.target_svd_url_indices[start:end]].to(
            dtype=torch.float32
        )

        # get labels
        labels: dict[str, Any] = {}
        labels["empty"] = self.target_is_null[start:end].eq(1).all().to(dtype=torch.float32)
        labels["churn"] = self.labels_churn[idx].to(dtype=torch.float32)
        labels["buy_category"] = self.labels_buy_category[idx].to(dtype=torch.float32)
        labels["buy_sku"] = self.labels_buy_sku[idx].to(dtype=torch.float32)
        labels["client_weight"] = self.client_weights[idx].to(dtype=torch.float32)
        labels["relevant"] = self.labels_relevant[idx].to(dtype=torch.float32)

        return (features1, features2, labels)


class EventDataModule(L.LightningDataModule):
    def __init__(
        self,
        data_collection: DataCollection,
        max_length: int = 256,
        batch_size: int = 8,
        pred_batch_size: int = 8,
        num_workers: int = 0,
    ):
        super().__init__()
        self.data_collection = data_collection
        self.max_length = max_length
        self.batch_size = batch_size
        self.pred_batch_size = pred_batch_size
        self.num_workers = num_workers
        self.save_hyperparameters(ignore=["data_collection"])

        self.train_dataset: EventDataset | None = None
        self.pred_dataset: EventDataset | None = None

    def setup(self, stage: str) -> None:
        if stage == "fit":
            self.train_dataset = EventDataset(
                client_ids=self.data_collection.train.client_ids,
                query_vectors=self.data_collection.query_vectors,
                name_vectors=self.data_collection.name_vectors,
                data_input=self.data_collection.train.data_input,
                input_end_datetime=self.data_collection.train.input_end_datetime,
                data_target=self.data_collection.train.data_target,
                target_buy_categories=self.data_collection.target_buy_categories,
                target_buy_skus=self.data_collection.target_buy_skus,
                max_length=self.max_length,
                client_weight_df=self.data_collection.client_weight_df,
            )
        elif stage == "predict":
            self.pred_dataset = EventDataset(
                client_ids=self.data_collection.predict.client_ids,
                query_vectors=self.data_collection.query_vectors,
                name_vectors=self.data_collection.name_vectors,
                data_input=self.data_collection.predict.data_input,
                input_end_datetime=self.data_collection.predict.input_end_datetime,
                data_target=None,
                target_buy_categories=None,
                target_buy_skus=None,
                max_length=self.max_length,
                client_weight_df=None,
            )
        else:
            raise ValueError(f"{stage=} is not supported.")

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=EventDataCollatorContrastive(padding=PADDING, max_length=self.max_length),
            pin_memory=True,
            drop_last=True,
            persistent_workers=False,
        )

    def predict_dataloader(self) -> DataLoader:
        return DataLoader(
            self.pred_dataset,
            batch_size=self.pred_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=EventDataCollatorContrastive(padding=PADDING, max_length=self.max_length),
            pin_memory=False,
            drop_last=False,
            persistent_workers=False,
        )


def create_ple_models(
    event_data_path: str | Path,
    end_datetime: datetime,
    num_timestamp_bins: int,
    max_length: int,
    save_config_dir: str | Path,
) -> PiecewiseLinearEncoding:
    """
    Create PLE models.

    """
    save_config_dir = Path(save_config_dir)

    df = pl.read_parquet(event_data_path, columns=["client_id", "timestamp"])
    df = df.filter(pl.col("timestamp") < end_datetime, pl.col("timestamp").is_not_null())
    # Truncate to at most max_length items from the latest data for each client
    df = df.sort(["client_id", "timestamp"], descending=[False, True])
    df = df.filter(pl.col("timestamp").cum_count().over("client_id") <= max_length).select("timestamp")
    # Convert to time difference from the end time
    df = convert_timestamp_to_descending_timeunit(df, end_datetime, TIMESTAMP_DIVIDER)
    timestamps = df["timestamp"].to_numpy()

    ple_timestamp_config = PLEConfig.from_values(timestamps, num_timestamp_bins)
    logger.info(f"timestamp PLE bins: {ple_timestamp_config.num_bins:,}")
    ple_timestamp_config.save_pretrained(save_config_dir / "ple_timestamp")
    ple_timestamp = PiecewiseLinearEncoding(ple_timestamp_config.bin_edges)

    return ple_timestamp


class EventTransformerBone(nn.Module):
    def __init__(
        self,
        num_event: int,
        num_sku: int,
        num_url: int,
        num_category: int,
        num_timestamp_bins: int,
        dim_event_embed: int,
        dim_sku_embed: int,
        dim_url_embed: int,
        dim_category_embed: int,
        dim_timestamp: int,
        dim_query: int,
        dim_name: int,
        dim_svd_sku: int,
        dim_svd_url: int,
        dropout_input: float = 0.0,
        embed_dim: int = 512,
        num_heads: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: Literal["relu", "gelu_approx"] = "relu",
        num_encoder_layers: int = 1,
        last_embed_dim: int = 512,
        pretrained: str | Path | None = None,
    ):
        super().__init__()
        self.event_embedding = nn.Embedding(num_event, dim_event_embed, padding_idx=0)
        self.sku_embedding = nn.Embedding(num_sku, dim_sku_embed, padding_idx=0)
        self.url_embedding = nn.Embedding(num_url, dim_url_embed, padding_idx=0)
        self.category_embedding = nn.Embedding(num_category, dim_category_embed, padding_idx=0)
        self.timestamp_embedding = nn.Linear(num_timestamp_bins, dim_timestamp, bias=True)
        input_dim = (
            dim_event_embed
            + dim_sku_embed
            + dim_url_embed
            + dim_category_embed
            + dim_timestamp
            + 1  # price
            + dim_query
            + dim_name
            + dim_svd_sku
            + dim_svd_url
        )
        self.input_linear = nn.Linear(input_dim, embed_dim, bias=True)
        self.dropout_input_prob = dropout_input

        self.transformer_encoder = FlashAttentionTransformerEncoder(
            d_model=embed_dim,
            nhead=num_heads,
            num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            attention_dropout=dropout,
            activation=activation,
            norm_first=True,
            fused_bias_fc=False,
            fused_mlp=False,
            fused_dropout_add_ln=False,
        )

        # When using LSTM, set timestamp to ascending
        assert TIMESTAMP_ORDER == "ascending"
        proj_size = 0 if embed_dim == last_embed_dim else last_embed_dim
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=embed_dim,
            num_layers=1,
            bias=True,
            batch_first=True,
            dropout=0.0,
            bidirectional=False,
            proj_size=proj_size,
        )
        self.last_embed_dim = last_embed_dim

        if pretrained is not None:
            pretrained = Path(pretrained)
            assert pretrained.exists()
            _state_dict = torch.load(pretrained, weights_only=True)
            _new_state_dict = {}
            for key, value in _state_dict["state_dict"].items():
                prefix = "model.transformer."
                if key.startswith(prefix):
                    new_key = key[len(prefix) :]
                    _new_state_dict[new_key] = value
            keys = self.load_state_dict(_new_state_dict, strict=False)
            logger.info(f"load pretrained: {pretrained.as_posix()}")
            if len(keys.missing_keys) > 0:
                logger.warning(f"missing keys: {keys.missing_keys}")
            if len(keys.unexpected_keys) > 0:
                logger.warning(f"unexpected keys: {keys.unexpected_keys}")

    def _input_dropout(self, x: torch.Tensor, fill_value: int | float) -> torch.Tensor:
        assert x.ndim == 2 or x.ndim == 3
        if x.ndim == 2:
            B, L = x.shape
            mask = torch.rand(B, L, device=x.device) < self.dropout_input_prob
        else:
            B, L, _ = x.shape
            mask = torch.rand(B, L, 1, device=x.device) < self.dropout_input_prob
        x = x.masked_fill(mask, fill_value)
        return x

    def forward(
        self,
        features: dict[str, torch.Tensor],
        timestamp_encoded: torch.Tensor,
    ) -> torch.Tensor:
        if self.training and self.dropout_input_prob > 0.0:
            features["sku"] = self._input_dropout(features["sku"], 0)
            features["url"] = self._input_dropout(features["url"], 0)
            features["svd_sku"] = self._input_dropout(features["svd_sku"], 0.0)
            features["svd_url"] = self._input_dropout(features["svd_url"], 0.0)

        event_emb = self.event_embedding(features["event_id"])
        sku_emb = self.sku_embedding(features["sku"])
        url_emb = self.url_embedding(features["url"])
        category_emb = self.category_embedding(features["category"])
        timestamp_emb = self.timestamp_embedding(timestamp_encoded)
        x = torch.cat(
            [
                event_emb,
                sku_emb,
                url_emb,
                category_emb,
                timestamp_emb,
                features["price"].unsqueeze(-1),
                features["query"],
                features["name"],
                features["svd_sku"],
                features["svd_url"],
            ],
            dim=-1,
        )
        x = self.input_linear(x)

        attention_mask = features["attention_mask"]
        src_key_padding_mask = attention_mask.to(dtype=torch.bool).logical_not()
        lengths = attention_mask.sum(dim=1)

        z = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)
        z = z.masked_fill(src_key_padding_mask.unsqueeze(-1), 0.0)

        # z = [z0, z1, ..., zT, pad, ..., pad]
        z_packed = pack_padded_sequence(
            z,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (h_n, _) = self.lstm(z_packed, hx=None)
        # h_n: [num_layers * num_directions, batch_size, hidden_size]
        assert h_n.shape[0] == 1
        pooled_output = h_n.squeeze(0)

        return EventTransformerBoneOutputs(
            pooled_output=pooled_output,
            last_hidden_state=z,
            attention_mask=attention_mask,
        )


class EventTransformerTarget(nn.Module):
    def __init__(
        self,
        num_event: int,
        num_sku: int,
        num_url: int,
        num_category: int,
        dim_event_embed: int,
        dim_sku_embed: int,
        dim_url_embed: int,
        dim_category_embed: int,
        dim_query: int,
        dim_name: int,
        dim_svd_sku: int,
        dim_svd_url: int,
        dropout_input: float = 0.0,
        embed_dim: int = 512,
        num_heads: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: Literal["relu", "gelu_approx"] = "relu",
        num_encoder_layers: int = 1,
        last_embed_dim: int = 512,
    ):
        super().__init__()
        self.event_embedding = nn.Embedding(num_event, dim_event_embed, padding_idx=0)
        self.sku_embedding = nn.Embedding(num_sku, dim_sku_embed, padding_idx=0)
        self.url_embedding = nn.Embedding(num_url, dim_url_embed, padding_idx=0)
        self.category_embedding = nn.Embedding(num_category, dim_category_embed, padding_idx=0)
        input_dim = (
            dim_event_embed
            + dim_sku_embed
            + dim_url_embed
            + dim_category_embed
            + 1  # price
            + dim_query
            + dim_name
            + dim_svd_sku
            + dim_svd_url
        )
        self.input_linear = nn.Linear(input_dim, embed_dim, bias=True)
        self.dropout_input_prob = dropout_input

        self.transformer_encoder = FlashAttentionTransformerEncoder(
            d_model=embed_dim,
            nhead=num_heads,
            num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            attention_dropout=dropout,
            activation=activation,
            norm_first=True,
            fused_bias_fc=False,
            fused_mlp=False,
            fused_dropout_add_ln=False,
        )
        self.last_linear = nn.Linear(embed_dim, last_embed_dim, bias=True)
        self.last_embed_dim = last_embed_dim

    def _input_dropout(self, x: torch.Tensor, fill_value: int | float) -> torch.Tensor:
        assert x.ndim == 2 or x.ndim == 3
        if x.ndim == 2:
            B, L = x.shape
            mask = torch.rand(B, L, device=x.device) < self.dropout_input_prob
        else:
            B, L, _ = x.shape
            mask = torch.rand(B, L, 1, device=x.device) < self.dropout_input_prob
        x = x.masked_fill(mask, fill_value)
        return x

    def forward(
        self,
        features: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        if self.training and self.dropout_input_prob > 0.0:
            features["sku"] = self._input_dropout(features["sku"], 0)
            features["url"] = self._input_dropout(features["url"], 0)
            features["svd_sku"] = self._input_dropout(features["svd_sku"], 0.0)
            features["svd_url"] = self._input_dropout(features["svd_url"], 0.0)

        event_emb = self.event_embedding(features["event_id"])
        sku_emb = self.sku_embedding(features["sku"])
        url_emb = self.url_embedding(features["url"])
        category_emb = self.category_embedding(features["category"])
        x = torch.cat(
            [
                event_emb,
                sku_emb,
                url_emb,
                category_emb,
                features["price"].unsqueeze(-1),
                features["query"],
                features["name"],
                features["svd_sku"],
                features["svd_url"],
            ],
            dim=-1,
        )
        x = self.input_linear(x)

        attention_mask = features["attention_mask"]
        src_key_padding_mask = attention_mask.to(dtype=torch.bool).logical_not()

        z = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)
        z = z.masked_fill(src_key_padding_mask.unsqueeze(-1), 0.0)
        # average pooling
        pooling_mask = attention_mask.to(dtype=torch.float32)
        pooled_trm_z = z.sum(dim=1) / pooling_mask.sum(dim=1, keepdim=True)

        # last linear
        pooled_trm_z = self.last_linear(pooled_trm_z)

        return EventTransformerBoneOutputs(
            pooled_output=pooled_trm_z,
            last_hidden_state=z,
            attention_mask=attention_mask,
        )


class LitEventTransformer(L.LightningModule):
    def __init__(
        self,
        ple_timestamp: PiecewiseLinearEncoding,
        model: EventTransformerBone,
        model_target: EventTransformerTarget,
        num_buy_categories: int,
        num_buy_skus: int,
        optim: Literal["radamschedulefree"] = "radamschedulefree",
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        batch_size: int = 512,
        temperature: float = 0.05,
    ):
        super().__init__()
        self.ple_timestamp = ple_timestamp
        self.model = model
        self.model_target = model_target
        self.lr = lr
        self.weight_decay = weight_decay
        self.optim = optim
        self.temperature = temperature
        self.save_hyperparameters(
            ignore=[
                "ple_timestamp",
                "model",
                "model_target",
                "num_buy_categories",
                "num_buy_skus",
            ]
        )

        # metrics for embedding model
        assert self.model.last_embed_dim == self.model_target.last_embed_dim
        self.train_acc = torchmetrics.Accuracy(task="multiclass", num_classes=batch_size)

        # auxiliary task for embedding model
        self.empty_head = nn.Linear(self.model.last_embed_dim, 1, bias=True)
        self.train_emptry_auc = torchmetrics.AUROC(task="binary")

        # linear probe to evaluate embedding
        self.churn_head = nn.Linear(self.model.last_embed_dim, 1)
        self.buy_category_head = nn.Linear(self.model.last_embed_dim, num_buy_categories)
        self.buy_sku_head = nn.Linear(self.model.last_embed_dim, num_buy_skus)
        self.train_churn_auc = torchmetrics.AUROC(task="binary")
        self.train_buy_category_auc = torchmetrics.AUROC(
            task="multilabel",
            num_labels=num_buy_categories,
            average="macro",
        )
        self.train_buy_sku_auc = torchmetrics.AUROC(
            task="multilabel",
            num_labels=num_buy_skus,
            average="macro",
        )

    def training_step(
        self,
        batch: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]],
        batch_idx: int,
    ) -> torch.Tensor:
        self._assert_state_radam_schedule_free(is_train=True)

        input_features, target_features, labels = batch
        labels_empty = labels.pop("empty")
        weights = labels.pop("client_weight")

        timestamps = input_features.pop("timestamp")
        timestamp_encoded = self.ple_timestamp(timestamps)
        outputs1: EventTransformerBoneOutputs = self.model(input_features, timestamp_encoded)
        outputs2: EventTransformerBoneOutputs = self.model_target(target_features)

        # contrastive learning
        sim = F.cosine_similarity(
            outputs1.pooled_output.unsqueeze(0),  # (1, B, D)
            outputs2.pooled_output.unsqueeze(1),  # (B, 1, D)
            dim=-1,
        )
        sim_labels = torch.arange(len(sim), dtype=torch.long, device=sim.device)
        # mask for empty
        sim_weights = weights.masked_fill(labels_empty.to(dtype=torch.bool), 0.0)
        _loss = F.cross_entropy(sim / self.temperature, sim_labels, reduction="none")
        loss = (_loss * sim_weights).sum() / (sim_weights.sum() + 1e-6)

        self.log("train/loss", loss.detach().item(), prog_bar=True, logger=True, on_step=True)
        boolean_indices = labels_empty.to(dtype=torch.bool).logical_not()
        if boolean_indices.any():
            self.log(
                "train/acc",
                self.train_acc(sim[boolean_indices].detach().cpu(), sim_labels[boolean_indices].cpu()),
                prog_bar=True,
                logger=True,
                on_step=True,
                on_epoch=False,
            )

        def _get_weighted_bce_loss(
            logits: torch.Tensor,
            target: torch.Tensor,
            weights: torch.Tensor,
            eps: float = 1e-6,
        ) -> torch.Tensor:
            assert logits.ndim == target.ndim
            assert logits.ndim <= 2
            _loss = F.binary_cross_entropy_with_logits(logits, target.to(dtype=torch.float32), reduction="none")
            if logits.ndim == 2:
                _loss = _loss.mean(dim=1)
            _loss = (_loss * weights).sum() / (weights.sum() + eps)
            return _loss

        # auxiliary task: emptry prediction
        logits_empty = self.empty_head(outputs1.pooled_output).squeeze(dim=1)
        loss += _get_weighted_bce_loss(logits_empty, labels_empty, weights)
        self.train_emptry_auc.update(logits_empty.detach().cpu(), labels_empty.cpu().to(dtype=torch.uint8))

        # linear probe
        # detach to prevent gradient flow to embedding model
        emb_detached = outputs1.pooled_output.detach()
        logits_churn = self.churn_head(emb_detached).squeeze(dim=1)
        logits_buy_category = self.buy_category_head(emb_detached)
        logits_buy_sku = self.buy_sku_head(emb_detached)
        loss += _get_weighted_bce_loss(logits_churn, labels["churn"], weights)
        loss += _get_weighted_bce_loss(logits_buy_category, labels["buy_category"], weights)
        loss += _get_weighted_bce_loss(logits_buy_sku, labels["buy_sku"], weights)
        # evaluate only on relevant examples
        labels_relevant = labels.pop("relevant").to(dtype=torch.bool)
        if labels_relevant.any():
            self.train_churn_auc.update(
                logits_churn[labels_relevant].detach().cpu(),
                labels["churn"][labels_relevant].cpu().to(dtype=torch.uint8),
            )
            self.train_buy_category_auc.update(
                logits_buy_category[labels_relevant].detach().cpu(),
                labels["buy_category"][labels_relevant].cpu().to(dtype=torch.uint8),
            )
            self.train_buy_sku_auc.update(
                logits_buy_sku[labels_relevant].detach().cpu(),
                labels["buy_sku"][labels_relevant].cpu().to(dtype=torch.uint8),
            )

        return loss

    def on_train_epoch_end(self) -> None:
        self.log("train/empty_auc", self.train_emptry_auc.compute(), prog_bar=False, logger=True)
        self.log("train/churn_auc", self.train_churn_auc.compute(), prog_bar=False, logger=True)
        self.log("train/buy_category_auc", self.train_buy_category_auc.compute(), prog_bar=False, logger=True)
        self.log("train/buy_sku_auc", self.train_buy_sku_auc.compute(), prog_bar=False, logger=True)
        self.train_emptry_auc.reset()
        self.train_churn_auc.reset()
        self.train_buy_category_auc.reset()
        self.train_buy_sku_auc.reset()
        self._set_state_radam_schedule_free(is_train=False)

    def predict_step(
        self,
        batch: tuple[dict[str, torch.Tensor], None],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> np.ndarray:
        self._assert_state_radam_schedule_free(is_train=False)

        input_features, _, _ = batch

        timestamps = input_features.pop("timestamp")
        timestamp_encoded = self.ple_timestamp(timestamps)
        outputs: EventTransformerBoneOutputs = self.model(input_features, timestamp_encoded)
        embedding = outputs.pooled_output.cpu().numpy().astype(EMBEDDING_DTYPE)

        return embedding

    def configure_optimizers(self):
        # RAdamScheduleFree
        if self.optim == "radamschedulefree":
            optimizer = RAdamScheduleFree(
                self.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay,
            )
            return optimizer
        else:
            raise NotImplementedError

    def on_train_epoch_start(self):
        self._set_state_radam_schedule_free(is_train=True)

    def on_predict_start(self):
        self._set_state_radam_schedule_free(is_train=False)

    def on_save_checkpoint(self, checkpoint):
        self._assert_state_radam_schedule_free(is_train=False)

    def _assert_state_radam_schedule_free(self, is_train: bool):
        for i in range(len(self.trainer.optimizers)):
            if isinstance(self.trainer.optimizers[i], RAdamScheduleFree):
                assert self.trainer.optimizers[i].param_groups[0]["train_mode"] == is_train

    def _set_state_radam_schedule_free(self, is_train: bool):
        for i in range(len(self.trainer.optimizers)):
            if isinstance(self.trainer.optimizers[i], RAdamScheduleFree):
                if is_train:
                    self.trainer.optimizers[i].train()
                else:
                    self.trainer.optimizers[i].eval()


def save_embeddings(
    client_ids: np.ndarray,
    embeddings: np.ndarray,
    save_dir: str | Path,
    relevant_client_ids_path: str | Path | None = None,
    shuffle: bool = True,
) -> None:
    """
    Apply post-processing to the inferred client_id.npy and embeddings.npy and save them.

    """
    assert len(client_ids) == len(embeddings)
    assert embeddings.shape[1] <= MAX_EMBEDDING_DIM
    logger.info(f"{embeddings.shape=}")

    embeddings = embeddings.astype(EMBEDDING_DTYPE)

    if relevant_client_ids_path is None:
        logger.warning("relevant_client_ids_path is None, save inferenced clients only.")
        if shuffle:
            np.random.seed(SEED)
            indices = np.arange(len(client_ids))
            np.random.shuffle(indices)
            client_ids = client_ids[indices]
            embeddings = embeddings[indices]
        np.save(save_dir / "client_ids.npy", client_ids)
        np.save(save_dir / "embeddings.npy", embeddings)
        return None

    relevant_client_ids = np.load(relevant_client_ids_path)
    final_embeddings = np.zeros((len(relevant_client_ids), embeddings.shape[1]), dtype=EMBEDDING_DTYPE)
    # Sequentially copy those client_ids that are included in relevant_client_ids
    client_id_to_idx = {client_id: idx for idx, client_id in enumerate(relevant_client_ids)}
    cnt = 0
    for i, client_id in enumerate(client_ids):
        if client_id in client_id_to_idx:
            idx = client_id_to_idx[client_id]
            final_embeddings[idx] = embeddings[i]
            cnt += 1
    logger.info(f"total {cnt=:,} embeddings used for relevant clients")

    if shuffle:
        np.random.seed(SEED)
        indices = np.arange(len(relevant_client_ids))
        np.random.shuffle(indices)
        relevant_client_ids = relevant_client_ids[indices]
        final_embeddings = final_embeddings[indices]
    np.save(save_dir / "client_ids.npy", relevant_client_ids)
    np.save(save_dir / "embeddings.npy", final_embeddings)


@hydra.main(config_path="conf", config_name="create_embeddings", version_base=None)
def main(config: DictConfig):
    # initialize
    hydra_config = HydraConfig.get()
    output_dir = Path(hydra_config.runtime.output_dir) / config.name
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.add(output_dir / "info.log", level="INFO")
    logger.debug(f"output_dir: {output_dir.as_posix()}")

    # get data
    split_config_collection = load_split_config_collection(
        do_train=config.split.do_train,
        do_pred=config.split.do_pred,
        train_input_end_datetime_str=config.split.train.input_end_datetime,
        train_target_end_datetime_str=config.split.train.target_end_datetime,
        train_include_irrelevant=config.split.train.include_irrelevant,
        pred_input_end_datetime_str=config.split.pred.input_end_datetime,
    )
    # Create mapping_collection separately for input period and target period
    id2index_mapping_collection_input = load_mapping_collection(
        page_visit_path=config.mapper.page_visit_path,
        product_buy_path=config.mapper.product_buy_path,
        product_properties_path=config.mapper.product_properties_path,
        end_timestamp=datetime.strptime(config.mapper.end_datetime, "%Y-%m-%d %H:%M:%S"),
        start_timestamp=None,
        propensity_category_path=config.mapper.propensity_category_path,
        propensity_sku_path=config.mapper.propensity_sku_path,
        url_kwargs=config.mapper.url,
        sku_kwargs=config.mapper.sku,
        category_kwargs=config.mapper.category,
    )
    id2index_mapping_collection_target = load_mapping_collection(
        page_visit_path=config.mapper.page_visit_path,
        product_buy_path=config.mapper.product_buy_path,
        product_properties_path=config.mapper.product_properties_path,
        end_timestamp=datetime.strptime(config.mapper.target.end_datetime, "%Y-%m-%d %H:%M:%S"),
        start_timestamp=datetime.strptime(config.mapper.target.start_datetime, "%Y-%m-%d %H:%M:%S"),
        propensity_category_path=config.mapper.propensity_category_path,
        propensity_sku_path=config.mapper.propensity_sku_path,
        url_kwargs=config.mapper.target.url,
        sku_kwargs=config.mapper.target.sku,
        category_kwargs=config.mapper.target.category,
    )
    # Create svd_collections separately as well
    svd_collections_input = load_svd_collections(
        event_data_path=config.svd.event_data_path,
        end_datetime_str=config.svd.end_datetime,
        start_datetime_str=None,
        svd_sku_kwargs=config.svd.sku,
        svd_url_kwargs=config.svd.url,
    )
    svd_collections_target = load_svd_collections(
        event_data_path=config.svd.event_data_path,
        end_datetime_str=config.svd.target.end_datetime,
        start_datetime_str=config.svd.target.start_datetime,
        svd_sku_kwargs=config.svd.target.sku,
        svd_url_kwargs=config.svd.target.url,
    )
    data_collection = load_data(
        event_data_path=config.data.event_data_path,
        product_properties_path=config.data.product_properties_path,
        relevant_client_ids_path=config.data.relevant_client_ids_path,
        split_config_collection=split_config_collection,
        id2index_mapping_collection_input=id2index_mapping_collection_input,
        id2index_mapping_collection_target=id2index_mapping_collection_target,
        svd_collections_input=svd_collections_input,
        svd_collections_target=svd_collections_target,
        propensity_category_path=config.data.propensity_category_path,
        propensity_sku_path=config.data.propensity_sku_path,
        sampling=config.data.get("sampling", 1.0),
        client_weight_path=config.data.get("client_weight_path", None),
    )
    datamodule = EventDataModule(
        data_collection=data_collection,
        max_length=config.max_length,
        batch_size=config.batch_size,
        pred_batch_size=config.pred_batch_size,
        num_workers=config.num_workers,
    )
    gc.collect()
    mem = get_memory_usage()
    logger.debug(f"data loaded: {mem / 1024**3:.3f} GB used")

    # create model
    ple_timestamp = create_ple_models(
        event_data_path=config.data.event_data_path,
        end_datetime=datetime.strptime(config.ple.end_datetime, "%Y-%m-%d %H:%M:%S"),
        num_timestamp_bins=config.ple.num_timestamp_bins,
        max_length=config.max_length,
        save_config_dir=output_dir,
    )
    model = EventTransformerBone(
        num_event=len(data_collection.train.data_input.id2index.event_id) + 1,
        num_sku=len(data_collection.train.data_input.id2index.sku) + 1,
        num_url=len(data_collection.train.data_input.id2index.url) + 1,
        num_category=len(data_collection.train.data_input.id2index.category) + 1,
        num_timestamp_bins=ple_timestamp.num_bins,
        dim_event_embed=config.model.dim_event_embed,
        dim_sku_embed=config.model.dim_sku_embed,
        dim_url_embed=config.model.dim_url_embed,
        dim_category_embed=config.model.dim_category_embed,
        dim_timestamp=config.model.dim_timestamp,
        dim_query=16,
        dim_name=16,
        dim_svd_sku=config.svd.sku.n_components,
        dim_svd_url=config.svd.url.n_components,
        dropout_input=config.model.dropout_input,
        embed_dim=config.model.embed_dim,
        num_heads=config.model.num_heads,
        dim_feedforward=config.model.dim_feedforward,
        dropout=config.model.dropout,
        activation=config.model.activation,
        num_encoder_layers=config.model.num_encoder_layers,
        last_embed_dim=config.model.last_embed_dim,
        pretrained=config.model.get("pretrained", None),
    )
    model_target = EventTransformerTarget(
        num_event=len(data_collection.train.data_target.id2index.event_id) + 1,
        num_sku=len(data_collection.train.data_target.id2index.sku) + 1,
        num_url=len(data_collection.train.data_target.id2index.url) + 1,
        num_category=len(data_collection.train.data_target.id2index.category) + 1,
        dim_event_embed=config.model_target.dim_event_embed,
        dim_sku_embed=config.model_target.dim_sku_embed,
        dim_url_embed=config.model_target.dim_url_embed,
        dim_category_embed=config.model_target.dim_category_embed,
        dim_query=16,
        dim_name=16,
        dim_svd_sku=config.svd.target.sku.n_components,
        dim_svd_url=config.svd.target.url.n_components,
        dropout_input=config.model_target.dropout_input,
        embed_dim=config.model_target.embed_dim,
        num_heads=config.model_target.num_heads,
        dim_feedforward=config.model_target.dim_feedforward,
        dropout=config.model_target.dropout,
        activation=config.model_target.activation,
        num_encoder_layers=config.model_target.num_encoder_layers,
        last_embed_dim=config.model_target.last_embed_dim,
    )
    if config.checkpoint is not None:
        modelmodule = LitEventTransformer.load_from_checkpoint(
            config.checkpoint,
            ple_timestamp=ple_timestamp,
            model=model,
            model_target=model_target,
            num_buy_categories=len(data_collection.target_buy_categories),
            num_buy_skus=len(data_collection.target_buy_skus),
        )
        logger.info(f"modelmodule loaded from {config.checkpoint}")
    else:
        modelmodule = LitEventTransformer(
            ple_timestamp,
            model,
            model_target,
            num_buy_categories=len(data_collection.target_buy_categories),
            num_buy_skus=len(data_collection.target_buy_skus),
            optim=config.optim,
            lr=config.lr,
            weight_decay=config.weight_decay,
            batch_size=config.batch_size,
            temperature=config.temperature,
        )
    modelmodule = torch.compile(modelmodule, dynamic=True, fullgraph=False)

    # train
    trainer = L.Trainer(
        precision=config.precision,
        logger=CSVLogger(save_dir=output_dir),
        callbacks=[
            RichModelSummary(max_depth=2),
            TQDMProgressBar(leave=True),
            ModelCheckpoint(dirpath=output_dir / "checkpoints", save_last=True),
        ],
        fast_dev_run=config.fast_dev_run,
        max_epochs=config.max_epochs,
        accumulate_grad_batches=1,
        gradient_clip_val=None,
        deterministic=False,
        benchmark=True,
        inference_mode=True,
        default_root_dir=output_dir,
    )
    trainer.fit(model=modelmodule, datamodule=datamodule)

    # prediction
    embeddings = trainer.predict(model=modelmodule, datamodule=datamodule)
    embeddings = np.concatenate(embeddings, axis=0, dtype=EMBEDDING_DTYPE)

    if not config.fast_dev_run:
        save_embeddings(
            client_ids=data_collection.predict.client_ids,
            embeddings=embeddings,
            save_dir=output_dir,
            relevant_client_ids_path=config.data.get("relevant_client_ids_path", None),
            shuffle=True,
        )
        # Check physical file size
        size = (output_dir / "embeddings.npy").stat().st_size
        logger.info(f"embedding file size: {size / 1024**2:,.2f} MB")
        # zip
        zip_path = output_dir / "embeddings.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as f:
            f.write(output_dir / "client_ids.npy", "client_ids.npy")
            f.write(output_dir / "embeddings.npy", "embeddings.npy")
        size = zip_path.stat().st_size
        logger.info(f"zip at {zip_path}, size: {size / 1024**2:,.2f} MB")


if __name__ == "__main__":
    main()
