import gc
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import hydra
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics
from hydra.core.hydra_config import HydraConfig
from loguru import logger
from omegaconf import DictConfig
from pytorch_lightning.callbacks import RichModelSummary, TQDMProgressBar
from pytorch_lightning.loggers import CSVLogger
from schedulefree import RAdamScheduleFree
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from src.utils import convert_timestamp_to_descending_timeunit, get_memory_usage
from src.mapper import Id2IndexMapperCreatorFromEventParquet, Str2IndexMapVector
from src.torch.data_collator import EventDataCollator
from src.torch.models.ple import PLEConfig, PiecewiseLinearEncoding
from src.constants import TIMESTAMP_DIVIDER
from src.lightning.optimizer_config import OptimizerConfig

PADDING = "longest"
TIMESTAMP_ORDER = "descending"


@dataclass
class Id2IndexMappingCollection:
    event_id: dict[int, int]
    url: dict[int, int]
    sku: dict[int, int]
    category: dict[int, int]


@dataclass
class TrainingData:
    client_ids: np.ndarray
    df_input: pl.DataFrame
    input_end_datetime: datetime


@dataclass
class DataCollection:
    relevant_client_ids: np.ndarray
    query_vectors: np.ndarray
    name_vectors: np.ndarray
    train: TrainingData
    valid: TrainingData


@dataclass
class EventTransformerOutput:
    logits: torch.FloatTensor | None = None


def load_mapping_collection(
    page_visit_path: str | Path,
    product_buy_path: str | Path,
    product_properties_path: str | Path,
    end_timestamp: datetime,
    propensity_category_path: str | Path,
    propensity_sku_path: str | Path,
    url_kwargs: dict[str, Any],
    sku_kwargs: dict[str, Any],
    category_kwargs: dict[str, Any],
) -> Id2IndexMappingCollection:
    """
    Create dictionaries to convert IDs to Indices based on event data up to end_timestamp.

    """
    logger.debug(f"load_mapping_collection: < {end_timestamp}")
    id2index_mapper_creator = Id2IndexMapperCreatorFromEventParquet(
        page_visit_path=page_visit_path,
        product_buy_path=product_buy_path,
        product_properties_path=product_properties_path,
        end_timestamp=end_timestamp,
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


def load_data(
    event_data_path: str | Path,
    product_properties_path: str | Path,
    relevant_client_ids_path: str | Path,
    id2index_mapping_collection: Id2IndexMappingCollection,
    end_datetime: datetime,
    sampling: float = 1.0,
    swap_train_valid: bool = False,
) -> DataCollection:
    """
    Return train and valid data.

    """
    df = (
        pl.read_parquet(event_data_path)
        .filter(pl.col("timestamp") < end_datetime)
        .cast(
            {
                "client_id": pl.UInt32,
                "timestamp": pl.Datetime,
                "event_id": pl.UInt8,
                "sku": pl.UInt32,
                "url": pl.UInt32,
                "query": pl.String,
            }
        )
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

    if sampling < 1.0:
        df = df.sample(fraction=sampling, seed=42)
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
        pl.col("price").fill_null(0),
    )

    # convert ids to indices
    sku_dtype = pl.UInt16 if len(id2index_mapping_collection.sku) + 1 < 2**16 else pl.UInt32
    url_dtype = pl.UInt16 if len(id2index_mapping_collection.url) + 1 < 2**16 else pl.UInt32
    df = df.with_columns(
        pl.col("event_id").replace_strict(id2index_mapping_collection.event_id, default=0, return_dtype=pl.UInt8),
        pl.col("sku").replace_strict(id2index_mapping_collection.sku, default=0, return_dtype=sku_dtype),
        pl.col("url").replace_strict(id2index_mapping_collection.url, default=0, return_dtype=url_dtype),
        pl.col("category").replace_strict(id2index_mapping_collection.category, default=0, return_dtype=pl.UInt16),
    )

    client_ids = df["client_id"].unique().sort().to_numpy()
    train_client_ids, valid_client_ids = train_test_split(client_ids, test_size=0.5, random_state=42, shuffle=True)
    if swap_train_valid:
        logger.info("Swapping train and valid data.")
        train_client_ids, valid_client_ids = valid_client_ids, train_client_ids
    train_client_ids = np.sort(train_client_ids)
    valid_client_ids = np.sort(valid_client_ids)
    train_data = TrainingData(
        client_ids=train_client_ids,
        df_input=df.filter(pl.col("client_id").is_in(train_client_ids)),
        input_end_datetime=end_datetime,
    )
    valid_data = TrainingData(
        client_ids=valid_client_ids,
        df_input=df.filter(pl.col("client_id").is_in(valid_client_ids)),
        input_end_datetime=end_datetime,
    )
    logger.debug(f"{len(relevant_client_ids)=:,}")
    logger.info(
        f"{len(train_data.client_ids)=:,}, "
        f"positive: {len(np.intersect1d(train_data.client_ids, relevant_client_ids)):,}"
    )
    logger.info(
        f"{len(valid_data.client_ids)=:,}, "
        f"positive: {len(np.intersect1d(valid_data.client_ids, relevant_client_ids)):,}"
    )

    return DataCollection(
        relevant_client_ids=relevant_client_ids,
        query_vectors=query_map_vector.vectors,
        name_vectors=name_map_vector.vectors,
        train=train_data,
        valid=valid_data,
    )


class EventDataset(Dataset):
    def __init__(
        self,
        relevant_client_ids: np.ndarray,
        client_ids: np.ndarray,
        query_vectors: np.ndarray,
        name_vectors: np.ndarray,
        event_df: pl.DataFrame,
        end_datetime: datetime,
        max_length: int = 256,
    ):
        super().__init__()
        self.query_vectors = torch.from_numpy(query_vectors)
        self.name_vectors = torch.from_numpy(name_vectors)

        self.client_ids: torch.Tensor | None = None
        self.client_indices: torch.Tensor | None = None
        self.timestamps: torch.Tensor | None = None
        self.event_ids: torch.Tensor | None = None
        self.skus: torch.Tensor | None = None
        self.urls: torch.Tensor | None = None
        self.queries: torch.Tensor | None = None
        self.categories: torch.Tensor | None = None
        self.prices: torch.Tensor | None = None
        self.names: torch.Tensor | None = None
        self._set_input_tensors(client_ids, event_df, end_datetime, max_length)
        assert len(client_ids) == len(self.client_ids), "client_ids must be same length."
        for c1, c2 in zip(client_ids, self.client_ids):
            assert c1 == c2, f"client_ids must be same order. {c1} != {c2}"

        # Create labels indicating whether client_ids are included in relevant_client_ids or not
        _relevant_client_ids = torch.from_numpy(relevant_client_ids).to(dtype=torch.int64)
        self.labels = torch.isin(self.client_ids, _relevant_client_ids).to(dtype=torch.uint8)
        logger.debug(f"positive rate: {self.labels.sum() / len(self.labels):.4f}")

    def _set_input_tensors(
        self,
        client_ids: np.ndarray,
        event_df: pl.DataFrame,
        end_datetime: datetime,
        max_length: int,
    ) -> None:
        """
        Create tensors for client_ids that exist in both client_ids and event_df

        """
        # preprocess
        client_ids_df = pl.from_numpy(client_ids.reshape(-1, 1).astype(np.uint32), schema=["client_id"])
        event_df = client_ids_df.join(event_df, on="client_id", how="inner", validate="1:m")
        # Truncate from the end time for each client to limit sequence length
        event_df = event_df.sort(["client_id", "timestamp"], descending=[False, True])
        event_df = event_df.filter(pl.col("timestamp").cum_count().over("client_id") <= max_length)
        # Convert timestamp to time difference from the end time
        event_df = convert_timestamp_to_descending_timeunit(event_df, end_datetime, TIMESTAMP_DIVIDER)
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

        # Store torch.Tensor in self
        self.client_ids = input_client_ids
        self.client_indices = torch.from_numpy(input_indices)
        self.timestamps = event_df["timestamp"].to_torch()
        self.event_ids = event_df["event_id"].to_torch()
        self.skus = event_df["sku"].to_torch()
        self.urls = event_df["url"].to_torch()
        self.queries = event_df["query"].to_torch()
        self.categories = event_df["category"].to_torch()
        self.prices = event_df["price"].to_torch()
        self.names = event_df["name"].to_torch()

        if len(self.client_ids) < len(client_ids_df):
            logger.warning(f"some clients are missing: {len(client_ids_df) - len(self.client_ids):,}")

    def __len__(self) -> int:
        return self.client_ids.shape[0]

    def __getitem__(self, idx: int) -> tuple[dict[str, torch.Tensor], dict[str, Any] | None]:
        indices = self.client_indices[idx]
        start = indices[0].item()
        end = indices[1].item() + 1

        features: dict[str, torch.Tensor] = {}
        features["timestamp"] = self.timestamps[start:end].to(dtype=torch.float32)
        features["event_id"] = self.event_ids[start:end].to(dtype=torch.long)
        features["sku"] = self.skus[start:end].to(dtype=torch.long)
        features["url"] = self.urls[start:end].to(dtype=torch.long)
        features["query"] = self.query_vectors[self.queries[start:end]].to(dtype=torch.float32) / 255.0
        features["category"] = self.categories[start:end].to(dtype=torch.long)
        features["price"] = self.prices[start:end].to(dtype=torch.float32) / 100.0
        features["name"] = self.name_vectors[self.names[start:end]].to(dtype=torch.float32) / 255.0

        if TIMESTAMP_ORDER == "ascending":
            start = features["timestamp"][0]
            end = features["timestamp"][-1]
            assert start >= end
        elif TIMESTAMP_ORDER == "descending":
            start = features["timestamp"][0]
            end = features["timestamp"][-1]
            assert start <= end
        else:
            raise ValueError(f"invalid TIMESTAMP_ORDER: {TIMESTAMP_ORDER}")

        labels: dict[str, Any] = {}
        labels["label"] = self.labels[idx].to(dtype=torch.float32)

        return (features, labels)


class EventDataModule(L.LightningDataModule):
    def __init__(
        self,
        data_collection: DataCollection,
        max_length: int = 256,
        batch_size: int = 8,
        val_batch_size: int = 8,
        pred_batch_size: int = 8,
        num_workers: int = 0,
    ):
        super().__init__()
        self.data_collection = data_collection
        self.max_length = max_length
        self.batch_size = batch_size
        self.val_batch_size = val_batch_size
        self.pred_batch_size = pred_batch_size
        self.num_workers = num_workers
        self.save_hyperparameters(ignore=["data_collection"])

        self.train_dataset: EventDataset | None = None
        self.val_dataset: EventDataset | None = None
        self.pred_dataset: EventDataset | None = None

    def setup(self, stage: str) -> None:
        if stage == "fit":
            self.train_dataset = EventDataset(
                relevant_client_ids=self.data_collection.relevant_client_ids,
                client_ids=self.data_collection.train.client_ids,
                query_vectors=self.data_collection.query_vectors,
                name_vectors=self.data_collection.name_vectors,
                event_df=self.data_collection.train.df_input,
                end_datetime=self.data_collection.train.input_end_datetime,
                max_length=self.max_length,
            )
            self.val_dataset = EventDataset(
                relevant_client_ids=self.data_collection.relevant_client_ids,
                client_ids=self.data_collection.valid.client_ids,
                query_vectors=self.data_collection.query_vectors,
                name_vectors=self.data_collection.name_vectors,
                event_df=self.data_collection.valid.df_input,
                end_datetime=self.data_collection.valid.input_end_datetime,
                max_length=self.max_length,
            )
        elif stage == "predict":
            # same as val
            self.pred_dataset = EventDataset(
                relevant_client_ids=self.data_collection.relevant_client_ids,
                client_ids=self.data_collection.valid.client_ids,
                query_vectors=self.data_collection.query_vectors,
                name_vectors=self.data_collection.name_vectors,
                event_df=self.data_collection.valid.df_input,
                end_datetime=self.data_collection.valid.input_end_datetime,
                max_length=self.max_length,
            )
        else:
            raise ValueError(f"{stage=} is not supported.")

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=EventDataCollator(padding=PADDING, max_length=self.max_length),
            pin_memory=True,
            drop_last=True,
            persistent_workers=False,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.val_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=EventDataCollator(padding=PADDING, max_length=self.max_length),
            pin_memory=True,
            drop_last=False,
            persistent_workers=False,
        )

    def predict_dataloader(self) -> DataLoader:
        return DataLoader(
            self.pred_dataset,
            batch_size=self.pred_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=EventDataCollator(padding=PADDING, max_length=self.max_length),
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


class EventTransformer(nn.Module):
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
        embed_dim: int = 512,
        num_heads: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.0,
        activation: Literal["relu", "gelu"] = "relu",
        num_encoder_layers: int = 1,
        head_type: Literal["linear"] = "linear",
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
        )
        self.input_linear = nn.Linear(input_dim, embed_dim, bias=True)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=True,
            bias=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_encoder_layers,
            norm=None,
            enable_nested_tensor=False,
            mask_check=True,
        )

        if head_type == "linear":
            self.head = nn.Linear(embed_dim, 1)
        else:
            raise NotImplementedError(f"head_type: {head_type}")

    def forward(
        self,
        features: dict[str, torch.Tensor],
        timestamp_encoded: torch.Tensor,
    ) -> EventTransformerOutput:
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
        z = z.sum(dim=1) / pooling_mask.sum(dim=1, keepdim=True)

        logits = self.head(z).squeeze(dim=1)

        return EventTransformerOutput(logits=logits)


class LitEventTransformer(L.LightningModule):
    def __init__(
        self,
        ple_timestamp: PiecewiseLinearEncoding,
        model: EventTransformer,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
    ):
        super().__init__()
        self.ple_timestamp = ple_timestamp
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.save_hyperparameters(ignore=["ple_timestamp", "model"])

        self.train_loss = torchmetrics.MeanMetric()
        self.train_advauc = torchmetrics.AUROC(task="binary")
        self.valid_loss = torchmetrics.MeanMetric()
        self.valid_advauc = torchmetrics.AUROC(task="binary")

    def training_step(
        self,
        batch: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]],
        batch_idx: int,
    ) -> torch.Tensor:
        self._assert_state_radam_schedule_free(is_train=True)

        features, labels = batch
        timestamp_encoded = self.ple_timestamp(features.pop("timestamp"))
        outputs: EventTransformerOutput = self.model(features, timestamp_encoded)

        loss = F.binary_cross_entropy_with_logits(
            outputs.logits,
            labels["label"].to(dtype=torch.float32),
            reduction="mean",
        )
        self.train_loss.update(loss.detach().item())
        self.train_advauc.update(
            outputs.logits.detach(),
            labels["label"].to(dtype=torch.uint8),
        )

        return loss

    def on_train_epoch_end(self) -> None:
        self.log("train/loss", self.train_loss.compute(), prog_bar=True, logger=True)
        self.log("train/advauc", self.train_advauc.compute(), prog_bar=True, logger=True)
        self.train_loss.reset()
        self.train_advauc.reset()
        self._set_state_radam_schedule_free(is_train=False)

    def validation_step(
        self,
        batch: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]],
        batch_idx: int,
    ) -> None:
        self._assert_state_radam_schedule_free(is_train=False)

        features, labels = batch
        timestamp_encoded = self.ple_timestamp(features.pop("timestamp"))
        outputs: EventTransformerOutput = self.model(features, timestamp_encoded)

        loss = F.binary_cross_entropy_with_logits(
            outputs.logits,
            labels["label"].to(dtype=torch.float32),
            reduction="mean",
        )
        self.valid_loss.update(loss.item())
        self.valid_advauc.update(
            outputs.logits.detach(),
            labels["label"].to(dtype=torch.uint8),
        )

    def on_validation_epoch_end(self) -> None:
        self.log("valid/loss", self.valid_loss.compute(), prog_bar=True, logger=True)
        self.log("valid/advauc", self.valid_advauc.compute(), prog_bar=True, logger=True)
        self.valid_loss.reset()
        self.valid_advauc.reset()

    def predict_step(
        self,
        batch: tuple[dict[str, torch.Tensor], None],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> np.ndarray:
        self._assert_state_radam_schedule_free(is_train=False)

        features, _ = batch
        timestamp_encoded = self.ple_timestamp(features.pop("timestamp"))
        outputs: EventTransformerOutput = self.model(features, timestamp_encoded)

        proba = outputs.logits.detach().sigmoid()
        return proba.cpu().numpy()

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = RAdamScheduleFree(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        optimizer_config = OptimizerConfig(optimizer=optimizer, lr_scheduler=None)
        return optimizer_config.dict()

    def on_train_epoch_start(self):
        self._set_state_radam_schedule_free(is_train=True)

    def on_validation_epoch_start(self):
        self._set_state_radam_schedule_free(is_train=False)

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


@hydra.main(config_path="conf", config_name="create_relevant_proba", version_base=None)
def main(config: DictConfig):
    # initialize
    hydra_config = HydraConfig.get()
    output_dir = Path(hydra_config.runtime.output_dir)
    logger.add(output_dir / "info.log", level="INFO")
    logger.debug(f"output_dir: {output_dir.as_posix()}")

    end_datetime = datetime.strptime(config.end_datetime, "%Y-%m-%d %H:%M:%S")

    # get mapping
    id2index_mapping_collection = load_mapping_collection(
        page_visit_path=config.mapper.page_visit_path,
        product_buy_path=config.mapper.product_buy_path,
        product_properties_path=config.mapper.product_properties_path,
        end_timestamp=end_datetime,
        propensity_category_path=config.mapper.propensity_category_path,
        propensity_sku_path=config.mapper.propensity_sku_path,
        url_kwargs=config.mapper.url,
        sku_kwargs=config.mapper.sku,
        category_kwargs=config.mapper.category,
    )

    # oof
    oof_list_client_ids: list[np.ndarray] = []
    oof_list_probas: list[np.ndarray] = []

    for i in range(2):
        logger.info(f"=== Start {i + 1}/2 fold ===")
        swap_train_valid = False if i == 0 else True

        # get data
        data_collection = load_data(
            event_data_path=config.data.event_data_path,
            product_properties_path=config.data.product_properties_path,
            relevant_client_ids_path=config.data.relevant_client_ids_path,
            id2index_mapping_collection=id2index_mapping_collection,
            end_datetime=end_datetime,
            sampling=config.data.get("sampling", 1.0),
            swap_train_valid=swap_train_valid,
        )
        datamodule = EventDataModule(
            data_collection=data_collection,
            max_length=config.max_length,
            batch_size=config.batch_size,
            val_batch_size=config.val_batch_size,
            pred_batch_size=config.pred_batch_size,
            num_workers=config.num_workers,
        )
        gc.collect()
        mem = get_memory_usage()
        logger.debug(f"data loaded: {mem / 1024**3:.3f} GB used")

        # create model
        ple_timestamp = create_ple_models(
            event_data_path=config.data.event_data_path,
            end_datetime=end_datetime,
            num_timestamp_bins=config.ple.num_timestamp_bins,
            max_length=config.max_length,
            save_config_dir=output_dir,
        )
        model = EventTransformer(
            num_event=len(id2index_mapping_collection.event_id) + 1,
            num_sku=len(id2index_mapping_collection.sku) + 1,
            num_url=len(id2index_mapping_collection.url) + 1,
            num_category=len(id2index_mapping_collection.category) + 1,
            num_timestamp_bins=ple_timestamp.num_bins,
            dim_event_embed=config.model.dim_event_embed,
            dim_sku_embed=config.model.dim_sku_embed,
            dim_url_embed=config.model.dim_url_embed,
            dim_category_embed=config.model.dim_category_embed,
            dim_timestamp=config.model.dim_timestamp,
            dim_query=16,
            dim_name=16,
            embed_dim=config.model.embed_dim,
            num_heads=config.model.num_heads,
            dim_feedforward=config.model.dim_feedforward,
            dropout=config.model.dropout,
            activation=config.model.activation,
            num_encoder_layers=config.model.num_encoder_layers,
            head_type=config.model.head_type,
        )
        modelmodule = LitEventTransformer(
            ple_timestamp,
            model,
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

        # train
        trainer = L.Trainer(
            logger=CSVLogger(save_dir=output_dir),
            callbacks=[
                RichModelSummary(max_depth=2),
                TQDMProgressBar(leave=True),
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

        # predict
        probas = trainer.predict(model=modelmodule, datamodule=datamodule)
        probas = np.concatenate(probas, axis=0)
        oof_list_client_ids.append(data_collection.valid.client_ids)
        oof_list_probas.append(probas)

    if not config.fast_dev_run:
        # save oof
        oof_client_ids = np.concatenate(oof_list_client_ids, axis=0)
        oof_probas = np.concatenate(oof_list_probas, axis=0)
        oof_df = pl.DataFrame(
            {
                "client_id": oof_client_ids.tolist(),
                "proba": oof_probas.tolist(),
            }
        )
        oof_df = oof_df.with_columns(
            pl.col("client_id").is_in(data_collection.relevant_client_ids).cast(pl.UInt8).alias("flag_relevant")
        )
        total_advauc = roc_auc_score(
            y_true=oof_df["flag_relevant"].to_numpy(),
            y_score=oof_df["proba"].to_numpy(),
        )
        logger.info(f"total_advauc: {total_advauc:.4f}")
        oof_df.write_csv(output_dir / "client_adversarial_proba.csv")

        # Plotting the distribution of the probabilities
        plt.figure(figsize=(10, 6))
        plt.hist(
            oof_df.filter(pl.col("flag_relevant") == 0)["proba"].to_numpy(),
            bins=100,
            alpha=0.5,
            label="Not Relevant",
            color="blue",
            density=True,
        )
        plt.hist(
            oof_df.filter(pl.col("flag_relevant") == 1)["proba"].to_numpy(),
            bins=100,
            alpha=0.5,
            label="Relevant",
            color="orange",
            density=True,
        )
        plt.xlabel("Probability")
        plt.ylabel("Frequency")
        plt.title("Distribution of Probabilities for Relevant and Not Relevant Clients")
        plt.legend()
        plt.grid()
        plt.savefig(output_dir / "probability_distribution.png")
        plt.close()

        # calibration plot
        prob_true, prob_pred = calibration_curve(
            oof_df["flag_relevant"].to_numpy(),
            oof_df["proba"].to_numpy(),
            n_bins=50,
        )
        plt.figure(figsize=(10, 8))
        plt.plot(prob_pred, prob_true, marker="o", linewidth=1, label="Model")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
        plt.xlabel("Predicted Probability")
        plt.ylabel("True Probability")
        plt.title("Calibration Plot")
        plt.legend(loc="best")
        plt.grid(True)
        plt.savefig(output_dir / "calibration_plot.png")
        plt.close()

        # proba stats
        res = (
            oof_df.group_by("flag_relevant")
            .agg(
                pl.col("client_id").n_unique().alias("num_clients"),
                pl.col("proba").sum().alias("sum_proba"),
                pl.col("proba").mean().alias("mean_proba"),
                pl.col("proba").min().alias("min_proba"),
                pl.col("proba").quantile(0.1).alias("q10_proba"),
                pl.col("proba").quantile(0.2).alias("q20_proba"),
                pl.col("proba").quantile(0.3).alias("q30_proba"),
                pl.col("proba").quantile(0.4).alias("q40_proba"),
                pl.col("proba").quantile(0.5).alias("q50_proba"),
                pl.col("proba").quantile(0.6).alias("q60_proba"),
                pl.col("proba").quantile(0.7).alias("q70_proba"),
                pl.col("proba").quantile(0.8).alias("q80_proba"),
                pl.col("proba").quantile(0.9).alias("q90_proba"),
                pl.col("proba").max().alias("max_proba"),
            )
            .to_pandas()
        )
        res.transpose().to_csv(output_dir / "proba_stats.csv", index=True)


if __name__ == "__main__":
    main()
