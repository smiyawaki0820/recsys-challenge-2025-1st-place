from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from loguru import logger
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD


@dataclass
class SVDCollection:
    id_to_idx_map: dict[Any, int]
    svd_embeddings: np.ndarray


def get_svd_collection(
    df: pl.DataFrame,
    item_column: str,
    event_weight_map: dict[int, float],
    min_n_clients_per_item: int = 1,
    min_n_items_per_client: int = 1,
    n_components: int = 64,
) -> SVDCollection:
    _use_event_ids = list(event_weight_map.keys())
    _svd_df = (
        df.filter(pl.col("event_id").is_in(_use_event_ids))
        .select("client_id", "event_id", item_column)
        .with_columns(
            pl.col("event_id").replace_strict(event_weight_map, default=0.0, return_dtype=pl.Float32).alias("weight")
        )
        .group_by("client_id", item_column)
        .agg(pl.col("weight").max())
        .filter(pl.col("weight") > 0.0)
        .with_columns(
            pl.col("client_id").n_unique().over(item_column).alias("n_clients_per_item"),
            pl.col(item_column).n_unique().over("client_id").alias("n_items_per_client"),
        )
        .filter(
            pl.col("n_clients_per_item") >= min_n_clients_per_item,
            pl.col("n_items_per_client") >= min_n_items_per_client,
        )
        .sort("client_id", item_column)  # for reproducibility
    )

    _client_ids = _svd_df["client_id"].unique().to_numpy()
    _item_ids = _svd_df[item_column].unique().to_numpy()
    _client_id_to_idx_map = {client_id: idx for idx, client_id in enumerate(_client_ids)}
    _item_id_to_idx_map = {item_id: idx for idx, item_id in enumerate(_item_ids)}
    logger.debug(f"client-{item_column}: {len(_client_ids):,} - {len(_item_ids):,}")

    data = _svd_df["weight"].to_numpy()
    rows = _svd_df["client_id"].replace_strict(_client_id_to_idx_map, return_dtype=pl.UInt32).to_numpy()
    cols = _svd_df[item_column].replace_strict(_item_id_to_idx_map, return_dtype=pl.UInt32).to_numpy()
    sparse_matrix = csr_matrix((data, (rows, cols)), shape=(len(_client_ids), len(_item_ids)))
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        n_iter=5,
        random_state=42,
        tol=0.0,
    )
    item_embeddings = svd.fit_transform(sparse_matrix.T)

    explained_variance = svd.explained_variance_ratio_.sum()
    density = sparse_matrix.nnz / (sparse_matrix.shape[0] * sparse_matrix.shape[1])
    logger.debug(f"Explained variance: {explained_variance:.4f}")
    logger.debug(f"Sparsity: {1 - density:.4f}")

    # assign zero-vector to idx = 0
    id_to_idx_map = {item_id: idx + 1 for item_id, idx in _item_id_to_idx_map.items()}
    item_embeddings = np.vstack((np.zeros((1, n_components), dtype=np.float32), item_embeddings), dtype=np.float32)
    mem = item_embeddings.nbytes / 1024**2
    logger.info(f"svd_{item_column}_vectors: {item_embeddings.shape} - {mem:.2f} MB")
    return SVDCollection(
        id_to_idx_map=id_to_idx_map,
        svd_embeddings=item_embeddings,
    )
