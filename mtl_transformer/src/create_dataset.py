import argparse
import math
import os
from datetime import datetime
from enum import Enum

import lightning as L
import numpy as np
import polars as pl
import torch
import torch.nn as nn
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset
from torchmetrics.classification import AUROC, MultilabelAccuracy
from tqdm import tqdm

DATASET_DIR = "./dataset/ubc_data"

SAVE_DIR = "./dataset"
INPUT_DIR = os.path.join(DATASET_DIR, "input")
TARGET_DIR = os.path.join(DATASET_DIR, "target")
ONLY_RELEVANT_CLIENTS = True


INPUT_END_DATETIME = datetime(2022, 10, 13, 0, 0, 0)

TARGET_START_DATETIME = datetime(2022, 10, 13, 0, 0, 0)
TARGET_END_DATETIME = datetime(2022, 11, 11, 0, 0, 0)

CANDIDATES_STATS_COLS = [
    "sku_add_count",
    "category_add_count",
    "price_add_count",
    "sku_buy_count",
    "category_buy_count",
    "price_buy_count",
    "sku_remove_count",
    "category_remove_count",
    "price_remove_count",
]


STATS_COLS = [
    "add_flag",
    "unique_add_sku",
    "unique_add_category",
    "unique_add_price",
    "unique_add_name",
    "add_price_mean",
    "buy_flag",
    "unique_buy_sku",
    "unique_buy_category",
    "unique_buy_price",
    "unique_buy_name",
    "buy_price_mean",
    "remove_flag",
    "unique_remove_sku",
    "unique_remove_category",
    "unique_remove_price",
    "unique_remove_name",
    "remove_price_mean",
    "page_visit_flag",
    "unique_url",
    "search_query_flag",
    "unique_search_query",
    "all_from_last_to_end_days",
    "min_all_from_first_to_end_days",
    "all_duration_days",
    "unique_all_timestamp",
    "add_from_last_to_end_days",
    "min_add_from_first_to_end_days",
    "add_duration_days",
    "unique_add_timestamp",
    "buy_from_last_to_end_days",
    "min_buy_from_first_to_end_days",
    "buy_duration_days",
    "unique_buy_timestamp",
    "remove_from_last_to_end_days",
    "min_remove_from_first_to_end_days",
    "remove_duration_days",
    "unique_remove_timestamp",
    "visit_from_last_to_end_days",
    "min_visit_from_first_to_end_days",
    "visit_duration_days",
    "unique_visit_timestamp",
    "search_from_last_to_end_days",
    "min_search_from_first_to_end_days",
    "search_duration_days",
    "unique_search_timestamp",
]


class EventType(Enum):
    PAD_IDX = 0
    MASK = 1
    PRODUCT_BUY = 2
    ADD_TO_CART = 3
    REMOVE_FROM_CART = 4
    PAGE_VISIT = 5
    SEARCH_QUERY = 6


def filter_by_client_id(df, client_ids):
    df = df.filter(pl.col("client_id").is_in(client_ids))
    return df


def filter_by_dt_range(df, start_datetime, end_datetime):
    df = df.filter(
        (start_datetime < pl.col("timestamp")) & (pl.col("timestamp") < end_datetime)
    )
    return df


def count_target_column_value(
    df: pl.DataFrame,
    candidates: np.ndarray,
    action_type: str,
    target_column: str,
) -> pl.DataFrame:
    assert target_column in ["sku", "category", "price"]

    target_df = df.filter(pl.col(target_column).is_in(candidates))
    count_df = target_df.group_by("client_id", target_column).len(
        f"{target_column}_{action_type}_count"
    )
    candidate_item_df = pl.DataFrame({target_column: candidates})
    all_combinations_df = count_df.select(pl.col("client_id").unique()).join(
        candidate_item_df, how="cross"
    )
    candidate_item_count_df = (
        all_combinations_df.join(count_df, on=["client_id", target_column], how="left")
        .fill_null(0)
        .sort("client_id", target_column)
        .group_by("client_id")
        .agg(
            pl.col(f"{target_column}_{action_type}_count").sort_by(target_column),
        )
    )
    return candidate_item_count_df


def add_timestamp_feature(
    df: pl.DataFrame,
    action_type: str,
    end_timestamp: datetime,
) -> pl.DataFrame:
    timestamp_feature_df = df.group_by("client_id").agg(
        (end_timestamp - pl.col("timestamp").max())
        .dt.total_days()
        .alias(f"{action_type}_from_last_to_end_days"),
        (end_timestamp - pl.col("timestamp").min())
        .dt.total_days()
        .alias(f"min_{action_type}_from_first_to_end_days"),
        (pl.col("timestamp").max() - pl.col("timestamp").min())
        .dt.total_days()
        .alias(f"{action_type}_duration_days"),
        pl.col("timestamp").n_unique().alias(f"unique_{action_type}_timestamp"),
    )
    return timestamp_feature_df


def calc_sku_statistical_feature(
    df: pl.DataFrame,
    candidate_sku: np.ndarray,
    candidate_cat: np.ndarray,
    candidate_price: np.ndarray,
    relevant_clients: np.ndarray,
    action_type: str,
    last_timestamp: datetime,
) -> pl.DataFrame:
    assert action_type in ["add", "buy", "remove"]
    sku_stats_df = pl.DataFrame({"client_id": relevant_clients})
    sku_stats_df = sku_stats_df.with_columns(
        pl.when(pl.col("client_id").is_in(df["client_id"]))
        .then(1)
        .otherwise(0)
        .alias(f"{action_type}_flag")
    )

    # candidate sku/category/price count
    sku_count_df = count_target_column_value(df, candidate_sku, action_type, "sku")
    cat_count_df = count_target_column_value(df, candidate_cat, action_type, "category")
    price_count_df = count_target_column_value(
        df, candidate_price, action_type, "price"
    )

    # unique sku/category/price/name count
    unique_count_df = (
        df.select("client_id", "sku", "category", "price", "name")
        .group_by("client_id")
        .n_unique()
        .rename(
            {
                "sku": f"unique_{action_type}_sku",
                "category": f"unique_{action_type}_category",
                "price": f"unique_{action_type}_price",
                "name": f"unique_{action_type}_name",
            },
        )
    )

    # avg price
    avg_price_df = df.group_by("client_id").agg(
        pl.col("price").mean().alias(f"{action_type}_price_mean")
    )

    sku_stats_df = (
        sku_stats_df.join(sku_count_df, on="client_id", how="left")
        .join(cat_count_df, on="client_id", how="left")
        .join(price_count_df, on="client_id", how="left")
        .join(unique_count_df, on="client_id", how="left")
        .join(avg_price_df, on="client_id", how="left")
    )

    sku_stats_df = (
        sku_stats_df.with_columns(
            pl.col(f"sku_{action_type}_count").fill_null([0] * 100),
            pl.col(f"category_{action_type}_count").fill_null([0] * 100),
            pl.col(f"price_{action_type}_count").fill_null([0] * 100),
        )
        .fill_null(0)
        .with_columns(
            pl.col(f"sku_{action_type}_count").list.to_array(100),
            pl.col(f"category_{action_type}_count").list.to_array(100),
            pl.col(f"price_{action_type}_count").list.to_array(100),
        )
    )
    timefeatures_df = add_timestamp_feature(df, action_type, last_timestamp)

    sku_stats_df = sku_stats_df.join(
        timefeatures_df, on="client_id", how="left"
    ).fill_null(0)

    return sku_stats_df


def calc_url_statistical_feature(
    df: pl.DataFrame,
    relevant_clients: np.ndarray,
    action_type: str,
    last_timestamp: datetime,
):
    stats_df = pl.DataFrame({"client_id": relevant_clients})
    stats_df = stats_df.with_columns(
        pl.when(pl.col("client_id").is_in(df["client_id"]))
        .then(1)
        .otherwise(0)
        .alias("page_visit_flag")
    )
    url_stats_df = df.group_by("client_id").agg(
        pl.col("url").n_unique().alias("unique_url"),
    )

    timefeatures_df = add_timestamp_feature(df, action_type, last_timestamp)
    stats_df = stats_df.join(timefeatures_df, on="client_id", how="left").fill_null(0)

    stats_df = stats_df.join(url_stats_df, on="client_id", how="left").fill_null(0)
    return stats_df


def calc_search_statistical_feature(
    df: pl.DataFrame,
    relevant_clients: np.ndarray,
    action_type: str,
    last_timestamp: datetime,
):
    stats_df = pl.DataFrame({"client_id": relevant_clients})
    stats_df = stats_df.with_columns(
        pl.when(pl.col("client_id").is_in(df["client_id"]))
        .then(1)
        .otherwise(0)
        .alias("search_query_flag")
    )
    search_stats_df = df.group_by("client_id").agg(
        pl.col("query").n_unique().alias("unique_search_query"),
    )
    timefeatures_df = add_timestamp_feature(df, action_type, last_timestamp)
    stats_df = stats_df.join(timefeatures_df, on="client_id", how="left").fill_null(0)

    stats_df = stats_df.join(search_stats_df, on="client_id", how="left").fill_null(0)
    return stats_df


def save_dataframe(df, save_dir, mode="all"):
    save_dir = os.path.join(save_dir, mode)
    os.makedirs(save_dir, exist_ok=True)

    stats_feats = df.select(STATS_COLS).to_numpy()
    scaler = MinMaxScaler()
    scaled_stats_features = scaler.fit_transform(stats_feats)

    file_name = "stats_features.npy"
    save_path = os.path.join(save_dir, file_name)
    print(f"Saveing {file_name}")
    np.save(save_path, scaled_stats_features)

    df = df.drop(CANDIDATES_STATS_COLS + STATS_COLS)
    col_names = df.columns

    for col_name in col_names:
        array = df[col_name].to_numpy()
        file_name = col_name + ".npy"
        print(f"Saveing {mode} {file_name}")
        save_path = os.path.join(save_dir, file_name)
        np.save(save_path, array)


def select_add_clients(df, candidate_sku, candidate_cat):
    df = df.filter(pl.col("timestamp") > INPUT_END_DATETIME)
    df = df.filter(
        pl.col("sku").is_in(candidate_sku) | pl.col("category").is_in(candidate_cat)
    )
    target_client_ids = df["client_id"].unique().to_numpy()
    return target_client_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset_type",
        type=str,
        default="local",
        choices=["sample", "local", "sub"],
        required=True,
    )
    parser.add_argument(
        "--add_clients",
        action="store_true",
    )
    parser.add_argument(
        "--split_data",
        action="store_true",
    )
    args = parser.parse_args()
    dataset_type = args.dataset_type
    add_clients = args.add_clients
    split_data = args.split_data

    # 1. Load ubc_data
    relevant_client_ids = np.load(os.path.join(INPUT_DIR, "relevant_clients.npy"))
    candidate_sku = np.load(os.path.join(TARGET_DIR, "propensity_sku.npy"))
    candidate_cat = np.load(os.path.join(TARGET_DIR, "propensity_category.npy"))

    # For testing, limit to 5000 clients
    product_buy_df = pl.read_parquet(os.path.join(DATASET_DIR, "product_buy.parquet"))
    product_prop_df = pl.read_parquet(
        os.path.join(DATASET_DIR, "product_properties.parquet")
    )
    product_buy_with_prop_df = product_buy_df.join(
        product_prop_df, on="sku", how="left"
    )

    if add_clients:
        print("Adding selected clients")
        target_client_ids = select_add_clients(
            product_buy_with_prop_df, candidate_sku, candidate_cat
        )
        relevant_client_ids = np.union1d(relevant_client_ids, target_client_ids)
    else:
        print("Only using relevant clients")

    if dataset_type == "sample":
        relevant_client_ids = np.random.choice(relevant_client_ids, 5000)

    add_to_cart_df = pl.read_parquet(os.path.join(DATASET_DIR, "add_to_cart.parquet"))
    add_to_cart_df = filter_by_client_id(add_to_cart_df, relevant_client_ids)
    page_visit_df = pl.read_parquet(os.path.join(DATASET_DIR, "page_visit.parquet"))
    page_visit_df = filter_by_client_id(page_visit_df, relevant_client_ids)
    product_buy_df = pl.read_parquet(os.path.join(DATASET_DIR, "product_buy.parquet"))
    product_buy_df = filter_by_client_id(product_buy_df, relevant_client_ids)
    remove_from_cart_df = pl.read_parquet(
        os.path.join(DATASET_DIR, "remove_from_cart.parquet")
    )
    remove_from_cart_df = filter_by_client_id(remove_from_cart_df, relevant_client_ids)
    search_query_df = pl.read_parquet(os.path.join(DATASET_DIR, "search_query.parquet"))
    search_query_df = filter_by_client_id(search_query_df, relevant_client_ids)

    if dataset_type in ["sample", "local"]:
        print("filter clients")
        add_to_cart_df = add_to_cart_df.filter(pl.col("timestamp") < INPUT_END_DATETIME)
        page_visit_df = page_visit_df.filter(pl.col("timestamp") < INPUT_END_DATETIME)
        product_buy_df = product_buy_df.filter(pl.col("timestamp") < INPUT_END_DATETIME)
        remove_from_cart_df = remove_from_cart_df.filter(
            pl.col("timestamp") < INPUT_END_DATETIME
        )
        search_query_df = search_query_df.filter(
            pl.col("timestamp") < INPUT_END_DATETIME
        )
    elif dataset_type == "sub":
        add_to_cart_df = add_to_cart_df.filter(
            pl.col("timestamp") <= TARGET_END_DATETIME
        )
        page_visit_df = page_visit_df.filter(pl.col("timestamp") <= TARGET_END_DATETIME)
        product_buy_df = product_buy_df.filter(
            pl.col("timestamp") <= TARGET_END_DATETIME
        )
        remove_from_cart_df = remove_from_cart_df.filter(
            pl.col("timestamp") <= TARGET_END_DATETIME
        )
        search_query_df = search_query_df.filter(
            pl.col("timestamp") <= TARGET_END_DATETIME
        )

    # 2. make user stats data
    candidate_price = np.arange(100)

    buy_with_prop_df = product_buy_df.join(product_prop_df, on="sku", how="inner")
    add_with_prop_df = add_to_cart_df.join(product_prop_df, on="sku", how="inner")
    remove_with_prop_df = remove_from_cart_df.join(
        product_prop_df, on="sku", how="inner"
    )
    LAST_TIMESTAMP = (
        TARGET_END_DATETIME if dataset_type == "sub" else INPUT_END_DATETIME
    )
    add_stats_df = calc_sku_statistical_feature(
        add_with_prop_df,
        candidate_sku,
        candidate_cat,
        candidate_price,
        relevant_client_ids,
        "add",
        LAST_TIMESTAMP,
    )

    buy_stats_df = calc_sku_statistical_feature(
        buy_with_prop_df,
        candidate_sku,
        candidate_cat,
        candidate_price,
        relevant_client_ids,
        "buy",
        LAST_TIMESTAMP,
    )
    remove_stats_df = calc_sku_statistical_feature(
        remove_with_prop_df,
        candidate_sku,
        candidate_cat,
        candidate_price,
        relevant_client_ids,
        "remove",
        LAST_TIMESTAMP,
    )

    visit_stats_df = calc_url_statistical_feature(
        page_visit_df, relevant_client_ids, "visit", LAST_TIMESTAMP
    )

    search_stats_df = calc_search_statistical_feature(
        search_query_df, relevant_client_ids, "search", LAST_TIMESTAMP
    )

    all_timestamp_df = pl.concat(
        [
            add_with_prop_df.select(["client_id", "timestamp"]),
            buy_with_prop_df.select(["client_id", "timestamp"]),
            remove_with_prop_df.select(["client_id", "timestamp"]),
            page_visit_df.select(["client_id", "timestamp"]),
            search_query_df.select(["client_id", "timestamp"]),
        ]
    )
    all_timefeature_df = add_timestamp_feature(all_timestamp_df, "all", LAST_TIMESTAMP)

    stats_df = (
        add_stats_df.join(buy_stats_df, on="client_id", how="inner")
        .join(remove_stats_df, on="client_id", how="inner")
        .join(visit_stats_df, on="client_id", how="inner")
        .join(search_stats_df, on="client_id", how="inner")
        .join(all_timefeature_df, on="client_id", how="inner")
    )
    del add_stats_df, buy_stats_df, remove_stats_df, visit_stats_df, search_stats_df

    # 3. Mapping original id
    # Mapping starts from 3 (PAD_IDX=0, MASK=1, UNK=2)
    start_id = 3
    mapping_skus = np.sort(product_prop_df["sku"].unique().to_numpy())
    sku2id_mapping = {
        sku_id: i for i, sku_id in enumerate(mapping_skus, start=start_id)
    }
    product_buy_df = product_buy_df.with_columns(
        pl.col("sku").replace(sku2id_mapping, default=2).alias("sku_id")
    )
    add_to_cart_df = add_to_cart_df.with_columns(
        pl.col("sku").replace(sku2id_mapping, default=2).alias("sku_id")
    )
    remove_from_cart_df = remove_from_cart_df.with_columns(
        pl.col("sku").replace(sku2id_mapping, default=2).alias("sku_id")
    )

    # Mapping starts from 3 (PAD_IDX=0, MASK=1, UNK=2)
    pv_for_mapping_df = pl.read_parquet(os.path.join(DATASET_DIR, "page_visit.parquet"))
    pv_for_mapping_df = pv_for_mapping_df.filter(
        pl.col("client_id").is_in(relevant_client_ids)
    )

    MIN_CNT = 10
    url_count_df = pv_for_mapping_df.group_by("url").len("count")
    mapping_urls = url_count_df.filter(pl.col("count") >= MIN_CNT)["url"].to_numpy()
    mapping_urls = np.sort(mapping_urls)
    url2id_mapping = {
        url_id: i for i, url_id in enumerate(mapping_urls, start=start_id)
    }
    page_visit_df = page_visit_df.with_columns(
        pl.col("url").replace(url2id_mapping, default=2).alias("url_id")
    )
    del pv_for_mapping_df

    product_prop_df = product_prop_df.with_columns(
        pl.col("sku").replace(sku2id_mapping, default=2).alias("sku_id"),
        (pl.col("category") + 2).alias("category_id"),
        (pl.col("price") + 2).alias("price_id"),
    )

    # Mapping starts from 3 (PAD_IDX=0, MASK=1, UNK=2)
    # Convert string to list[pl.int64]
    search_query_df = search_query_df.with_columns(
        pl.col("query")
        .str.extract_all(r"\d+")  # 文字列中の数値をすべて抽出 (結果は List[String] 型)
        .list.eval(pl.element().cast(pl.Int64), parallel=True)
        .alias("word_ids")
    )

    # Adding 2 to word_ids for PAD_IDX and MASK
    query_id_offset = 2
    search_query_df = search_query_df.with_columns(
        pl.col("word_ids").list.eval(pl.element() + query_id_offset)
    )

    product_prop_df = product_prop_df.with_columns(
        pl.col("name")
        .str.extract_all(r"\d+")
        .list.eval(pl.element().cast(pl.Int64), parallel=True)
        .alias("word_ids")
    )
    # Adding 2 to word_ids for PAD_IDX and MASK
    product_prop_df = product_prop_df.with_columns(
        pl.col("word_ids").list.eval(pl.element() + query_id_offset)
    )

    target_cols = [
        "client_id",
        "event_type",
        "timestamp",
        "sku_id",
        "url_id",
        "word_ids",
        "category_id",
        "price_id",
    ]
    add_to_cart_df = add_to_cart_df.join(product_prop_df, on="sku_id", how="inner")
    add_to_cart_df = add_to_cart_df.with_columns(
        pl.lit(EventType.ADD_TO_CART.value).alias("event_type"),
        pl.lit(-1).alias("url_id").cast(pl.Int64),
    ).select(target_cols)

    product_buy_df = product_buy_df.join(product_prop_df, on="sku_id", how="inner")
    product_buy_df = product_buy_df.with_columns(
        pl.lit(EventType.PRODUCT_BUY.value).alias("event_type"),
        pl.lit(-1).alias("url_id").cast(pl.Int64),
    ).select(target_cols)

    remove_from_cart_df = remove_from_cart_df.join(
        product_prop_df, on="sku_id", how="inner"
    )
    remove_from_cart_df = remove_from_cart_df.with_columns(
        pl.lit(EventType.REMOVE_FROM_CART.value).alias("event_type"),
        pl.lit(-1).alias("url_id").cast(pl.Int64),
    ).select(target_cols)

    page_visit_df = page_visit_df.with_columns(
        pl.lit(EventType.PAGE_VISIT.value).alias("event_type"),
        pl.lit(-1).alias("sku_id").cast(pl.Int64),
        pl.lit([-1] * 16).alias("word_ids"),
        pl.lit(-1).alias("category_id").cast(pl.Int64),
        pl.lit(-1).alias("price_id").cast(pl.Int64),
    ).select(target_cols)

    search_query_df = search_query_df.with_columns(
        pl.lit(EventType.SEARCH_QUERY.value).alias("event_type"),
        pl.lit(-1).alias("sku_id").cast(pl.Int64),
        pl.lit(-1).alias("url_id").cast(pl.Int64),
        pl.lit(-1).alias("category_id").cast(pl.Int64),
        pl.lit(-1).alias("price_id").cast(pl.Int64),
    ).select(target_cols)

    event_df = pl.concat(
        [
            add_to_cart_df,
            product_buy_df,
            remove_from_cart_df,
            page_visit_df.unique(),
            search_query_df.unique(),
        ]
    )

    OFFSET = 2  # Offset for PAD_IDX and MASK
    event_df = event_df.with_columns(
        (LAST_TIMESTAMP - pl.col("timestamp")).dt.total_days().alias("diff_days")
        + OFFSET,
        (LAST_TIMESTAMP - pl.col("timestamp")).dt.total_days().alias("diff_weeks") // 7
        + OFFSET,
    )

    input_df = event_df.group_by("client_id").agg(
        [
            pl.col("timestamp").sort(),
            pl.col("event_type").sort_by("timestamp"),
            pl.col("sku_id").sort_by("timestamp"),
            pl.col("url_id").sort_by("timestamp"),
            pl.col("word_ids").sort_by("timestamp"),
            pl.col("category_id").sort_by("timestamp"),
            pl.col("price_id").sort_by("timestamp"),
            pl.col("diff_days").sort_by("timestamp"),
            pl.col("diff_weeks").sort_by("timestamp"),
        ]
    )

    # 4. Create target data
    product_buy_df = pl.read_parquet(os.path.join(DATASET_DIR, "product_buy.parquet"))
    add_to_cart_df = pl.read_parquet(os.path.join(DATASET_DIR, "add_to_cart.parquet"))
    product_properties_df = pl.read_parquet(
        os.path.join(DATASET_DIR, "product_properties.parquet")
    )

    product_buy_df = product_buy_df.filter(TARGET_START_DATETIME < pl.col("timestamp"))
    add_to_cart_df = add_to_cart_df.filter(TARGET_START_DATETIME < pl.col("timestamp"))

    product_buy_df = product_buy_df.join(product_properties_df, on="sku")
    add_to_cart_df = add_to_cart_df.join(product_properties_df, on="sku")

    agg_product_buy_df = product_buy_df.group_by("client_id").agg(
        pl.col("sku").alias("buy_sku"),
        pl.col("category").alias("buy_cat"),
        pl.col("price").alias("buy_price"),
    )

    agg_add_to_cart_df = add_to_cart_df.group_by("client_id").agg(
        pl.col("sku").alias("add_sku"),
        pl.col("category").alias("add_cat"),
        pl.col("price").alias("add_price"),
    )

    target_df = agg_product_buy_df.join(
        agg_add_to_cart_df,
        on="client_id",
        how="full",
        coalesce=True,
    )

    sku_candidates = np.load(os.path.join(TARGET_DIR, "propensity_sku.npy"))
    cat_candidates = np.load(os.path.join(TARGET_DIR, "propensity_category.npy"))
    price_candidate = np.arange(0, 100)

    client_ids = []

    buy_sku_labels = []
    buy_cat_labels = []
    buy_price_labels = []

    add_sku_labels = []
    add_cat_labels = []
    add_price_labels = []

    contain_buy_sku_label = []
    contain_buy_cat_label = []
    contain_buy_price_label = []

    contain_add_sku_label = []
    contain_add_cat_label = []
    contain_add_price_label = []

    for i in tqdm(range(len(target_df))):
        client_id = target_df["client_id"][i]

        if target_df["buy_sku"][i] is None:
            buy_sku = np.array([-1])
            buy_cat = np.array([-1])
            buy_price = np.array([-1])
        else:
            buy_sku = target_df["buy_sku"][i].to_numpy()
            buy_cat = target_df["buy_cat"][i].to_numpy()
            buy_price = target_df["buy_price"][i].to_numpy()

        if target_df["add_sku"][i] is None:
            add_sku = np.array([-1])
            add_cat = np.array([-1])
            add_price = np.array([-1])
        else:
            add_sku = target_df["add_sku"][i].to_numpy()
            add_cat = target_df["add_cat"][i].to_numpy()
            add_price = target_df["add_price"][i].to_numpy()

        buy_sku_label = np.isin(sku_candidates, buy_sku).astype(np.int32)
        buy_cat_label = np.isin(cat_candidates, buy_cat).astype(np.int32)
        buy_price_label = np.isin(price_candidate, buy_price).astype(np.int32)

        add_sku_label = np.isin(sku_candidates, add_sku).astype(np.int32)
        add_cat_label = np.isin(cat_candidates, add_cat).astype(np.int32)
        add_price_label = np.isin(price_candidate, add_price).astype(np.int32)

        client_ids.append(client_id)
        buy_sku_labels.append(buy_sku_label)
        buy_cat_labels.append(buy_cat_label)
        buy_price_labels.append(buy_price_label)

        add_sku_labels.append(add_sku_label)
        add_cat_labels.append(add_cat_label)
        add_price_labels.append(add_price_label)

        contain_buy_sku_label.append(1 if np.sum(buy_sku_label) > 0 else 0)
        contain_buy_cat_label.append(1 if np.sum(buy_cat_label) > 0 else 0)
        contain_buy_price_label.append(1 if np.sum(buy_price_label) > 0 else 0)

        contain_add_sku_label.append(1 if np.sum(add_sku_label) > 0 else 0)
        contain_add_cat_label.append(1 if np.sum(add_cat_label) > 0 else 0)
        contain_add_price_label.append(1 if np.sum(add_price_label) > 0 else 0)

    data = {
        "client_id": client_ids,
        "buy_sku_label": buy_sku_labels,
        "buy_cat_label": buy_cat_labels,
        "buy_price_label": buy_price_labels,
        "add_sku_label": add_sku_labels,
        "add_cat_label": add_cat_labels,
        "add_price_label": add_price_labels,
        "contain_buy_sku_label": contain_buy_sku_label,
        "contain_buy_cat_label": contain_buy_cat_label,
        "contain_buy_price_label": contain_buy_price_label,
        "contain_add_sku_label": contain_add_sku_label,
        "contain_add_cat_label": contain_add_cat_label,
        "contain_add_price_label": contain_add_price_label,
    }

    schema = {
        "client_id": pl.Int64,
        "buy_sku_label": pl.List(pl.Int32),
        "buy_cat_label": pl.List(pl.Int32),
        "buy_price_label": pl.List(pl.Int32),
        "add_sku_label": pl.List(pl.Int32),
        "add_cat_label": pl.List(pl.Int32),
        "add_price_label": pl.List(pl.Int32),
        "contain_buy_sku_label": pl.Int32,
        "contain_buy_cat_label": pl.Int32,
        "contain_buy_price_label": pl.Int32,
        "contain_add_sku_label": pl.Int32,
        "contain_add_cat_label": pl.Int32,
        "contain_add_price_label": pl.Int32,
    }

    label_df = pl.from_dicts(data=data, schema=schema)

    del data

    all_df = input_df.join(label_df, on="client_id", how="left")

    del input_df, label_df
    # If a client has no buy or add actions, the corresponding label will be null
    # Fill null values for labels and convert to int32
    # When training, filled values will be ignored
    all_df = all_df.with_columns(
        pl.col("contain_buy_price_label").is_null().cast(pl.Int32).alias("is_churn"),
        pl.col("contain_add_price_label").is_null().cast(pl.Int32).alias("is_add"),
        pl.col("buy_sku_label").fill_null(pl.lit([0] * 100)),
        pl.col("buy_cat_label").fill_null(pl.lit([0] * 100)),
        pl.col("buy_price_label").fill_null(pl.lit([0] * 100)),
        pl.col("add_sku_label").fill_null(pl.lit([0] * 100)),
        pl.col("add_cat_label").fill_null(pl.lit([0] * 100)),
        pl.col("add_price_label").fill_null(pl.lit([0] * 100)),
        pl.col("contain_buy_sku_label").fill_null(pl.lit(0)),
        pl.col("contain_buy_cat_label").fill_null(pl.lit(0)),
        pl.col("contain_buy_price_label").fill_null(pl.lit(0)),
        pl.col("contain_add_sku_label").fill_null(pl.lit(0)),
        pl.col("contain_add_cat_label").fill_null(pl.lit(0)),
        pl.col("contain_add_price_label").fill_null(pl.lit(0)),
    )

    all_df = all_df.join(stats_df, on="client_id", how="inner")
    all_df = all_df.sort(by="client_id")
    del stats_df

    if add_clients:
        save_dir = os.path.join(f"{SAVE_DIR}_add_clients", dataset_type)
    else:
        save_dir = os.path.join(SAVE_DIR, dataset_type)

    if split_data:
        df = all_df.sample(fraction=1, shuffle=True)
        train_size = int(len(df) * 0.8)
        train_df = df[:train_size]
        valid_df = df[train_size:]
        save_dataframe(train_df, save_dir, mode="train")
        save_dataframe(valid_df, save_dir, mode="valid")
    else:
        save_dataframe(all_df, save_dir, mode="all")


if __name__ == "__main__":
    main()
