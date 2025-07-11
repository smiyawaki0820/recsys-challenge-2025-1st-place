import argparse
import logging
from typing import List, Tuple
from pathlib import Path
import pandas as pd
import numpy as np
import sys
from os.path import dirname, abspath
sys.path.append(dirname(dirname(dirname(abspath(__file__)))))

from feature_engineering.aggregated_features_baseline.constants import (
    EVENT_TYPE_TO_COLUMNS,
)
from data_utils.utils import (
    load_with_properties,
)
from data_utils.data_dir import DataDir
from feature_engineering.aggregated_features_baseline.features_aggregator import (
    FeaturesAggregator,
)

logging.basicConfig()
logger = logging.getLogger(__name__)
logger.setLevel(level=logging.INFO)


def load_relevant_clients_ids(input_dir: Path) -> np.ndarray:
    return np.load(input_dir / "relevant_clients.npy")


def create_embeddings(
    data_dir: DataDir,
    top_n: int,
    relevant_client_ids: np.ndarray,
    skip_churn_features: bool = False,
    sample_ratio: float = 1.0,
    num_price_bins: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate and merge user representation embeddings for specified event types.

    This function processes event data from CSV files, aggregates user's events based
    on specified columns for each event type, and merges these embeddings into a single
    user representation.

    Args:
        data_dir (DataDir): The DataDir class where Paths to raw event data, input and targte folders are stored.
        top_n (int): Number of columns' top values to consider for aggregating events.
        relevant_client_ids (np.ndarray): Array of relevant client IDs.
        skip_churn_features (bool): If True, skip churn feature calculation to speed up processing.
        sample_ratio (float): Ratio of data to sample (0.0 to 1.0). Default is 1.0 (use all data).
        num_price_bins (int): Number of price bins to use for price categorization.

    Returns:
        Tuple[np.ndarray, np.ndarray] : generated feature matrix and the list of all
        clients in two np.ndarray's.
    """
    # Sample relevant client IDs if sample_ratio < 1.0
    if sample_ratio < 1.0:
        sample_size = int(len(relevant_client_ids) * sample_ratio)
        relevant_client_ids = np.random.choice(relevant_client_ids, size=sample_size, replace=False)
        logger.info(f"Sampled {sample_size} clients ({sample_ratio:.1%} of original)")

    aggregator = FeaturesAggregator(
        top_n=top_n,
        relevant_client_ids=relevant_client_ids,
        num_price_bins=num_price_bins,
    )

    # Load all events for churn feature calculation
    if not skip_churn_features:
        logger.info("Loading all events for churn features...")
        all_events = []
        for event_type in EVENT_TYPE_TO_COLUMNS.keys():
            event_df = load_with_properties(data_dir=data_dir, event_type=event_type.value)
            event_df["timestamp"] = pd.to_datetime(event_df.timestamp)
            event_df["event_type"] = event_type.value
            # Filter events for sampled clients
            if sample_ratio < 1.0:
                event_df = event_df[event_df["client_id"].isin(relevant_client_ids)]
            all_events.append(event_df)
        all_events_df = pd.concat(all_events)

        # Generate churn features
        logger.info("Generating churn features...")
        aggregator.generate_churn_features(
            client_id_column="client_id",
            all_events_df=all_events_df,
        )

    # Generate regular features
    for event_type in EVENT_TYPE_TO_COLUMNS.keys():
        logger.info("Generating features for %s event type", event_type.value)
        logger.info("Loading data...")
        event_df = load_with_properties(data_dir=data_dir, event_type=event_type.value)
        event_df["timestamp"] = pd.to_datetime(event_df.timestamp)
        # Filter events for sampled clients
        if sample_ratio < 1.0:
            event_df = event_df[event_df["client_id"].isin(relevant_client_ids)]
        logger.info("Generating features...")
        aggregator.generate_features(
            event_type=event_type,
            client_id_column="client_id",
            df=event_df,
        )

    logger.info("Merging features into embeddings")
    client_ids, embeddings = aggregator.merge_features()
    return client_ids, embeddings


def save_embeddings(
    embeddings_dir: Path, embeddings: np.ndarray, client_ids: np.ndarray, random_state: int = 42
):
    """
    Function creates embeddings directory and saves shuffled embeddings in competition entry format.

    Args:
    embeddings_dir (Path): The directory where to save embeddings and client_ids.
    embeddings (np.ndarray): 2-d array storing embeddings.
    client_ids (np.ndarray): 1-d array storing client_ids corresponding to vectors from embeddings array.
    random_state (int): Random seed for reproducibility
    """
    logger.info("Shuffling and saving embeddings")
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    
    # Shuffle embeddings and client_ids
    rng = np.random.RandomState(random_state)
    shuffle_idx = np.arange(len(client_ids))
    rng.shuffle(shuffle_idx)
    
    shuffled_client_ids = client_ids[shuffle_idx]
    shuffled_embeddings = embeddings[shuffle_idx]
    
    # Save shuffled arrays
    np.save(embeddings_dir / "embeddings.npy", shuffled_embeddings)
    np.save(embeddings_dir / "client_ids.npy", shuffled_client_ids)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Directory with input data",
    )
    parser.add_argument(
        "--embeddings-dir",
        type=str,
        required=True,
        help="Directory where to store generated embeddings",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Number of top column values to consider in feature generation",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run in debug mode with limited data",
    )
    parser.add_argument(
        "--skip-churn",
        action="store_true",
        help="Skip churn feature calculation",
    )
    parser.add_argument(
        "--sample-ratio",
        type=float,
        default=1.0,
        help="Ratio of data to sample (0.0 to 1.0)",
    )
    parser.add_argument(
        "--num-price-bins",
        type=int,
        default=4,
        help="Number of price bins to use",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for shuffling",
    )
    return parser


def debug_dimensions(
    data_dir: DataDir,
    top_n: int,
    relevant_client_ids: np.ndarray,
):
    """
    Debug function to check feature dimensions without computing actual features
    """
    aggregator = FeaturesAggregator(
        top_n=top_n,
        relevant_client_ids=relevant_client_ids,
    )
    total_dimensions = 0
    for event_type in EVENT_TYPE_TO_COLUMNS.keys():
        logger.info("Checking dimensions for %s event type", event_type.value)
        event_df = load_with_properties(data_dir=data_dir, event_type=event_type.value)
        event_df["timestamp"] = pd.to_datetime(event_df.timestamp)
        dimensions = aggregator.debug_dimensions(
            event_type=event_type,
            df=event_df,
        )
        total_dimensions += dimensions
        logger.info("Dimensions for %s: %d", event_type.value, dimensions)
    logger.info("Total dimensions: %d", total_dimensions)


def main(params):
    data_dir = DataDir(Path(params.data_dir))
    embeddings_dir = Path(params.embeddings_dir)
    relevant_client_ids = load_relevant_clients_ids(input_dir=data_dir.input_dir)

    if params.debug:
        debug_dimensions(
            data_dir=data_dir,
            top_n=params.top_n,
            relevant_client_ids=relevant_client_ids,
        )
        return

    client_ids, embeddings = create_embeddings(
        data_dir=data_dir,
        top_n=params.top_n,
        relevant_client_ids=relevant_client_ids,
        skip_churn_features=params.skip_churn,
        sample_ratio=params.sample_ratio,
        num_price_bins=params.num_price_bins,
    )

    save_embeddings(
        client_ids=client_ids,
        embeddings=embeddings,
        embeddings_dir=embeddings_dir,
        random_state=params.random_state,
    )


if __name__ == "__main__":
    parser = get_parser()
    params = parser.parse_args()
    main(params=params)
