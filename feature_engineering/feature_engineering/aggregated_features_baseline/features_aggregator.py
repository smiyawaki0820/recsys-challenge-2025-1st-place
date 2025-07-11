from typing import List, Tuple, Dict
import numpy as np
import pandas as pd
from tqdm import tqdm
import sys
from os.path import dirname, abspath
sys.path.append(dirname(dirname(dirname(abspath(__file__)))))
import multiprocessing as mp
from datetime import timedelta

from feature_engineering.aggregated_features_baseline.calculators import (
    Calculator,
    EnhancedStatsCalculator,
    QueryFeaturesCalculator,
    PageVisitCalculator,
    ChurnFeaturesCalculator,
)
from feature_engineering.aggregated_features_baseline.constants import (
    EventTypes,
    EVENT_TYPE_TO_COLUMNS,
    QUERY_COLUMN,
    EMBEDDINGS_DTYPE,
)


def get_top_values(
    events: pd.DataFrame, columns: List[str], top_n: int
) -> dict[str, pd.Index]:
    """
    Extracts the top_n most frequent values for specified columns in event data.

    Args:
        events (pd.DataFrame): DataFrame containing event data.
        columns (List[str]): List of column names in the DataFrame for which top values
        are to be found.
        top_n (int): Number of top values to extract for each column.

    Returns:
        dict: A dictionary with each key being a column name and the corresponding value
        being a list of top_n values for that column.
    """
    top_values = {}
    for column in columns:
        val_count = events[column].value_counts()
        top_val = val_count.index[:top_n]
        top_values[column] = top_val
    return top_values


def process_chunk(args):
    """
    Process a chunk of events data to compute churn features.
    
    Args:
        args: Tuple containing (chunk_df, max_date)
            chunk_df: DataFrame containing events for a subset of users
            max_date: Maximum date in the dataset
    """
    chunk_df, max_date = args
    calculator = ChurnFeaturesCalculator(max_date=max_date)
    
    results = {}
    for client_id, events in chunk_df.groupby("client_id"):
        features = calculator.compute_features(events)
        results[client_id] = features
    return results


def process_events_chunk(args):
    """
    Process a chunk of events data to compute features.
    
    Args:
        args: Tuple containing (chunk_df, event_type, calculator)
            chunk_df: DataFrame containing events for a subset of users
            event_type: Type of event being processed
            calculator: Calculator instance to use
    """
    chunk_df, event_type, calculator = args
    results = {}
    for client_id, events in chunk_df.groupby("client_id"):
        features = calculator.compute_features(events)
        results[client_id] = features
    return results


class FeaturesAggregator:
    """
    Class for generating and aggregating features from different event types.
    """

    def __init__(
        self,
        top_n: int,
        relevant_client_ids: np.ndarray,
        num_price_bins: int = 4,
    ):
        """
        Initialize aggregator with parameters for feature generation.

        Args:
            top_n (int): Number of top column values to consider for aggregating events.
            relevant_client_ids (np.ndarray): Array of relevant client IDs.
            num_price_bins (int): Number of price bins to use for price categorization.
        """
        self._top_n = top_n
        self._relevant_client_ids = relevant_client_ids
        self._num_price_bins = num_price_bins
        self._features = {}
        self._churn_features = None
        self._window_days = [30]  # Initialize 30-day time window as a list
        self._aggregated_features: Dict[int, Dict[EventTypes, np.ndarray]] = {}
        self._features_sizes: Dict[EventTypes, int] = {}
        self._churn_features: Dict[int, np.ndarray] = {}  # Churn features for each client ID

    @property
    def _total_dimension(self):
        return sum(
            (
                self._features_sizes[event_type]
                for event_type in self._features_sizes.keys()
            )
        )

    def _update_features_sizes(self, event_type: EventTypes, features_size: int):
        """
        Updates features sizes for given event type.

        Args:
            event_type (EventTypes): type of an event
            features_sizes (int): features_size for given event type
        """
        self._features_sizes[event_type] = features_size

    def _get_features_size(self, event_type: EventTypes) -> int:
        """
        Extracts features size for given event type.

        Args:
            event_type (EventTypes): type of an event
        Returns:
            int: features size
        """
        return self._features_sizes[event_type]

    def _update_features(
        self, event_type: EventTypes, client_id: int, features: np.ndarray
    ):
        """
        Updates features for given event type and client id.

        Args:
            event_type (EventTypes): type of an event
            client_id (int): client id
            features: features for given client id and event type
        """
        self._aggregated_features.setdefault(client_id, {})[event_type] = features

    def _get_features(self, client_id: int, event_type: EventTypes) -> np.ndarray:
        """
        Accesses features for client id and event type. If there are no features corresponding to a particular client id and event type, then returns zero features of appropriate size.

        Args:
            client_id (int): client id
            event_type (str): type of an event
        Returns:
            np.array: features for given client id and event type
        """
        features_size = self._get_features_size(event_type=event_type)
        return self._aggregated_features.get(client_id, {}).get(
            event_type, np.zeros(features_size, dtype=EMBEDDINGS_DTYPE)
        )

    def _filter_events_to_relevant_clients(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Method for filtering a DataFrame to only contain lines where
        the contant of the "client_id" column is in `self._relevant_clients`.
        """
        return df[df["client_id"].isin(self._relevant_client_ids)]

    def _get_calculator(
        self,
        event_type: EventTypes,
        df: pd.DataFrame,
        is_subprocess: bool = False,
    ) -> Calculator:
        """
        Creates calculator for given event type.

        Args:
            event_type (EventTypes): type of an event
            df (pd.DataFrame): DataFrame containing event data
            is_subprocess (bool): Whether this calculator is being initialized in a subprocess
        Returns:
            Calculator: calculator for given event type
        """
        if event_type == EventTypes.SEARCH_QUERY:
            # Get a sample query embedding if available
            sample_query = df[QUERY_COLUMN].iloc[0] if len(df) > 0 and QUERY_COLUMN in df.columns else None
            return QueryFeaturesCalculator(
                query_column=QUERY_COLUMN,
                single_query=sample_query,
                is_subprocess=is_subprocess,
            )
        elif event_type == EventTypes.PAGE_VISIT:
            return PageVisitCalculator(
                max_date=df["timestamp"].max(),
                top_n=self._top_n,
                events=df,
                window_days=self._window_days,
                is_subprocess=is_subprocess,
            )
        else:
            return EnhancedStatsCalculator(
                max_date=df["timestamp"].max(),
                top_n=self._top_n,
                events=df,
                window_days=self._window_days,
                num_price_bins=self._num_price_bins,
                is_subprocess=is_subprocess,
            )

    def debug_dimensions(
        self,
        event_type: EventTypes,
        df: pd.DataFrame,
    ) -> int:
        """
        Debug method to check feature dimensions without computing actual features
        """
        calculator = self._get_calculator(
            event_type=event_type,
            df=df,
        )
        return calculator.features_size

    def generate_features(
        self,
        event_type: EventTypes,
        client_id_column: str,
        df: pd.DataFrame,
    ):
        """
        The method generates features for all clients in client id column for given event type.
        Features are stored in the class instance dictionary attributes.

        Args:
            event_type (EventTypes): type of an event.
            client_id_column (str): Name of the column containing client ids.
            df (pd.DataFrame): DataFrame containing the event data.
        """
        df = self._filter_events_to_relevant_clients(df)
        
        calculator = self._get_calculator(
            event_type=event_type,
            df=df,
        )
        
        print(f"DEBUG: For event_type {event_type.value}:")
        print(f"DEBUG: Calculator type: {type(calculator).__name__}")
        print(f"DEBUG: Features size: {calculator.features_size}")
        if hasattr(calculator, '_top_categories'):
            print(f"DEBUG: Number of top categories: {len(calculator._top_categories)}")
        
        self._update_features_sizes(
            event_type=event_type, features_size=calculator.features_size
        )
        
        # Chunk splitting for multiprocessing
        n_cores = mp.cpu_count()
        chunk_size = len(self._relevant_client_ids) // (n_cores * 4)  # Split into chunks 4 times the number of cores
        client_chunks = np.array_split(self._relevant_client_ids, n_cores * 4)
        
        # Prepare dataframes for each chunk
        chunk_args = []
        for chunk_clients in client_chunks:
            chunk_df = df[df["client_id"].isin(chunk_clients)]
            if len(chunk_df) > 0:
                chunk_args.append((
                    chunk_df,
                    event_type,
                    calculator,
                ))
        
        # Feature calculation using multiprocessing
        print(f"DEBUG: Processing {len(chunk_args)} chunks using {n_cores} cores")
        with mp.Pool(n_cores) as pool:
            results = list(tqdm(
                pool.imap(process_events_chunk, chunk_args),
                total=len(chunk_args),
                desc=f"Processing {event_type.value} chunks"
            ))
        
        # Merge results
        for chunk_result in results:
            for client_id, features in chunk_result.items():
                self._update_features(
                    event_type=event_type,
                    client_id=client_id,
                    features=features,
                )

    def generate_churn_features(
        self,
        client_id_column: str,
        all_events_df: pd.DataFrame,
    ):
        """
        Generate simplified churn-related features for all clients using parallel processing
        Features now include:
        - Total purchase count
        - Total visit count
        - Cart abandonment rate (total)
        - Average price
        """
        print("DEBUG: Generating churn features")
        
        # Pre-aggregation and sorting
        all_events_df = all_events_df.sort_values(["client_id", "timestamp"])
        max_date = all_events_df["timestamp"].max()
        
        # Chunk splitting for multiprocessing
        n_cores = mp.cpu_count()
        chunk_size = len(self._relevant_client_ids) // (n_cores * 4)  # Split into chunks 4 times the number of cores
        client_chunks = np.array_split(self._relevant_client_ids, n_cores * 4)
        
        # Prepare dataframes for each chunk
        chunk_args = []
        for chunk_clients in client_chunks:
            chunk_df = all_events_df[all_events_df["client_id"].isin(chunk_clients)]
            if len(chunk_df) > 0:
                chunk_args.append((
                    chunk_df,
                    max_date,
                ))
        
        # Feature calculation using multiprocessing
        print(f"DEBUG: Processing {len(chunk_args)} chunks using {n_cores} cores")
        with mp.Pool(n_cores) as pool:
            results = list(tqdm(
                pool.imap(process_chunk, chunk_args),
                total=len(chunk_args),
                desc="Processing chunks"
            ))
        
        # Merge results
        for chunk_result in results:
            self._churn_features.update(chunk_result)
        
        # Get sample feature size
        sample_features = next(iter(self._churn_features.values()))
        self._churn_features_size = len(sample_features)
        print(f"DEBUG: Churn features size: {self._churn_features_size}")

    def merge_features(
        self,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Merges feature arrays for different event types into embeddings.
        Computes client ids by collecting all keys of attribute dictionary.
        """
        print("\nDEBUG: Final features sizes:")
        for event_type in self._features_sizes:
            print(f"DEBUG: {event_type.value}: {self._features_sizes[event_type]} dimensions")
        if hasattr(self, '_churn_features_size'):
            print(f"DEBUG: Churn features: {self._churn_features_size} dimensions")
        total_dims = sum(self._features_sizes.values())
        if hasattr(self, '_churn_features_size'):
            total_dims += self._churn_features_size
        print(f"DEBUG: Total dimensions: {total_dims}")
        
        client_ids = []
        embeddings = []
        for client_id in tqdm(self._aggregated_features.keys()):
            client_ids.append(client_id)
            embeddings_for_client: List[np.ndarray] = []
            for event_type in EVENT_TYPE_TO_COLUMNS.keys():
                features = self._get_features(
                    client_id=client_id, event_type=event_type
                )
                embeddings_for_client.append(features)
            
            # Add churn features if available
            if hasattr(self, '_churn_features_size'):
                churn_features = self._churn_features.get(
                    client_id, np.zeros(self._churn_features_size, dtype=EMBEDDINGS_DTYPE)
                )
                embeddings_for_client.append(churn_features)
            
            embedding_for_client: np.ndarray = np.concatenate(embeddings_for_client)
            embeddings.append(embedding_for_client)
        return np.array(client_ids), np.array(embeddings)
