import numpy as np
import pandas as pd
import re
from urllib.parse import urlparse, parse_qs

from abc import ABC, abstractmethod, abstractproperty
from datetime import timedelta
from typing import List, Dict, Tuple

from feature_engineering.aggregated_features_baseline.constants import (
    EMBEDDINGS_DTYPE,
)


def raise_err_if_incorrect_form(string_representation_of_vector: str):
    """
    Checks if string_representation_of_vector has the correct form.

    Correct form is a string representing list of ints with arbitrary number of spaces in between.

    Args:
        string_representation_of_vector (str): potential string representation of vector
    """
    m = re.fullmatch(r"\[( *\d* *)*\]", string=string_representation_of_vector)
    if m is None:
        raise ValueError(
            f"{string_representation_of_vector} is incorrect form of string representation of vector – correct form is: '[( *\d* *)*]'"
        )


def parse_to_array(string_representation_of_vector: str) -> np.ndarray:
    """
    Parses string representing vector of integers into array of integers.

    Args:
        string_representation_of_vector (str): string representing vector of ints e.g. '[11 2 3]'
    Returns:
        np.ndarray: array of integers obtained from string representation
    """
    raise_err_if_incorrect_form(
        string_representation_of_vector=string_representation_of_vector
    )
    string_representation_of_vector = string_representation_of_vector.replace(
        "[", ""
    ).replace("]", "")
    return np.array(
        [int(s) for s in string_representation_of_vector.split(" ") if s != ""]
    ).astype(dtype=EMBEDDINGS_DTYPE)


class Calculator(ABC):
    """
    Calculator interface for computing features and storing their size.
    """

    @abstractproperty
    def features_size(self) -> int:
        """
        Calculates features size for calculator.
        """
        pass

    @abstractmethod
    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        """
        This method computes features for a single collection of events.

        Args:
            events (pd.DataFrame): DataFrame containing the events data.
        Returns:
            np.ndarray: feature vector
        """
        pass


class QueryFeaturesCalculator(Calculator):
    """
    Calculator class for computing query features for a search_query event type.
    The feature vector is the average of all query embeddings from search_query events in user's history.
    If the query column is not available, returns a zero vector of appropriate size.
    """

    def __init__(self, query_column: str, single_query: str, is_subprocess: bool = False):
        """
        Args:
            query_column (str): Name of column containing quantized text embeddings.
            single_query (str): A sample string representation of quantized (integer) text embedding vector.
            is_subprocess (bool): Whether this calculator is being initialized in a subprocess.
        """
        self.query_column = query_column
        if single_query is None:
            if not is_subprocess:
                print("DEBUG: No query data available, will use zero vector")
            self.query_size = 16  # Default query size
            self._has_query = False
        else:
            self.query_size = len(parse_to_array(single_query))
            self._has_query = True

    @property
    def features_size(self) -> int:
        return self.query_size

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        if not self._has_query or self.query_column not in events.columns:
            return np.zeros(self.query_size, dtype=EMBEDDINGS_DTYPE)
        
        if len(events) == 0:
            return np.zeros(self.query_size, dtype=EMBEDDINGS_DTYPE)
        
        quantized_query_representations = np.stack(
            [
                parse_to_array(string_representation_of_vector=v)
                for v in events[self.query_column].values
            ],
            axis=0,
        )
        return quantized_query_representations.mean(axis=0)


class StatsFeaturesCalculator(Calculator):
    """
    Calculator class for computing statistical features for a given event type.
    The feature vector includes the count of occurrences of specified column values within given time windows in user's history.
    Multiple time windows and columns combination can be used to create features.
    """

    def __init__(
        self,
        num_days: List[int],
        max_date: pd.Timestamp,
        columns: List[str],
        unique_values: dict[str, pd.Index],
        is_subprocess: bool = False,
    ):
        """
        Args:
            num_days (List[int]): List of time windows (in days) for generating features.
            max_date (datetime): The latest event date in the training input data.
            columns (List[str]): Columns to be used for feature generation.
            unique_values (Dict[List]): A dictionary with each key being a column name and
            the corresponding value being a list of selected
            number of top values for that column.
            is_subprocess (bool): Whether this calculator is being initialized in a subprocess.
        """
        self._num_days = num_days
        self._max_date = max_date
        self._columns = columns
        self._unique_values = unique_values
        if not is_subprocess:
            print(f"DEBUG: Initializing StatsFeaturesCalculator with {len(columns)} columns")

    @property
    def features_size(self) -> int:
        return (
            sum((len(self._unique_values[column]) for column in self._columns))
            * len(self._num_days)
            + 1
        )

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        features = np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)
        features[0] = events.shape[0]
        pointer = 1
        timestamps = events["timestamp"].sort_values()
        
        # Process each time window separately
        for window_days in self._num_days:
            start_date = self._max_date - timedelta(days=int(window_days))  # Convert to int to ensure compatibility
            idx = timestamps.searchsorted(start_date)
            window_events = events.iloc[idx:]
            
            # Process each column for this time window
            for column in self._columns:
                features_to_write = features[
                    pointer : pointer + len(self._unique_values[column])
                ]
                values = window_events[column].to_numpy()
                for val in np.unique(values):
                    features_to_write[self._unique_values[column] == val] += np.sum(
                        values == val
                    )
                pointer += len(self._unique_values[column])
        
        return features


def get_top_categories(events: pd.DataFrame, top_n: int) -> pd.Index:
    """
    Extracts the top_n most frequent categories in event data.
    If category column doesn't exist, returns empty Index.
    """
    if 'category' not in events.columns:
        return pd.Index([])
    val_count = events["category"].value_counts()
    return val_count.index[:top_n]


def get_price_category(price: float, num_bins: int = 4) -> str:
    """
    Categorize price into n equal-width bins (0-100 range)
    
    Args:
        price (float): Price value to categorize
        num_bins (int): Number of price bins to use
        
    Returns:
        str: Price category label (e.g., "q1", "q2", etc.)
    """
    bin_width = 100.0 / num_bins
    for i in range(num_bins):
        if price <= (i + 1) * bin_width:
            return f"q{i + 1}"
    return f"q{num_bins}"  # For the last bin


class EnhancedStatsCalculator(Calculator):
    """
    Enhanced calculator class for computing statistical features for a given event type.
    Features include:
    - For each top category (40 dimensions):
        * count
        * min price
        * max price
        * mean price
    - Global statistics (3 dimensions):
        * unique categories
        * unique prices
        * unique SKUs
    - Additional statistics (2 dimensions):
        * mean price for all events
        * days since last action
    Total: 45 dimensions per event type
    """

    def __init__(
        self,
        max_date: pd.Timestamp,
        top_n: int,
        events: pd.DataFrame,
        window_days: int | List[int] = 30,
        num_price_bins: int = 4,
        is_subprocess: bool = False,
    ):
        """
        Args:
            max_date (datetime): The latest event date in the training input data.
            top_n (int): Number of top categories to consider.
            events (pd.DataFrame): DataFrame containing all events for feature generation.
            window_days (int | List[int]): Time window in days or list of time windows for feature generation.
            num_price_bins (int): Number of price bins to use (default: 4).
            is_subprocess (bool): Whether this calculator is being initialized in a subprocess.
        """
        if not is_subprocess:
            print(f"DEBUG: Initializing EnhancedStatsCalculator with top_n={top_n}, num_price_bins={num_price_bins}")
        
        self._max_date = max_date
        self._num_price_bins = num_price_bins
        
        # Convert window_days to list if it's an integer
        self._window_days = [window_days] if isinstance(window_days, int) else window_days
        
        self._top_categories = get_top_categories(events, top_n)
        self._has_category = len(self._top_categories) > 0
        
        # Store the minimum date for the entire period
        self._min_date = events["timestamp"].min() if len(events) > 0 else max_date
        self._max_days = (max_date - self._min_date).days
        
        if not is_subprocess:
            print(f"DEBUG: Found {len(self._top_categories)} top categories")
            print(f"DEBUG: Using time windows: {self._window_days}")
            print(f"DEBUG: Date range: {self._min_date} to {max_date} ({self._max_days} days)")

    @property
    def features_size(self) -> int:
        # Calculate features for each time window
        if not self._has_category:
            return len(self._window_days) * (3 + 2)  # Global statistics + additional statistics
        
        return len(self._window_days) * (
            len(self._top_categories) * 4  # Basic statistics for each category (count, min price, max price, mean price)
            + 3  # Global statistics (unique categories, prices, SKUs)
            + 2  # Additional statistics (mean price, days since last action)
        )

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        features = np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)
        pointer = 0

        if len(events) == 0:
            # If no actions, set maximum elapsed days
            for i in range(len(self._window_days)):
                offset = i * (self.features_size // len(self._window_days))
                if self._has_category:
                    offset = offset + len(self._top_categories) * 4 + 3
                else:
                    offset = offset + 3
                features[offset] = 0  # Average price is 0
                features[offset + 1] = self._max_days  # Maximum elapsed days
            return features

        # Process each time window separately
        for window_days in self._window_days:
            start_date = self._max_date - timedelta(days=int(window_days))
            window_events = events[events["timestamp"] >= start_date]

            if self._has_category:
                # Calculate features for each top category
                for category in self._top_categories:
                    # Create a copy of data filtered by category
                    cat_events = window_events[window_events["category"] == category].copy()
                    if len(cat_events) > 0:
                        features[pointer] = len(cat_events)  # count
                        features[pointer + 1] = cat_events["price"].min()  # min price
                        features[pointer + 2] = cat_events["price"].max()  # max price
                        features[pointer + 3] = cat_events["price"].mean()  # mean price
                    pointer += 4

            # Global statistics (unique categories, prices, SKUs)
            features[pointer] = window_events["category"].nunique()  # unique categories
            features[pointer + 1] = window_events["price"].nunique()  # unique prices
            features[pointer + 2] = window_events["sku"].nunique()  # unique SKUs
            pointer += 3

            # Additional statistics
            mean_price = window_events["price"].mean() if len(window_events) > 0 else 0
            days_since_last = (self._max_date - window_events["timestamp"].max()).days if len(window_events) > 0 else self._max_days
            features[pointer] = mean_price
            features[pointer + 1] = days_since_last
            pointer += 2

        return features


def extract_url_features(url: str) -> dict:
    """
    Extract features from URL
    """
    try:
        parsed = urlparse(url)
        path_parts = [p for p in parsed.path.split('/') if p]
        query_params = parse_qs(parsed.query)
        
        return {
            'path_depth': len(path_parts),
            'is_category': 'category' in parsed.path.lower() or 'categories' in parsed.path.lower(),
            'is_product': 'product' in parsed.path.lower() or 'item' in parsed.path.lower(),
            'has_search': bool(query_params.get('q') or query_params.get('search') or 'search' in parsed.path.lower()),
            'has_filter': bool(query_params.get('filter') or query_params.get('sort') or 'filter' in parsed.path.lower()),
        }
    except:
        return {
            'path_depth': 0,
            'is_category': False,
            'is_product': False,
            'has_search': False,
            'has_filter': False,
        }


class PageVisitCalculator(Calculator):
    """
    Calculator class for computing page visit features.
    Features include:
    - Top URL ID visit counts (top 10)
    - Number of unique URLs visited
    Total: 11 dimensions
    """

    def __init__(
        self,
        max_date: pd.Timestamp,
        top_n: int,
        events: pd.DataFrame,
        window_days: int | List[int] = 30,
        is_subprocess: bool = False,
    ):
        """
        Args:
            max_date (datetime): The latest event date in the training input data.
            top_n (int): Number of top URLs to consider.
            events (pd.DataFrame): DataFrame containing all events for feature generation.
            window_days (int | List[int]): Time window in days or list of time windows for feature generation.
            is_subprocess (bool): Whether this calculator is being initialized in a subprocess.
        """
        if not is_subprocess:
            print(f"DEBUG: Initializing PageVisitCalculator with top_n={top_n}")
        
        self._max_date = max_date
        
        # Convert window_days to list if it's an integer
        self._window_days = [window_days] if isinstance(window_days, int) else window_days
        
        # Check for URL column existence
        if 'url' not in events.columns:
            if not is_subprocess:
                print("DEBUG: No URL column found, will use minimal features")
            self._top_urls = pd.Index([])
            self._has_url = False
        else:
            # Pre-calculate top URL occurrence counts
            url_counts = events["url"].value_counts()
            self._top_urls = url_counts.index[:top_n]
            self._url_to_idx = {url: idx for idx, url in enumerate(self._top_urls)}
            self._has_url = True
            if not is_subprocess:
                print(f"DEBUG: Found {len(self._top_urls)} top URLs")
                print(f"DEBUG: Using time windows: {self._window_days}")

    @property
    def features_size(self) -> int:
        # Calculate features for each time window
        if not self._has_url:
            return len(self._window_days)  # Only unique URL count
        
        return len(self._window_days) * (
            len(self._top_urls)  # Count for each top URL
            + 1  # Unique URL count
        )

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        features = np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)
        pointer = 0
        
        # Calculate features for each time window
        for window_days in self._window_days:
            # Filter events by time window
            start_date = self._max_date - timedelta(days=int(window_days))
            window_events = events[events["timestamp"] >= start_date]
            
            if len(window_events) == 0:
                if self._has_url:
                    pointer += len(self._top_urls) + 1
                else:
                    pointer += 1
                continue
            
            if self._has_url:
                # Calculate occurrence count for each URL at once
                url_counts = window_events["url"].value_counts()
                
                # 1. Calculate top URL counts in batch
                for url in self._top_urls:
                    features[pointer] = url_counts.get(url, 0)
                    pointer += 1
                
                # 2. Unique URL count
                features[pointer] = len(url_counts)
                pointer += 1
            else:
                # Only unique URL count
                features[pointer] = window_events["url"].nunique()
                pointer += 1
        
        return features


class ChurnFeaturesCalculator(Calculator):
    """
    Simplified calculator class for computing basic churn-related features.
    Features include:
    - Total purchase count
    - Total visit count
    - Cart abandonment rate (total)
    - Average price
    """

    def __init__(
        self,
        max_date: pd.Timestamp,
    ):
        """
        Args:
            max_date (datetime): The latest event date in the training input data.
        """
        self._max_date = max_date

    @property
    def features_size(self) -> int:
        return 4  # total_purchases, total_visits, cart_abandonment_rate, avg_price

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        features = np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)
        
        if len(events) == 0:
            return features

        # 1. Total purchase count
        buy_events = events[events["event_type"] == "product_buy"]
        features[0] = len(buy_events)

        # 2. Total visit count
        visit_events = events[events["event_type"] == "page_visit"]
        features[1] = len(visit_events)

        # 3. Cart abandonment rate for entire period
        cart_adds = len(events[events["event_type"] == "add_to_cart"])
        cart_removes = len(events[events["event_type"] == "remove_from_cart"])
        features[2] = cart_removes / cart_adds if cart_adds > 0 else 0.0

        # 4. Average purchase price
        if len(buy_events) > 0:
            features[3] = buy_events["price"].mean()
        
        return features
