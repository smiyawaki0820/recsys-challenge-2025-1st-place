from enum import IntEnum

import numpy as np


class EventType(IntEnum):
    PRODUCT_BUY = 0
    ADD_TO_CART = 1
    REMOVE_FROM_CART = 2
    PAGE_VISIT = 3
    SEARCH_QUERY = 4


TIMESTAMP_DIVIDER = 60 * 60 * 24
SEED = 42
MAX_EMBEDDING_DIM = 2048
EMBEDDING_DTYPE = np.float16
