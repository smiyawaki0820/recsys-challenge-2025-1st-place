from enum import Enum, auto
import numpy as np
from typing import Dict, List


class EventTypes(Enum):
    ADD_TO_CART = auto()
    PAGE_VISIT = auto()
    PRODUCT_BUY = auto()
    REMOVE_FROM_CART = auto()
    SEARCH_QUERY = auto()
    
    @property
    def value(self):
        name_map = {
            EventTypes.ADD_TO_CART: "add_to_cart",
            EventTypes.PAGE_VISIT: "page_visit",
            EventTypes.PRODUCT_BUY: "product_buy",
            EventTypes.REMOVE_FROM_CART: "remove_from_cart",
            EventTypes.SEARCH_QUERY: "search_query",
        }
        return name_map[self]


EVENT_TYPE_TO_COLUMNS = {
    EventTypes.ADD_TO_CART: ["category", "price", "sku"],
    EventTypes.PAGE_VISIT: ["url"],
    EventTypes.PRODUCT_BUY: ["category", "price", "sku"],
    EventTypes.REMOVE_FROM_CART: ["category", "price", "sku"],
    EventTypes.SEARCH_QUERY: ["query"],
}

QUERY_COLUMN = "query"
EMBEDDINGS_DTYPE = np.float16
