"""
Backward-compatible wrapper.

The project’s dedicated ingestion module is `data/yahoo_data_loader.py`.
This file exists so older imports (`app.data.yahoo_data_loader`) keep working.
"""

from data.yahoo_data_loader import (  # noqa: F401
    YahooLoadResult,
    YahooRateLimitError,
    ensure_cached_yahoo_ohlcv,
)


