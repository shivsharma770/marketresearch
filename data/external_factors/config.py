from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta


STOCKS_DEFAULT = ["AAPL", "TSLA", "NVDA", "MSFT", "GOOGL", "PLTR", "META", "AMZN", "NFLX"]

MARKET_ETFS = ["SPY", "QQQ", "DIA", "RSP", "IWM"]

SECTOR_ETFS = ["XLK", "SMH", "IGV", "SKYY", "FDN", "ICLN", "XLY", "XLP", "XLI", "ITA", "IYT"]

# Yahoo Finance tickers for common macro proxies (free)
FX_TICKERS = [
    "DX-Y.NYB",  # DXY proxy
    "EURUSD=X",
    "USDJPY=X",
]

COMMODITY_TICKERS = [
    "CL=F",  # WTI
    "BZ=F",  # Brent
    "NG=F",  # Nat gas
    "GC=F",  # Gold
    "SI=F",  # Silver
    "HG=F",  # Copper
]

CRYPTO_TICKERS = ["BTC-USD", "ETH-USD"]


FRED_DAILY = {
    "VIXCLS": "vix_close",
    "DGS1": "ust_1y",
    "DGS2": "ust_2y",
    "DGS5": "ust_5y",
    "DGS10": "ust_10y",
    "DGS30": "ust_30y",
    "DFF": "fed_funds",
}

FRED_MONTHLY_OR_Q = {
    "CPIAUCSL": ("cpi", "monthly"),
    "CPILFESL": ("core_cpi", "monthly"),
    "PCEPI": ("pce", "monthly"),
    "PPIACO": ("ppi", "monthly"),
    "GDP": ("gdp", "quarterly"),
    "RSAFS": ("retail_sales", "monthly"),
    "UMCSENT": ("consumer_sentiment", "monthly"),
}


@dataclass(frozen=True)
class ExternalFactorConfig:
    data_dir: str = "data"
    cache_ttl_prices: timedelta = timedelta(hours=24)
    cache_ttl_fred_daily: timedelta = timedelta(hours=24)
    cache_ttl_fred_slow: timedelta = timedelta(days=7)
    cache_ttl_company_lowfreq: timedelta = timedelta(days=90)
    yahoo_batch_size: int = 2
    yahoo_backoff_seconds: int = 5
    include_peers: bool = False


