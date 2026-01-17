from __future__ import annotations

from dataclasses import dataclass


TECH_STOCKS = ["AAPL", "TSLA", "NVDA", "MSFT", "GOOGL", "PLTR", "META", "AMZN", "NFLX"]


# -------------------------
# Market-level: ETFs/indices (Yahoo Finance via yfinance)
# -------------------------

MARKET_INDEX_ETFS = {
    "SPY": "sp500",
    "QQQ": "nasdaq100",
    "DIA": "dow",
    "RSP": "sp500_equal_weight",
    "IWM": "russell2000",
}

# Volatility (VIX via yfinance)
VOLATILITY_SYMBOLS = {"^VIX": "vix"}

# FX proxies and majors (yfinance)
FX_SYMBOLS = {
    "UUP": "usd_index_proxy",  # USD Index proxy ETF
    "EURUSD=X": "eurusd",
    "JPY=X": "usdjpy",  # USDJPY is typically "JPY=X" in yfinance
}

# Commodities / risk assets (yfinance)
COMMODITY_SYMBOLS = {
    "CL=F": "wti",
    "BZ=F": "brent",
    "NG=F": "natural_gas",
    "GC=F": "gold",
    "SI=F": "silver",
    "HG=F": "copper",
}

CRYPTO_SYMBOLS = {
    "BTC-USD": "bitcoin",
    "ETH-USD": "ethereum",
}


# -------------------------
# Sector / industry ETFs (yfinance)
# -------------------------

SECTOR_ETFS = {
    "XLK": "tech",
    "SMH": "semis",
    "IGV": "software",
    "SKYY": "cloud",
    "FDN": "internet",
    "ICLN": "clean_energy",
    "XLY": "consumer_discretionary",
    "XLP": "consumer_staples",
    "XLI": "industrials",
    "ITA": "aerospace_defense",
    "IYT": "transportation",
}


# -------------------------
# FRED series ids (requires optional API key)
# -------------------------

FRED_DAILY = {
    # Fed Funds
    "DFF": "fed_funds_effective",
    # Treasury yields (daily)
    "DGS1": "ust_1y",
    "DGS2": "ust_2y",
    "DGS5": "ust_5y",
    "DGS10": "ust_10y",
    "DGS30": "ust_30y",
    # VIX (CBOE VIX close) via FRED
    "VIXCLS": "vix_fred",
}

FRED_LOW_FREQ = {
    # Inflation / prices (monthly)
    "CPIAUCSL": "cpi",
    "CPILFESL": "core_cpi",
    "PCEPI": "pce",
    "PPIACO": "ppi",
    # Growth (quarterly)
    "GDP": "gdp",
    # Demand / consumers (monthly)
    "RSAFS": "retail_sales",
    "UMCSENT": "consumer_sentiment",
}


@dataclass(frozen=True)
class FactorSymbol:
    symbol: str
    feature_prefix: str


