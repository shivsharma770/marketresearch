from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_price_cache(*, data_dir: str, ticker: str) -> pd.DataFrame:
    p = Path(data_dir) / "cache" / f"{ticker.upper()}.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing price cache: {p}")
    df = pd.read_csv(p)
    if df.empty:
        raise ValueError(f"Empty price cache: {p}")
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df.sort_values("date").reset_index(drop=True)


def load_factors_cache(*, data_dir: str, ticker: str) -> pd.DataFrame:
    p = Path(data_dir) / "factors" / f"{ticker.upper()}_factors.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing factors file: {p}")
    df = pd.read_csv(p)
    if df.empty:
        raise ValueError(f"Empty factors file: {p}")
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df.sort_values("date").reset_index(drop=True)


def load_merged_dataset(*, data_dir: str, ticker: str) -> pd.DataFrame:
    """
    Merge cached OHLCV with cached external factors.
    No network calls; preserves existing schemas.
    """
    price = load_price_cache(data_dir=data_dir, ticker=ticker)
    factors = load_factors_cache(data_dir=data_dir, ticker=ticker)

    # Ensure canonical columns exist
    required = {"date", "close", "volume"}
    missing = required - set(price.columns)
    if missing:
        raise ValueError(f"Price cache missing columns: {sorted(missing)}")

    df = price.merge(factors, on="date", how="left", suffixes=("", "_factor"))

    # Forward-fill low-frequency factors to avoid gaps (safe; uses only past values).
    df = df.sort_values("date")
    for c in df.columns:
        if c == "date":
            continue
        # do not ffill core OHLCV
        if c in {"open", "high", "low", "close", "volume"}:
            continue
        df[c] = df[c].ffill()

    return df.reset_index(drop=True)


def load_price_only_dataset(*, data_dir: str, ticker: str) -> pd.DataFrame:
    """
    Load ONLY the OHLCV price data for a ticker (no external factors).
    This is for pure price-based prediction using only the stock's own history.
    """
    price = load_price_cache(data_dir=data_dir, ticker=ticker)
    
    # Ensure canonical columns exist
    required = {"date", "open", "high", "low", "close", "volume"}
    missing = required - set(price.columns)
    if missing:
        raise ValueError(f"Price cache missing columns: {sorted(missing)}")
    
    return price.sort_values("date").reset_index(drop=True)


