from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_cached_factors(
    *,
    ticker: str,
    data_dir: str = "data",
) -> pd.DataFrame | None:
    """
    Loads precomputed daily external factor dataframe for a ticker:
    - data/factors/{TICKER}_factors.csv

    IMPORTANT: This function does not do any network calls.
    """
    p = Path(data_dir) / "factors" / f"{ticker.upper()}_factors.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df.sort_values("date").reset_index(drop=True)











