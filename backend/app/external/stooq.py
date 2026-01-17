from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional

import pandas as pd
import requests


@dataclass(frozen=True)
class StooqSeries:
    stooq_symbol: str
    feature_name: str


DEFAULT_SERIES = [
    # Best-effort free daily externals (can be tuned). Stooq symbols are lowercase in URL.
    StooqSeries("^spx", "sp500_close"),
    StooqSeries("^ndq", "nasdaq_close"),
]


def fetch_stooq_daily_close(
    stooq_symbol: str, start: date, end: date
) -> Optional[pd.DataFrame]:
    """
    Free CSV daily data from Stooq.
    Example: https://stooq.com/q/d/l/?s=^spx&i=d
    """
    url = "https://stooq.com/q/d/l/"
    params = {"s": stooq_symbol.lower(), "i": "d"}
    resp = requests.get(url, params=params, timeout=60)
    if resp.status_code != 200:
        return None
    text = resp.text.strip()
    if not text or "Date,Open,High,Low,Close,Volume" not in text:
        return None
    from io import StringIO

    df = pd.read_csv(StringIO(text))
    if df.empty:
        return None
    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    df = df[(df["Date"] >= start) & (df["Date"] <= end)].copy()
    df = df.rename(columns={"Date": "date", "Close": "close"})
    df = df[["date", "close"]].dropna()
    df["close"] = df["close"].astype(float)
    return df.sort_values("date").reset_index(drop=True)


def build_external_features(
    start: date, end: date, series: list[StooqSeries] = DEFAULT_SERIES
) -> pd.DataFrame:
    base = pd.DataFrame({"date": pd.date_range(start=start, end=end, freq="D").date})
    for s in series:
        df = fetch_stooq_daily_close(s.stooq_symbol, start=start, end=end)
        if df is None or df.empty:
            base[s.feature_name] = 0.0
            continue
        base = base.merge(
            df.rename(columns={"close": s.feature_name}),
            on="date",
            how="left",
        )

    # Forward-fill on calendar days, then still leave leading NaNs -> fill with 0.
    base = base.sort_values("date")
    for col in base.columns:
        if col == "date":
            continue
        base[col] = base[col].ffill().fillna(0.0)
    return base.reset_index(drop=True)











