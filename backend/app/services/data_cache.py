from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class CachePaths:
    cache_dir: Path
    models_dir: Path


def ensure_data_dirs(data_dir: str) -> CachePaths:
    base = Path(data_dir)
    cache_dir = base / "cache"
    models_dir = base / "models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    return CachePaths(cache_dir=cache_dir, models_dir=models_dir)


def cache_path_for_ticker(cache_dir: Path, ticker: str) -> Path:
    safe = ticker.upper().replace("/", "_").replace("\\", "_")
    return cache_dir / f"{safe}.csv"


def load_cached_ohlcv(cache_dir: Path, ticker: str) -> pd.DataFrame | None:
    path = cache_path_for_ticker(cache_dir, ticker)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df.sort_values("date").reset_index(drop=True)


def write_cached_ohlcv(cache_dir: Path, ticker: str, df: pd.DataFrame) -> None:
    path = cache_path_for_ticker(cache_dir, ticker)
    tmp = Path(str(path) + ".tmp")
    df2 = df.copy()
    df2["date"] = pd.to_datetime(df2["date"]).dt.date.astype(str)
    df2.to_csv(tmp, index=False)
    os.replace(tmp, path)


def latest_cached_date(df: pd.DataFrame | None) -> date | None:
    if df is None or df.empty:
        return None
    return pd.to_datetime(df["date"]).dt.date.max()











