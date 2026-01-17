from __future__ import annotations

import logging
from datetime import date
from io import StringIO
from pathlib import Path

import pandas as pd

from data.external_factors.utils import atomic_write_df_csv, ensure_dir, http_get_text, is_fresh, retry, utcnow, write_json

logger = logging.getLogger(__name__)


def _fred_graph_csv_url(series_id: str) -> str:
    # No API key required for this endpoint.
    return "https://fred.stlouisfed.org/graph/fredgraph.csv"


def fetch_fred_series(
    *,
    series_id: str,
    start: date,
    end: date,
    cache_dir: Path,
    ttl,
) -> pd.DataFrame:
    """
    Fetch FRED series as a dataframe with columns: date, value
    Uses fredgraph CSV endpoint (free) and caches locally.
    """
    ensure_dir(cache_dir)
    path = cache_dir / f"{series_id}.csv"
    if is_fresh(path, ttl):
        try:
            df = pd.read_csv(path)
            df["date"] = pd.to_datetime(df["date"]).dt.date
            return df.sort_values("date").reset_index(drop=True)
        except Exception:
            pass

    def _do():
        text = http_get_text(
            _fred_graph_csv_url(series_id),
            params={
                "id": series_id,
                "cosd": str(start),
                "coed": str(end),
            },
            timeout_s=60,
        )
        return text

    try:
        csv_text = retry(_do, tries=3, base_delay_s=1.5, max_delay_s=20, name=f"fred({series_id})")
    except Exception as e:
        logger.warning("FRED fetch failed for %s: %s", series_id, e)
        # fall back to stale cache if present
        if path.exists():
            df = pd.read_csv(path)
            df["date"] = pd.to_datetime(df["date"]).dt.date
            return df.sort_values("date").reset_index(drop=True)
        return pd.DataFrame(columns=["date", "value"])

    df = pd.read_csv(StringIO(csv_text))
    # Format: DATE, SERIESID
    if df.empty or df.shape[1] < 2:
        return pd.DataFrame(columns=["date", "value"])
    df = df.rename(columns={df.columns[0]: "date", df.columns[1]: "value"})
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    atomic_write_df_csv(path, df)
    write_json(
        cache_dir / f"{series_id}.meta.json",
        {
            "provider": "fredgraph",
            "series_id": series_id,
            "start": str(start),
            "end": str(end),
            "fetched_at_utc": utcnow().isoformat(),
            "rows": int(len(df)),
        },
    )
    return df











