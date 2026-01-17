from __future__ import annotations

import logging
from datetime import date
from datetime import timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from data.external_factors.utils import atomic_write_df_csv, ensure_dir, is_fresh, retry, utcnow, write_json

logger = logging.getLogger(__name__)


WIKI_PAGE_TITLES = {
    "AAPL": "Apple_Inc.",
    "TSLA": "Tesla,_Inc.",
    "NVDA": "Nvidia",
    "MSFT": "Microsoft",
    "GOOGL": "Alphabet_Inc.",
    "PLTR": "Palantir_Technologies",
    "META": "Meta_Platforms",
    "AMZN": "Amazon_(company)",
    "NFLX": "Netflix",
}


def _fmt_yyyymmdd(d: date) -> str:
    return f"{d.year:04d}{d.month:02d}{d.day:02d}00"


def fetch_wikipedia_pageviews_daily(
    *,
    ticker: str,
    start: date,
    end: date,
    cache_dir: Path,
    ttl_days: int = 7,
) -> pd.DataFrame:
    """
    Wikipedia pageviews API (free) - daily view counts for a given article title.
    Cached (default TTL 7 days). If no mapping exists, returns zeros.
    """
    ensure_dir(cache_dir)
    t = ticker.upper().strip()
    title = WIKI_PAGE_TITLES.get(t)
    out_path = cache_dir / f"{t}.csv"

    if is_fresh(out_path, timedelta(days=ttl_days)):
        try:
            df = pd.read_csv(out_path)
            df["date"] = pd.to_datetime(df["date"]).dt.date
            return df.sort_values("date").reset_index(drop=True)
        except Exception:
            pass

    base = pd.DataFrame({"date": pd.date_range(start=start, end=end, freq="D").date})
    base["wiki_pageviews"] = 0.0
    if not title:
        atomic_write_df_csv(out_path, base)
        return base

    url = (
        "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"en.wikipedia/all-access/all-agents/{title}/daily/{_fmt_yyyymmdd(start)}/{_fmt_yyyymmdd(end)}"
    )

    def _do():
        resp = requests.get(
            url,
            timeout=30,
            headers={
                # Wikimedia APIs frequently require a UA; include project + contact.
                "User-Agent": "marketresearchproj/1.0 (external-factors; contact: local-dev)",
            },
        )
        resp.raise_for_status()
        return resp.json()

    try:
        payload = retry(_do, tries=3, base_delay_s=1.0, max_delay_s=12.0, name=f"wiki({t})")
        items = payload.get("items", []) or []
        rows = []
        for it in items:
            ts = it.get("timestamp")
            views = it.get("views")
            if not ts:
                continue
            d = pd.to_datetime(ts[:8]).date()
            rows.append({"date": d, "wiki_pageviews": float(views or 0)})
        if rows:
            df = pd.DataFrame(rows).drop_duplicates(subset=["date"]).sort_values("date")
            base = base.merge(df, on="date", how="left", suffixes=("", "_y"))
            base["wiki_pageviews"] = base["wiki_pageviews_y"].fillna(base["wiki_pageviews"]).fillna(0.0)
            base = base.drop(columns=["wiki_pageviews_y"])
    except Exception as e:
        logger.warning("Wikipedia fetch failed for %s: %s", t, e)
        if out_path.exists():
            df = pd.read_csv(out_path)
            df["date"] = pd.to_datetime(df["date"]).dt.date
            return df.sort_values("date").reset_index(drop=True)

    atomic_write_df_csv(out_path, base)
    write_json(
        cache_dir / f"{t}.meta.json",
        {
            "provider": "wikimedia_pageviews",
            "title": title,
            "fetched_at_utc": utcnow().isoformat(),
            "rows": int(len(base)),
        },
    )
    return base.reset_index(drop=True)


