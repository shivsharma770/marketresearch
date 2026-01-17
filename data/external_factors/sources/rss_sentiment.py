from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from data.external_factors.utils import atomic_write_df_csv, ensure_dir, is_fresh, retry, utcnow, write_json

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RssSentimentConfig:
    """
    Uses Google News RSS (free) by default. No API key.
    """

    ttl_hours: int = 24


def _google_news_rss_url(query: str) -> str:
    # Free RSS endpoint; query is URL-encoded by requests params
    return "https://news.google.com/rss/search"


def fetch_rss_sentiment_daily(
    *,
    ticker: str,
    start: date,
    end: date,
    cache_dir: Path,
    cfg: RssSentimentConfig = RssSentimentConfig(),
) -> pd.DataFrame:
    """
    Returns daily sentiment scores aligned by date:
    - news_sent_compound: average VADER compound score per day
    - news_sent_7d_avg: rolling 7d mean
    Cached and fetched at most once per TTL.
    """
    ensure_dir(cache_dir)
    ticker = ticker.upper().strip()
    out_path = cache_dir / f"{ticker}.csv"
    ttl = timedelta(hours=cfg.ttl_hours)

    if is_fresh(out_path, ttl):
        try:
            df = pd.read_csv(out_path)
            df["date"] = pd.to_datetime(df["date"]).dt.date
            return df.sort_values("date").reset_index(drop=True)
        except Exception:
            pass

    # Best-effort: only pull recent headlines to avoid large RSS histories.
    # We'll still align to full range via forward-fill and rolling stats later.
    def _do_fetch() -> str:
        params = {
            "q": f"{ticker} stock",
            "hl": "en-US",
            "gl": "US",
            "ceid": "US:en",
        }
        resp = requests.get(_google_news_rss_url(params["q"]), params=params, timeout=30)
        resp.raise_for_status()
        return resp.text

    xml = None
    try:
        xml = retry(_do_fetch, tries=3, base_delay_s=1.0, max_delay_s=12.0, name=f"rss({ticker})")
    except Exception as e:
        logger.warning("RSS fetch failed for %s: %s", ticker, e)
        if out_path.exists():
            df = pd.read_csv(out_path)
            df["date"] = pd.to_datetime(df["date"]).dt.date
            return df.sort_values("date").reset_index(drop=True)
        # fallback: neutral series
        base = pd.DataFrame({"date": pd.date_range(start=start, end=end, freq="D").date})
        base["news_sent_compound"] = 0.0
        base["news_sent_7d_avg"] = 0.0
        return base

    # Parse RSS (dependency is small + robust); if unavailable, degrade gracefully.
    try:
        import feedparser  # type: ignore

        feed = feedparser.parse(xml)
        entries = feed.entries or []
    except Exception as e:
        logger.warning("RSS parse failed for %s: %s", ticker, e)
        entries = []

    analyzer = SentimentIntensityAnalyzer()
    rows: list[dict] = []
    for it in entries:
        title = (getattr(it, "title", "") or "").strip()
        summary = (getattr(it, "summary", "") or "").strip()
        text = (title + ". " + summary).strip()
        if not text:
            continue
        # Prefer published date; fall back to updated
        dt_str = getattr(it, "published", None) or getattr(it, "updated", None)
        if not dt_str:
            continue
        try:
            d = pd.to_datetime(dt_str).date()
        except Exception:
            continue
        score = analyzer.polarity_scores(text).get("compound", 0.0)
        rows.append({"date": d, "score": float(score)})

    base = pd.DataFrame({"date": pd.date_range(start=start, end=end, freq="D").date})
    if rows:
        df = pd.DataFrame(rows)
        daily = df.groupby("date", as_index=False)["score"].mean().rename(columns={"score": "news_sent_compound"})
        base = base.merge(daily, on="date", how="left")
        base["news_sent_compound"] = base["news_sent_compound"].fillna(0.0)
    else:
        base["news_sent_compound"] = 0.0

    base = base.sort_values("date")
    base["news_sent_7d_avg"] = base["news_sent_compound"].rolling(7, min_periods=1).mean()

    atomic_write_df_csv(out_path, base)
    write_json(
        cache_dir / f"{ticker}.meta.json",
        {
            "provider": "rss:google_news",
            "ticker": ticker,
            "fetched_at_utc": utcnow().isoformat(),
            "rows": int(len(base)),
        },
    )
    return base.reset_index(drop=True)


