from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import pandas as pd
import requests
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


@dataclass(frozen=True)
class SentimentConfig:
    newsapi_key: Optional[str]


def _iso_z(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _newsapi_fetch_headlines(
    api_key: str, query: str, start: date, end: date
) -> list[dict]:
    """
    Best-effort wrapper around NewsAPI (free tier constraints apply).
    Docs: https://newsapi.org/
    """
    url = "https://newsapi.org/v2/everything"
    # Free tier often supports last ~30 days only; we still call it and gracefully degrade.
    params = {
        "q": query,
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": 100,
        "from": _iso_z(datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc)),
        "to": _iso_z(datetime.combine(end, datetime.min.time(), tzinfo=timezone.utc)),
        "apiKey": api_key,
    }
    resp = requests.get(url, params=params, timeout=30)
    if resp.status_code != 200:
        return []
    payload = resp.json() or {}
    return payload.get("articles", []) or []


def build_daily_sentiment_feature(
    ticker: str, start: date, end: date, cfg: SentimentConfig
) -> pd.DataFrame:
    """
    Returns a daily sentiment feature aligned by date:
    - sentiment_compound: VADER compound score averaged per day.
    - sentiment_7d_avg: rolling 7d mean (calendar-day).
    """
    base = pd.DataFrame({"date": pd.date_range(start=start, end=end, freq="D").date})
    base["sentiment_compound"] = 0.0

    if not cfg.newsapi_key:
        base["sentiment_7d_avg"] = 0.0
        return base

    # Only query a small recent window to keep costs/rate limits low.
    recent_start = max(start, end - timedelta(days=30))
    articles = _newsapi_fetch_headlines(cfg.newsapi_key, query=ticker, start=recent_start, end=end)
    if not articles:
        base["sentiment_7d_avg"] = 0.0
        return base

    analyzer = SentimentIntensityAnalyzer()
    rows: list[dict] = []
    for a in articles:
        title = (a.get("title") or "").strip()
        desc = (a.get("description") or "").strip()
        text = (title + ". " + desc).strip()
        if not text:
            continue
        published_at = a.get("publishedAt")
        if not published_at:
            continue
        try:
            d = pd.to_datetime(published_at).date()
        except Exception:
            continue
        score = analyzer.polarity_scores(text).get("compound", 0.0)
        rows.append({"date": d, "score": float(score)})

    if not rows:
        base["sentiment_7d_avg"] = 0.0
        return base

    df = pd.DataFrame(rows)
    daily = df.groupby("date", as_index=False)["score"].mean().rename(
        columns={"score": "sentiment_compound"}
    )
    base = base.merge(daily, on="date", how="left", suffixes=("", "_y"))
    base["sentiment_compound"] = (
        base["sentiment_compound_y"].fillna(base["sentiment_compound"]).fillna(0.0)
    )
    base = base.drop(columns=["sentiment_compound_y"])

    base = base.sort_values("date")
    base["sentiment_7d_avg"] = base["sentiment_compound"].rolling(7, min_periods=1).mean()
    return base.reset_index(drop=True)











