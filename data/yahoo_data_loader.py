from __future__ import annotations

import logging
import json
import os
import random
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

_YF_PERIOD = "10y"
_YF_INTERVAL = "1d"
_YF_AUTO_ADJUST = True

@dataclass(frozen=True)
class YahooIngestResult:
    ticker: str
    used_cache: bool
    refreshed: bool
    rows: int
    start_date: Optional[str] = None
    end_date: Optional[str] = None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _is_cache_fresh(path: Path, max_age_hours: int) -> bool:
    if not path.exists():
        return False
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return (_utcnow() - mtime) <= timedelta(hours=max_age_hours)


def _chunked(items: List[str], size: int) -> Iterable[List[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]

def _sleep_with_jitter(seconds: int, *, jitter_frac: float = 0.25) -> None:
    """
    Polite backoff with jitter to avoid synchronized retry storms.
    """
    if seconds <= 0:
        return
    j = seconds * jitter_frac
    time.sleep(max(0.0, seconds + random.uniform(-j, j)))


def _is_throttle_error(e: Exception) -> bool:
    msg = str(e)
    # yfinance often raises YFRateLimitError('Too Many Requests...') or wraps HTTP 429.
    return (
        "Too Many Requests" in msg
        or "YFRateLimitError" in msg
        or "Rate limit" in msg
        or "429" in msg
        or "likely throttled" in msg
        or "Empty dataframe" in msg
    )


def _ensure_cache_dir(data_dir: str) -> Path:
    base = Path(data_dir)
    cache_dir = base / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _cache_path(cache_dir: Path, ticker: str) -> Path:
    safe = ticker.upper().replace("/", "_").replace("\\", "_")
    return cache_dir / f"{safe}.csv"

def _meta_path(cache_dir: Path, ticker: str) -> Path:
    safe = ticker.upper().replace("/", "_").replace("\\", "_")
    return cache_dir / f"{safe}.yahoo.meta.json"


def _read_meta(cache_dir: Path, ticker: str) -> dict | None:
    p = _meta_path(cache_dir, ticker)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_meta(cache_dir: Path, ticker: str, df: pd.DataFrame) -> None:
    p = _meta_path(cache_dir, ticker)
    d = pd.to_datetime(df["date"]).dt.date
    meta = {
        "provider": "yfinance",
        "period": _YF_PERIOD,
        "interval": _YF_INTERVAL,
        "auto_adjust": _YF_AUTO_ADJUST,
        "fetched_at_utc": _utcnow().isoformat(),
        "rows": int(len(df)),
        "start_date": str(d.min()) if len(df) else None,
        "end_date": str(d.max()) if len(df) else None,
    }
    p.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _load_cached(cache_dir: Path, ticker: str) -> pd.DataFrame | None:
    path = _cache_path(cache_dir, ticker)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df.sort_values("date").reset_index(drop=True)


def _write_cached(cache_dir: Path, ticker: str, df: pd.DataFrame) -> None:
    path = _cache_path(cache_dir, ticker)
    tmp = Path(str(path) + ".tmp")
    df2 = df.copy()
    df2["date"] = pd.to_datetime(df2["date"]).dt.date.astype(str)
    df2.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _trim_to_last_10y_if_needed(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """
    Enforce policy: cache must contain only the last ~10 years of daily data.
    This avoids serving old provider data (e.g., pre-migration cache) without making any API calls.
    """
    if df is None or df.empty:
        return df, False
    d = pd.to_datetime(df["date"]).dt.date
    end = d.max()
    # Use calendar window; yfinance "10y" is approximate. Add small buffer to avoid off-by-a-few-days.
    start_limit = end - timedelta(days=(365 * 10 + 10))
    mask = d >= start_limit
    if bool(mask.all()):
        return df, False
    out = df.loc[mask].copy().sort_values("date").reset_index(drop=True)
    return out, True


def _normalize_yahoo_df(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Converts a yfinance dataframe (DatetimeIndex) into our canonical OHLCV schema.
    Expects columns: Open, High, Low, Close, Volume (already adjusted if auto_adjust=True).
    """
    df = raw.copy()
    if df.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    df = df.reset_index()
    # yfinance uses "Date" or "Datetime"
    date_col = "Date" if "Date" in df.columns else ("Datetime" if "Datetime" in df.columns else None)
    if not date_col:
        # fall back: first column is usually the index name
        date_col = df.columns[0]
    df["date"] = pd.to_datetime(df[date_col]).dt.date

    cols = {}
    for c in df.columns:
        lc = str(c).lower()
        if lc == "open":
            cols[c] = "open"
        elif lc == "high":
            cols[c] = "high"
        elif lc == "low":
            cols[c] = "low"
        elif lc == "close":
            cols[c] = "close"
        elif lc == "volume":
            cols[c] = "volume"
    df = df.rename(columns=cols)
    keep = ["date", "open", "high", "low", "close", "volume"]
    df = df[[c for c in keep if c in df.columns]].copy()

    # Coerce numeric
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"])

    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df


def _download_batch(
    tickers: List[str],
    *,
    period: str | None = _YF_PERIOD,
    start: datetime | None = None,
    end: datetime | None = None,
    interval: str = _YF_INTERVAL,
) -> pd.DataFrame:
    """
    Single bulk yfinance call for the provided batch.
    IMPORTANT: do not loop ticker-by-ticker here.
    """
    # threads=False reduces the chance of concurrent hammering / throttling
    kwargs = {
        "tickers": tickers,
        "interval": interval,
        "group_by": "ticker",
        "auto_adjust": _YF_AUTO_ADJUST,  # adjusted OHLC where applicable
        "threads": False,
        "progress": False,
        "actions": False,
    }
    if start is not None or end is not None:
        # Incremental mode (preferred when cache exists)
        if start is not None:
            kwargs["start"] = start.date().isoformat()
        if end is not None:
            kwargs["end"] = end.date().isoformat()
    else:
        # Full bootstrap only when no cache exists
        kwargs["period"] = period or _YF_PERIOD
    return yf.download(**kwargs)


def ensure_cached_yahoo_ohlcv(
    *,
    tickers: List[str],
    data_dir: str = "data",
    max_age_hours: int = 24,
    batch_size: int = 3,
    backoff_seconds: int = 10,
) -> List[YahooIngestResult]:
    """
    Ensures cached OHLCV for each ticker using yfinance with strict call minimization:
    - Single bulk download per batch (multi-ticker)
    - Cache TTL (default 24h). If fresh, never calls yfinance.
    - If download fails (rate-limit, network), falls back to any existing cache.
    - No tight retries; optional backoff between batches.
    """
    tickers = [t.upper().strip() for t in tickers if t and t.strip()]
    tickers = list(dict.fromkeys(tickers))  # dedupe preserve order
    if not tickers:
        return []

    cache_dir = _ensure_cache_dir(data_dir)

    # Determine which tickers need refresh based on cache freshness.
    # IMPORTANT: if a cache exists, we do NOT re-download 10y. We incrementally fetch missing days only.
    need_full: List[str] = []
    need_incr: List[str] = []
    last_dates: dict[str, datetime] = {}
    results: dict[str, YahooIngestResult] = {}
    for t in tickers:
        cache_path = _cache_path(cache_dir, t)
        meta = _read_meta(cache_dir, t)
        has_current_meta = bool(
            meta
            and meta.get("provider") == "yfinance"
            and meta.get("period") == _YF_PERIOD
            and meta.get("interval") == _YF_INTERVAL
            and bool(meta.get("auto_adjust")) == _YF_AUTO_ADJUST
        )

        cached = _load_cached(cache_dir, t)

        if _is_cache_fresh(cache_path, max_age_hours=max_age_hours) and has_current_meta and cached is not None and not cached.empty:
            cached = _load_cached(cache_dir, t)
            if cached is not None and not cached.empty:
                trimmed, changed = _trim_to_last_10y_if_needed(cached)
                if changed:
                    _write_cached(cache_dir, t, trimmed)
                    cached = trimmed
            rows = 0 if cached is None else len(cached)
            start = None
            end = None
            if cached is not None and not cached.empty:
                start = str(pd.to_datetime(cached["date"]).dt.date.min())
                end = str(pd.to_datetime(cached["date"]).dt.date.max())
            results[t] = YahooIngestResult(
                ticker=t,
                used_cache=True,
                refreshed=False,
                rows=rows,
                start_date=start,
                end_date=end,
            )
        else:
            # If cache exists, refresh incrementally (only missing range).
            if cached is not None and not cached.empty:
                # Fetch only missing data starting from the last cached date (inclusive).
                # We'll de-duplicate by date after download.
                ld = pd.to_datetime(cached["date"]).max()
                last_dates[t] = datetime.combine(pd.to_datetime(ld).date(), datetime.min.time(), tzinfo=timezone.utc)
                need_incr.append(t)
            else:
                # No cache exists -> full bootstrap (10y)
                need_full.append(t)

    throttled = False

    # 1) Full bootstrap for tickers with no cache (one-time)
    for batch in _chunked(need_full, max(1, batch_size)):
        if throttled:
            break
        try:
            raw = _download_batch(batch, period=_YF_PERIOD)
            if raw is None or getattr(raw, "empty", False):
                raise RuntimeError("Empty dataframe (likely throttled).")
        except Exception as e:
            if _is_throttle_error(e):
                throttled = True
                logger.warning("Yahoo throttling detected during full download. Backing off 30-60s.")
                _sleep_with_jitter(random.randint(30, 60), jitter_frac=0.2)
            logger.warning("Yahoo full download failed for batch %s: %s", batch, e)
            for t in batch:
                cached = _load_cached(cache_dir, t)
                if cached is None or cached.empty:
                    # IMPORTANT: Do not crash the whole run if Yahoo is throttling and a ticker has no cache yet.
                    # Return an "empty" result; callers can decide to retry later.
                    results[t] = YahooIngestResult(
                        ticker=t,
                        used_cache=False,
                        refreshed=False,
                        rows=0,
                        start_date=None,
                        end_date=None,
                    )
                else:
                    results[t] = YahooIngestResult(
                        ticker=t,
                        used_cache=True,
                        refreshed=False,
                        rows=len(cached),
                        start_date=str(pd.to_datetime(cached["date"]).dt.date.min()),
                        end_date=str(pd.to_datetime(cached["date"]).dt.date.max()),
                    )
            _sleep_with_jitter(backoff_seconds, jitter_frac=0.35)
            continue

        for t in batch:
            cached = _load_cached(cache_dir, t)
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    sub = raw[t].copy() if t in raw.columns.get_level_values(0) else pd.DataFrame()
                else:
                    sub = raw.copy()
                df_new = _normalize_yahoo_df(sub)
                if df_new.empty:
                    # Do not overwrite cache with empty data
                    if cached is not None and not cached.empty:
                        results[t] = YahooIngestResult(
                            ticker=t,
                            used_cache=True,
                            refreshed=False,
                            rows=len(cached),
                            start_date=str(pd.to_datetime(cached["date"]).dt.date.min()),
                            end_date=str(pd.to_datetime(cached["date"]).dt.date.max()),
                        )
                        continue
                    # No cache exists yet; don't raise (keeps API resilient under throttling)
                    results[t] = YahooIngestResult(
                        ticker=t,
                        used_cache=False,
                        refreshed=False,
                        rows=0,
                        start_date=None,
                        end_date=None,
                    )
                    continue

                _write_cached(cache_dir, t, df_new)
                _write_meta(cache_dir, t, df_new)
                results[t] = YahooIngestResult(
                    ticker=t,
                    used_cache=False,
                    refreshed=True,
                    rows=len(df_new),
                    start_date=str(df_new["date"].min()),
                    end_date=str(df_new["date"].max()),
                )
            except Exception as e:
                logger.warning("Failed to process Yahoo full data for %s: %s", t, e)
                if cached is None or cached.empty:
                    results[t] = YahooIngestResult(
                        ticker=t,
                        used_cache=False,
                        refreshed=False,
                        rows=0,
                        start_date=None,
                        end_date=None,
                    )
                else:
                    results[t] = YahooIngestResult(
                        ticker=t,
                        used_cache=True,
                        refreshed=False,
                        rows=len(cached),
                        start_date=str(pd.to_datetime(cached["date"]).dt.date.min()),
                        end_date=str(pd.to_datetime(cached["date"]).dt.date.max()),
                    )

        _sleep_with_jitter(backoff_seconds, jitter_frac=0.35)

    # 2) Incremental refresh for tickers with existing cache
    for batch in _chunked(need_incr, max(1, batch_size)):
        if throttled:
            break
        # compute a batch start that covers all tickers
        batch_starts = []
        for t in batch:
            ld = last_dates.get(t)
            if ld:
                batch_starts.append(ld)
        start_dt = min(batch_starts) if batch_starts else (_utcnow() - timedelta(days=7))
        end_dt = _utcnow() + timedelta(days=1)
        try:
            raw = _download_batch(batch, start=start_dt, end=end_dt, period=None)
            if raw is None or getattr(raw, "empty", False):
                raise RuntimeError("Empty dataframe (likely throttled).")
        except Exception as e:
            if _is_throttle_error(e):
                throttled = True
                logger.warning("Yahoo throttling detected during incremental download. Backing off 30-60s.")
                _sleep_with_jitter(random.randint(30, 60), jitter_frac=0.2)
            logger.warning("Yahoo incremental download failed for batch %s: %s", batch, e)
            for t in batch:
                cached = _load_cached(cache_dir, t)
                if cached is None or cached.empty:
                    results[t] = YahooIngestResult(
                        ticker=t,
                        used_cache=False,
                        refreshed=False,
                        rows=0,
                        start_date=None,
                        end_date=None,
                    )
                else:
                    results[t] = YahooIngestResult(
                        ticker=t,
                        used_cache=True,
                        refreshed=False,
                        rows=len(cached),
                        start_date=str(pd.to_datetime(cached["date"]).dt.date.min()),
                        end_date=str(pd.to_datetime(cached["date"]).dt.date.max()),
                    )
            _sleep_with_jitter(backoff_seconds, jitter_frac=0.35)
            continue

        for t in batch:
            cached = _load_cached(cache_dir, t)
            if cached is None or cached.empty:
                # Shouldn't happen for need_incr, but be safe
                need_full.append(t)
                continue
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    sub = raw[t].copy() if t in raw.columns.get_level_values(0) else pd.DataFrame()
                else:
                    sub = raw.copy()
                df_new = _normalize_yahoo_df(sub)

                if df_new.empty:
                    # likely no new rows; keep cache and update result
                    results[t] = YahooIngestResult(
                        ticker=t,
                        used_cache=True,
                        refreshed=False,
                        rows=len(cached),
                        start_date=str(pd.to_datetime(cached["date"]).dt.date.min()),
                        end_date=str(pd.to_datetime(cached["date"]).dt.date.max()),
                    )
                    continue

                merged = pd.concat([cached, df_new], ignore_index=True)
                merged["date"] = pd.to_datetime(merged["date"]).dt.date
                merged = merged.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
                merged, _ = _trim_to_last_10y_if_needed(merged)
                _write_cached(cache_dir, t, merged)
                _write_meta(cache_dir, t, merged)
                results[t] = YahooIngestResult(
                    ticker=t,
                    used_cache=False,
                    refreshed=True,
                    rows=len(merged),
                    start_date=str(pd.to_datetime(merged["date"]).dt.date.min()),
                    end_date=str(pd.to_datetime(merged["date"]).dt.date.max()),
                )
            except Exception as e:
                logger.warning("Failed to merge incremental Yahoo data for %s: %s", t, e)
                results[t] = YahooIngestResult(
                    ticker=t,
                    used_cache=True,
                    refreshed=False,
                    rows=len(cached),
                    start_date=str(pd.to_datetime(cached["date"]).dt.date.min()),
                    end_date=str(pd.to_datetime(cached["date"]).dt.date.max()),
                )

        _sleep_with_jitter(backoff_seconds, jitter_frac=0.35)

    # Ensure every requested ticker has a result entry, even if we stopped early due to throttling.
    # This keeps callers (API/CLI) resilient and avoids KeyError.
    for t in tickers:
        if t in results:
            continue
        cached = _load_cached(cache_dir, t)
        if cached is None or cached.empty:
            results[t] = YahooIngestResult(
                ticker=t,
                used_cache=False,
                refreshed=False,
                rows=0,
                start_date=None,
                end_date=None,
            )
        else:
            results[t] = YahooIngestResult(
                ticker=t,
                used_cache=True,
                refreshed=False,
                rows=len(cached),
                start_date=str(pd.to_datetime(cached["date"]).dt.date.min()),
                end_date=str(pd.to_datetime(cached["date"]).dt.date.max()),
            )

    return [results[t] for t in tickers]


