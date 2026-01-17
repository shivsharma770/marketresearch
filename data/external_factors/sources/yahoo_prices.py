from __future__ import annotations

import logging
import random
from datetime import date, timedelta
from io import StringIO
from pathlib import Path
from typing import Iterable, List

import pandas as pd
import yfinance as yf

from data.external_factors.utils import atomic_write_df_csv, ensure_dir, is_fresh, retry, utcnow, write_json

logger = logging.getLogger(__name__)

def _sleep_with_jitter(seconds: int, *, jitter_frac: float = 0.25) -> None:
    if seconds <= 0:
        return
    j = seconds * jitter_frac
    import time

    time.sleep(max(0.0, seconds + random.uniform(-j, j)))


def _is_throttle_error(e: Exception) -> bool:
    msg = str(e)
    return (
        "Too Many Requests" in msg
        or "YFRateLimitError" in msg
        or "Rate limit" in msg
        or "429" in msg
    )

def _chunked(items: List[str], size: int) -> Iterable[List[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    out = df.copy().reset_index()
    if "Date" in out.columns:
        out = out.rename(columns={"Date": "date"})
    elif "Datetime" in out.columns:
        out = out.rename(columns={"Datetime": "date"})
    elif "index" in out.columns:
        out = out.rename(columns={"index": "date"})
    out = out.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    out["date"] = pd.to_datetime(out["date"]).dt.date
    out = out[["date", "open", "high", "low", "close", "volume"]]
    for c in ["open", "high", "low", "close", "volume"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna().drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    return out


def download_yahoo_ohlcv_daily(
    *,
    tickers: list[str],
    start: date,
    end: date,
    cache_dir: Path,
    ttl,
    batch_size: int = 3,
    backoff_seconds: int = 5,
    auto_adjust: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Batch downloads daily OHLCV for multiple tickers using yfinance in as few calls as possible.
    Caches each ticker as CSV under cache_dir.
    """
    ensure_dir(cache_dir)
    tickers = [t.upper().strip() for t in tickers if t and t.strip()]
    tickers = list(dict.fromkeys(tickers))
    out: dict[str, pd.DataFrame] = {}

    need_full: list[str] = []
    need_incr: list[str] = []
    last_dates: dict[str, date] = {}
    for t in tickers:
        p = cache_dir / f"{t}.csv"
        if is_fresh(p, ttl):
            try:
                df = pd.read_csv(p)
                df["date"] = pd.to_datetime(df["date"]).dt.date
                df = df.sort_values("date").reset_index(drop=True)
                # IMPORTANT: Treat empty cached CSVs as stale (these often come from throttled yfinance runs).
                # Never let an empty cache block future refreshes.
                if not df.empty:
                    out[t] = df
                    # Even if TTL says "fresh", we may still be behind the requested end date
                    # (e.g., a previous run was throttled). In that case, do an incremental refresh.
                    try:
                        last_dt = out[t]["date"].max()
                    except Exception:
                        last_dt = None
                    if last_dt is not None and last_dt < end:
                        last_dates[t] = last_dt
                        need_incr.append(t)
                        continue
                    continue
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
                try:
                    (cache_dir / f"{t}.meta.json").unlink(missing_ok=True)
                except Exception:
                    pass
            except Exception:
                pass
        # stale or missing -> decide incremental vs full
        if p.exists():
            try:
                df_old = pd.read_csv(p)
                if not df_old.empty and "date" in df_old.columns:
                    df_old["date"] = pd.to_datetime(df_old["date"]).dt.date
                    out[t] = df_old.sort_values("date").reset_index(drop=True)
                    last_dates[t] = out[t]["date"].max()
                    need_incr.append(t)
                    continue
            except Exception:
                pass
        need_full.append(t)

    stop_fetching = False
    # Full bootstrap (only if no cache exists)
    for batch in _chunked(need_full, max(1, batch_size)):
        if stop_fetching:
            break
        def _do():
            logger.info("yfinance download batch size=%s (%s..%s)", len(batch), start, end)
            return yf.download(
                tickers=batch,
                start=str(start),
                end=str(end),
                interval="1d",
                group_by="ticker",
                auto_adjust=auto_adjust,
                threads=False,
                progress=False,
                actions=False,
            )

        try:
            raw = retry(_do, tries=3, base_delay_s=1.5, max_delay_s=20, name="yfinance.download(batch)")
        except Exception as e:
            # If rate-limited, do not keep hammering; fall back to cache/empty.
            logger.warning("yfinance batch failed: %s", e)
            if _is_throttle_error(e):
                stop_fetching = True
                logger.warning("Yahoo throttling detected. Backing off 30-60s and stopping further Yahoo calls.")
                _sleep_with_jitter(random.randint(30, 60), jitter_frac=0.2)
            continue

        # yfinance sometimes returns an empty frame on throttle without raising.
        if raw is None or getattr(raw, "empty", False):
            logger.warning("yfinance returned empty dataframe for batch; likely throttled. Using cache/empty.")
            stop_fetching = True
            _sleep_with_jitter(random.randint(30, 60), jitter_frac=0.2)
            continue

        for t in batch:
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    # If a single ticker failed, yfinance may omit it while returning others.
                    # Treat missing tickers as empty and continue (preserves partial success).
                    sub = raw[t].copy() if t in raw.columns.get_level_values(0) else pd.DataFrame()
                else:
                    sub = raw.copy()
                df = _normalize_ohlcv(sub)
                out[t] = df
                # Never overwrite with empty
                if not df.empty:
                    atomic_write_df_csv(cache_dir / f"{t}.csv", df)
                    write_json(
                        cache_dir / f"{t}.meta.json",
                        {
                            "provider": "yfinance",
                            "auto_adjust": bool(auto_adjust),
                            "interval": "1d",
                            "start": str(start),
                            "end": str(end),
                            "fetched_at_utc": utcnow().isoformat(),
                            "rows": int(len(df)),
                        },
                    )
            except Exception as e:
                logger.warning("Failed to normalize/cache yahoo data for %s: %s", t, e)
        # polite backoff to reduce rate-limit risk
        _sleep_with_jitter(backoff_seconds, jitter_frac=0.35)

    # Incremental refresh for tickers with existing cache (fetch only missing days)
    for batch in _chunked(need_incr, max(1, batch_size)):
        if stop_fetching:
            break
        # start from the earliest last_date among tickers in the batch (inclusive)
        starts = []
        for t in batch:
            ld = last_dates.get(t)
            if ld:
                starts.append(ld)
        start_batch = min(starts) if starts else start

        def _do_incr():
            logger.info("yfinance incremental batch size=%s (%s..%s)", len(batch), start_batch, end)
            return yf.download(
                tickers=batch,
                start=str(start_batch),
                end=str(end),
                interval="1d",
                group_by="ticker",
                auto_adjust=auto_adjust,
                threads=False,
                progress=False,
                actions=False,
            )

        try:
            raw = retry(_do_incr, tries=3, base_delay_s=1.5, max_delay_s=20, name="yfinance.download(incremental)")
        except Exception as e:
            logger.warning("yfinance incremental batch failed: %s", e)
            if _is_throttle_error(e):
                stop_fetching = True
                _sleep_with_jitter(random.randint(30, 60), jitter_frac=0.2)
            continue

        if raw is None or getattr(raw, "empty", False):
            logger.warning("yfinance returned empty dataframe for incremental batch; likely throttled.")
            stop_fetching = True
            _sleep_with_jitter(random.randint(30, 60), jitter_frac=0.2)
            continue

        for t in batch:
            try:
                old = out.get(t)
                if old is None or old.empty:
                    continue
                if isinstance(raw.columns, pd.MultiIndex):
                    sub = raw[t].copy() if t in raw.columns.get_level_values(0) else pd.DataFrame()
                else:
                    sub = raw.copy()
                df_new = _normalize_ohlcv(sub)
                if df_new.empty:
                    continue
                merged = pd.concat([old, df_new], ignore_index=True)
                merged["date"] = pd.to_datetime(merged["date"]).dt.date
                merged = merged.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
                out[t] = merged
                atomic_write_df_csv(cache_dir / f"{t}.csv", merged)
            except Exception as e:
                logger.warning("Failed to merge incremental yahoo prices for %s: %s", t, e)
        _sleep_with_jitter(backoff_seconds, jitter_frac=0.35)

    # Ensure all requested tickers have entries (fallback: empty df)
    for t in tickers:
        out.setdefault(t, pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"]))
    return out


