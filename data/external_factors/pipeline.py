from __future__ import annotations

import logging
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from data.external_factors.config import (
    COMMODITY_TICKERS,
    CRYPTO_TICKERS,
)
from data.external_factors.config import (
    FX_TICKERS,
    FRED_DAILY,
    FRED_MONTHLY_OR_Q,
    MARKET_ETFS,
    SECTOR_ETFS,
    ExternalFactorConfig,
)
from data.external_factors.sources.fred import fetch_fred_series
from data.external_factors.sources.rss_sentiment import fetch_rss_sentiment_daily
from data.external_factors.sources.wikipedia import fetch_wikipedia_pageviews_daily
from data.external_factors.sources.yahoo_prices import download_yahoo_ohlcv_daily
from data.external_factors.sources.yahoo_fundamentals import fetch_company_fundamentals_quarterly, fetch_earnings_dates
from data.external_factors.utils import FactorMeta, ensure_dir, write_json

logger = logging.getLogger(__name__)


def _safe_pct_change(s: pd.Series) -> pd.Series:
    out = s.pct_change(fill_method=None)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def _make_daily_index(start: date, end: date) -> pd.DataFrame:
    return pd.DataFrame({"date": pd.date_range(start=start, end=end, freq="D").date})


def _ffill_daily(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    df2 = df.sort_values(date_col)
    for c in df2.columns:
        if c == date_col:
            continue
        df2[c] = df2[c].ffill()
    return df2


def _ensure_datetime_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.date


def build_external_factors_for_stock(
    *,
    stock_ticker: str,
    stock_price_df: pd.DataFrame,
    cfg: ExternalFactorConfig = ExternalFactorConfig(),
    buffer_days: int = 7,
) -> tuple[pd.DataFrame, dict[str, FactorMeta]]:
    """
    Returns (daily_factor_df, column_metadata).
    Output df includes `date` and factor columns aligned to the stock's date range.
    """
    stock_ticker = stock_ticker.upper().strip()
    df_price = stock_price_df.copy()
    df_price["date"] = _ensure_datetime_date(df_price["date"])
    start = df_price["date"].min()
    end = df_price["date"].max()

    # Buffer for externals (handle holidays/weekends). For incremental updates, caller can set buffer_days=0
    # to avoid querying older dates than the current cache end date.
    start_ext = start - timedelta(days=max(0, int(buffer_days)))
    end_ext = end

    base = _make_daily_index(start_ext, end_ext)
    meta: dict[str, FactorMeta] = {}

    # 1) Yahoo market/sector/commodities/crypto/fx (daily OHLCV)
    yahoo_cache = ensure_dir(Path(cfg.data_dir) / "factors_cache" / "yahoo_prices")
    yahoo_tickers = list(dict.fromkeys(MARKET_ETFS + SECTOR_ETFS + COMMODITY_TICKERS + CRYPTO_TICKERS + FX_TICKERS))
    yahoo = download_yahoo_ohlcv_daily(
        tickers=yahoo_tickers,
        start=start_ext,
        end=end_ext,
        cache_dir=yahoo_cache,
        ttl=cfg.cache_ttl_prices,
        batch_size=cfg.yahoo_batch_size,
        backoff_seconds=cfg.yahoo_backoff_seconds,
        auto_adjust=True,
    )

    for t, dfx in yahoo.items():
        if dfx.empty:
            continue
        tmp = dfx[["date", "close"]].copy()
        tmp["date"] = _ensure_datetime_date(tmp["date"])
        close_col = f"{t}_close"
        ret_col = f"{t}_ret1d"
        tmp = tmp.rename(columns={"close": close_col})
        tmp[ret_col] = _safe_pct_change(tmp[close_col])
        base = base.merge(tmp, on="date", how="left")
        meta[close_col] = FactorMeta(source="yfinance", frequency="daily", description=f"{t} adjusted close")
        meta[ret_col] = FactorMeta(source="yfinance", frequency="daily", description=f"{t} 1d return (adj close)")

        # rolling averages for sector ETFs requested
        if t in SECTOR_ETFS:
            for win in (7, 30):
                col = f"{t}_close_sma{win}"
                base[col] = pd.to_numeric(base[close_col], errors="coerce").rolling(win, min_periods=1).mean()
                meta[col] = FactorMeta(source="derived", frequency="daily", description=f"{t} close {win}d SMA")

    # 2) FRED daily series (VIX, yields, fed funds)
    fred_daily_cache = ensure_dir(Path(cfg.data_dir) / "factors_cache" / "fred_daily")
    for sid, col in FRED_DAILY.items():
        series = fetch_fred_series(
            series_id=sid, start=start_ext, end=end_ext, cache_dir=fred_daily_cache, ttl=cfg.cache_ttl_fred_daily
        )
        if series.empty:
            base[col] = np.nan
            continue
        tmp = series.rename(columns={"value": col})
        base = base.merge(tmp[["date", col]], on="date", how="left")
        meta[col] = FactorMeta(source=f"fred:{sid}", frequency="daily", description=f"FRED series {sid}")

    # Derived yield curve spread 10y-2y
    if "ust_10y" in base.columns and "ust_2y" in base.columns:
        base["yc_10y_2y"] = base["ust_10y"] - base["ust_2y"]
        meta["yc_10y_2y"] = FactorMeta(source="derived", frequency="daily", description="Yield curve spread (10Y-2Y)")

    # 3) FRED slow series (monthly/quarterly) -> forward-fill to daily
    fred_slow_cache = ensure_dir(Path(cfg.data_dir) / "factors_cache" / "fred_slow")
    for sid, (col, freq) in FRED_MONTHLY_OR_Q.items():
        series = fetch_fred_series(
            series_id=sid, start=start_ext, end=end_ext, cache_dir=fred_slow_cache, ttl=cfg.cache_ttl_fred_slow
        )
        if series.empty:
            base[col] = np.nan
            continue
        tmp = series.rename(columns={"value": col})
        base = base.merge(tmp[["date", col]], on="date", how="left")
        meta[col] = FactorMeta(source=f"fred:{sid}", frequency=freq, description=f"FRED series {sid}")

    base = base.sort_values("date")
    base = _ffill_daily(base, "date")

    # 4) Company-level: RSS news sentiment (free) + Wikipedia views (free)
    rss_cache = ensure_dir(Path(cfg.data_dir) / "factors_cache" / "rss_sentiment")
    rss_df = fetch_rss_sentiment_daily(ticker=stock_ticker, start=start_ext, end=end_ext, cache_dir=rss_cache)
    base = base.merge(rss_df, on="date", how="left")
    meta["news_sent_compound"] = FactorMeta(source="rss:google_news", frequency="daily", description="News sentiment (VADER compound)")
    meta["news_sent_7d_avg"] = FactorMeta(source="derived", frequency="daily", description="News sentiment 7d rolling mean")

    wiki_cache = ensure_dir(Path(cfg.data_dir) / "factors_cache" / "wikipedia")
    wiki_df = fetch_wikipedia_pageviews_daily(ticker=stock_ticker, start=start_ext, end=end_ext, cache_dir=wiki_cache)
    base = base.merge(wiki_df, on="date", how="left")
    meta["wiki_pageviews"] = FactorMeta(source="wikimedia", frequency="daily", description="Wikipedia pageviews (daily)")

    # 4b) Company fundamentals/earnings (quarterly, cached with long TTL) -> forward-fill daily
    fund_cache = ensure_dir(Path(cfg.data_dir) / "factors_cache" / "fundamentals")
    q = fetch_company_fundamentals_quarterly(ticker=stock_ticker, cache_dir=fund_cache, ttl_days=int(cfg.cache_ttl_company_lowfreq.days))
    if q is not None and not q.empty:
        q2 = q.copy()
        q2["date"] = _ensure_datetime_date(q2["date"])
        base = base.merge(q2, on="date", how="left")
        for col in ["revenue", "gross_profit", "operating_income", "net_income", "eps", "fcf", "cash", "debt"]:
            if col in base.columns:
                meta[col] = FactorMeta(source="yfinance_fundamentals", frequency="quarterly", description=f"{stock_ticker} quarterly {col}")
        # Derived margins
        if "revenue" in base.columns and base["revenue"].notna().any():
            if "gross_profit" in base.columns:
                base["gross_margin"] = base["gross_profit"] / base["revenue"]
                meta["gross_margin"] = FactorMeta(source="derived", frequency="quarterly", description="Gross margin (gross_profit/revenue)")
            if "operating_income" in base.columns:
                base["operating_margin"] = base["operating_income"] / base["revenue"]
                meta["operating_margin"] = FactorMeta(source="derived", frequency="quarterly", description="Operating margin (operating_income/revenue)")

    earn = fetch_earnings_dates(ticker=stock_ticker, cache_dir=fund_cache, ttl_days=int(cfg.cache_ttl_company_lowfreq.days))
    if earn is not None and not earn.empty:
        base = base.merge(earn, on="date", how="left")
        base["earnings_day"] = base["earnings_day"].fillna(0.0)
        meta["earnings_day"] = FactorMeta(source="yfinance_earnings", frequency="quarterly", description="Earnings announcement day flag")
    else:
        base["earnings_day"] = 0.0
        meta["earnings_day"] = FactorMeta(source="yfinance_earnings", frequency="quarterly", description="Earnings announcement day flag")

    # 5) Peer/competition features (optional; no extra API calls)
    if cfg.include_peers:
        # Use other stocks in STOCKS_DEFAULT as peers if their cache exists.
        peer_dir = Path(cfg.data_dir) / "cache"
        try:
            from data.external_factors.config import STOCKS_DEFAULT
        except Exception:
            STOCKS_DEFAULT = []
        peers = [p for p in STOCKS_DEFAULT if p != stock_ticker]
        peer_rets = []
        for p in peers:
            pth = peer_dir / f"{p}.csv"
            if not pth.exists():
                continue
            pdf = pd.read_csv(pth)
            pdf["date"] = _ensure_datetime_date(pdf["date"])
            if "close" not in pdf.columns:
                continue
            tmp = pdf[["date", "close"]].rename(columns={"close": f"{p}_close"})
            base = base.merge(tmp, on="date", how="left")
            base[f"{p}_ret1d"] = _safe_pct_change(base[f"{p}_close"])
            peer_rets.append(base[f"{p}_ret1d"])
            meta[f"{p}_ret1d"] = FactorMeta(source="peer", frequency="daily", description=f"{p} 1d return (peer)")

        # Peer basket return + rolling correlation to peer basket
        if peer_rets:
            base["peer_ret1d_mean"] = pd.concat(peer_rets, axis=1).mean(axis=1).fillna(0.0)
            meta["peer_ret1d_mean"] = FactorMeta(
                source="derived", frequency="daily", description="Mean 1d return of peer basket"
            )
            # stock return from its own close
            if "close" in df_price.columns:
                base = base.merge(
                    df_price[["date", "close"]].rename(columns={"close": f"{stock_ticker}_close"}),
                    on="date",
                    how="left",
                )
                base[f"{stock_ticker}_ret1d"] = _safe_pct_change(base[f"{stock_ticker}_close"]).fillna(0.0)
                base["peer_corr_30d"] = (
                    pd.Series(base[f"{stock_ticker}_ret1d"])
                    .rolling(30)
                    .corr(pd.Series(base["peer_ret1d_mean"]))
                ).fillna(0.0)
                meta["peer_corr_30d"] = FactorMeta(
                    source="derived",
                    frequency="daily",
                    description="30d rolling correlation vs peer basket returns",
                )

    # Trim back to stock's range (trading days are subset; we keep only dates that appear in stock)
    stock_dates = set(df_price["date"].tolist())
    base = base[base["date"].isin(stock_dates)].copy().sort_values("date").reset_index(drop=True)

    # Safe defaults:
    # - For returns and spreads: fill missing with 0
    for c in base.columns:
        if c == "date":
            continue
        if c.endswith("_ret1d") or c.startswith("yc_"):
            base[c] = base[c].fillna(0.0)

    # Remaining: keep NaN for now; ML pipeline will impute
    return base, meta


def write_factors_for_stock(
    *,
    stock_ticker: str,
    stock_price_df: pd.DataFrame,
    cfg: ExternalFactorConfig = ExternalFactorConfig(),
) -> tuple[Path, Path]:
    out_dir = ensure_dir(Path(cfg.data_dir) / "factors")
    df, meta = build_external_factors_for_stock(stock_ticker=stock_ticker, stock_price_df=stock_price_df, cfg=cfg)
    csv_path = out_dir / f"{stock_ticker.upper()}_factors.csv"
    meta_path = out_dir / f"{stock_ticker.upper()}_factors.meta.json"
    df.to_csv(csv_path, index=False)
    write_json(
        meta_path,
        {
            "ticker": stock_ticker.upper(),
            "rows": int(len(df)),
            "generated_at_utc": pd.Timestamp.utcnow().isoformat(),
            "date_start": str(df["date"].min()) if len(df) else None,
            "date_end": str(df["date"].max()) if len(df) else None,
            "columns": {k: asdict(v) for k, v in meta.items()},
        },
    )
    return csv_path, meta_path


def update_factors_for_stock(
    *,
    stock_ticker: str,
    stock_price_df: pd.DataFrame,
    cfg: ExternalFactorConfig = ExternalFactorConfig(),
) -> tuple[Path, Path]:
    """
    Incrementally updates the unified factors file:
    - If no factors file exists yet -> full build.
    - If factors exist -> only fetch/build from the last cached date (inclusive) through the latest price date.

    This is designed to keep the frontend from showing "failed to fetch" due to stale caches,
    while minimizing external calls.
    """
    stock_ticker = stock_ticker.upper().strip()
    out_dir = ensure_dir(Path(cfg.data_dir) / "factors")
    csv_path = out_dir / f"{stock_ticker}_factors.csv"
    meta_path = out_dir / f"{stock_ticker}_factors.meta.json"

    df_price = stock_price_df.copy()
    df_price["date"] = _ensure_datetime_date(df_price["date"])
    df_price = df_price.sort_values("date").reset_index(drop=True)
    if df_price.empty:
        raise ValueError(f"No price data provided for {stock_ticker}")

    price_end = df_price["date"].max()

    if not csv_path.exists():
        # Bootstrap (may query full history; only happens once)
        return write_factors_for_stock(stock_ticker=stock_ticker, stock_price_df=df_price, cfg=cfg)

    try:
        old = pd.read_csv(csv_path)
        if old.empty:
            # Treat empty as missing and rebuild
            return write_factors_for_stock(stock_ticker=stock_ticker, stock_price_df=df_price, cfg=cfg)
        old["date"] = _ensure_datetime_date(old["date"])
        old = old.sort_values("date").reset_index(drop=True)
    except Exception:
        # Corrupt file -> rebuild
        return write_factors_for_stock(stock_ticker=stock_ticker, stock_price_df=df_price, cfg=cfg)

    old_end = old["date"].max()
    if old_end is not None and old_end >= price_end:
        # Already up to date
        return csv_path, meta_path

    # Build ONLY the new slice (from last cached date through latest price date).
    # We set buffer_days=0 to honor the "only query from the previous cache end date" requirement.
    df_price_new = df_price[df_price["date"] >= old_end].copy()
    new, meta = build_external_factors_for_stock(
        stock_ticker=stock_ticker,
        stock_price_df=df_price_new,
        cfg=cfg,
        buffer_days=0,
    )

    # Merge old + new (new overwrites on duplicate dates)
    merged = pd.concat([old[old["date"] < old_end], new], ignore_index=True)
    merged["date"] = _ensure_datetime_date(merged["date"])
    merged = merged.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)

    # Recompute key derived columns across the merged set so boundary days are correct
    # (returns and rolling averages depend on prior days).
    for t in list(dict.fromkeys(MARKET_ETFS + SECTOR_ETFS + COMMODITY_TICKERS + CRYPTO_TICKERS + FX_TICKERS)):
        close_col = f"{t}_close"
        ret_col = f"{t}_ret1d"
        if close_col in merged.columns:
            merged[close_col] = pd.to_numeric(merged[close_col], errors="coerce")
            merged[ret_col] = _safe_pct_change(merged[close_col]).fillna(0.0)
        if t in SECTOR_ETFS and close_col in merged.columns:
            for win in (7, 30):
                col = f"{t}_close_sma{win}"
                merged[col] = merged[close_col].rolling(win, min_periods=1).mean()

    if "news_sent_compound" in merged.columns:
        merged["news_sent_compound"] = pd.to_numeric(merged["news_sent_compound"], errors="coerce")
        merged["news_sent_7d_avg"] = merged["news_sent_compound"].rolling(7, min_periods=1).mean()

    if "ust_10y" in merged.columns and "ust_2y" in merged.columns:
        merged["yc_10y_2y"] = pd.to_numeric(merged["ust_10y"], errors="coerce") - pd.to_numeric(
            merged["ust_2y"], errors="coerce"
        )

    merged.to_csv(csv_path, index=False)
    write_json(
        meta_path,
        {
            "ticker": stock_ticker,
            "rows": int(len(merged)),
            "generated_at_utc": pd.Timestamp.utcnow().isoformat(),
            "date_start": str(merged["date"].min()) if len(merged) else None,
            "date_end": str(merged["date"].max()) if len(merged) else None,
            "columns": {k: asdict(v) for k, v in meta.items()},
            "update_mode": "incremental",
            "updated_from_date": str(old_end),
        },
    )
    return csv_path, meta_path


