from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

from data.external_factors.utils import atomic_write_df_csv, ensure_dir, is_fresh, retry, utcnow, write_json

logger = logging.getLogger(__name__)

# Centralized yf.Ticker object cache: ensures at most one instance per symbol per run.
# This reduces repeated HTTP calls inside yfinance for the same ticker.
_TICKER_CACHE: dict[str, yf.Ticker] = {}


def _get_ticker(ticker: str) -> yf.Ticker:
    t = ticker.upper().strip()
    if t in _TICKER_CACHE:
        return _TICKER_CACHE[t]
    yt = yf.Ticker(t)
    _TICKER_CACHE[t] = yt
    return yt

def _df_cols_to_dates(df: pd.DataFrame) -> list[date]:
    cols = []
    for c in df.columns:
        try:
            cols.append(pd.to_datetime(c).date())
        except Exception:
            continue
    return cols


def _safe_get(df: pd.DataFrame, key: str) -> pd.Series | None:
    if df is None or df.empty:
        return None
    # yfinance labels vary; match case-insensitively
    idx = [str(i) for i in df.index]
    for i, nm in enumerate(idx):
        if nm.strip().lower() == key.strip().lower():
            s = df.iloc[i]
            s.index = [pd.to_datetime(c).date() for c in s.index]
            return pd.to_numeric(s, errors="coerce")
    return None


def fetch_company_fundamentals_quarterly(
    *,
    ticker: str,
    cache_dir: Path,
    ttl_days: int = 90,
) -> pd.DataFrame:
    """
    Fetches a small set of quarterly fundamentals from yfinance and caches it.
    Calls are intentionally infrequent (TTL ~30d) to avoid rate limits.
    Returns dataframe columns: date, revenue, gross_profit, operating_income, net_income, fcf, cash, debt, eps
    """
    ensure_dir(cache_dir)
    t = ticker.upper().strip()
    out_path = cache_dir / f"{t}.csv"
    if is_fresh(out_path, timedelta(days=ttl_days)):
        try:
            df = pd.read_csv(out_path)
            df["date"] = pd.to_datetime(df["date"]).dt.date
            return df.sort_values("date").reset_index(drop=True)
        except Exception:
            pass

    # Reuse yf.Ticker instance across calls and keep retries around the attribute access,
    # not object creation (object init itself is cheap, properties trigger network).
    yt = _get_ticker(t)

    # Income statement / financials
    income = None
    # Prefer the modern attribute; only fall back if necessary (reduces probing).
    for attr in ("quarterly_income_stmt", "quarterly_financials"):
        try:
            income = retry(
                lambda: getattr(yt, attr),
                tries=3,
                base_delay_s=1.0,
                max_delay_s=10.0,
                name=f"yfinance.{attr}({t})",
            )
            if income is not None and not income.empty:
                break
        except Exception:
            income = None

    cashflow = None
    try:
        cashflow = retry(
            lambda: getattr(yt, "quarterly_cashflow"),
            tries=3,
            base_delay_s=1.0,
            max_delay_s=10.0,
            name=f"yfinance.quarterly_cashflow({t})",
        )
    except Exception:
        cashflow = None

    balance = None
    try:
        balance = retry(
            lambda: getattr(yt, "quarterly_balance_sheet"),
            tries=3,
            base_delay_s=1.0,
            max_delay_s=10.0,
            name=f"yfinance.quarterly_balance_sheet({t})",
        )
    except Exception:
        balance = None

    # Build per-quarter row set
    dates = set()
    for df in (income, cashflow, balance):
        if df is not None and not df.empty:
            dates.update(_df_cols_to_dates(df))
    q_dates = sorted(dates)
    if not q_dates:
        # cache empty
        df_out = pd.DataFrame(
            columns=["date", "revenue", "gross_profit", "operating_income", "net_income", "fcf", "cash", "debt", "eps"]
        )
        atomic_write_df_csv(out_path, df_out)
        return df_out

    def _val(series: pd.Series | None, d: date) -> float | None:
        if series is None:
            return None
        v = series.get(d)
        if pd.isna(v):
            return None
        return float(v)

    rev = _safe_get(income, "Total Revenue")
    gp = _safe_get(income, "Gross Profit")
    op = _safe_get(income, "Operating Income")
    ni = _safe_get(income, "Net Income")
    eps = _safe_get(income, "Basic EPS")
    if eps is None:
        eps = _safe_get(income, "Diluted EPS")

    fcf = None
    if cashflow is not None and not cashflow.empty:
        fcf = _safe_get(cashflow, "Free Cash Flow")
        if fcf is None:
            ocf = _safe_get(cashflow, "Total Cash From Operating Activities")
            if ocf is None:
                ocf = _safe_get(cashflow, "Operating Cash Flow")
            capex = _safe_get(cashflow, "Capital Expenditures")
            if ocf is not None and capex is not None:
                fcf = ocf + capex  # capex often negative

    cash = None
    debt = None
    if balance is not None and not balance.empty:
        cash = _safe_get(balance, "Cash And Cash Equivalents")
        if cash is None:
            cash = _safe_get(balance, "Cash And Short Term Investments")
        debt = _safe_get(balance, "Total Debt")
        if debt is None:
            debt = _safe_get(balance, "Long Term Debt")

    rows = []
    for d in q_dates:
        rows.append(
            {
                "date": d,
                "revenue": _val(rev, d),
                "gross_profit": _val(gp, d),
                "operating_income": _val(op, d),
                "net_income": _val(ni, d),
                "eps": _val(eps, d),
                "fcf": _val(fcf, d),
                "cash": _val(cash, d),
                "debt": _val(debt, d),
            }
        )

    df_out = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    atomic_write_df_csv(out_path, df_out)
    write_json(
        cache_dir / f"{t}.meta.json",
        {"provider": "yfinance_fundamentals", "ticker": t, "fetched_at_utc": utcnow().isoformat(), "rows": int(len(df_out))},
    )
    return df_out


def fetch_earnings_dates(
    *,
    ticker: str,
    cache_dir: Path,
    ttl_days: int = 90,
    limit: int = 16,
) -> pd.DataFrame:
    """
    Cached earnings dates (past + upcoming). Returns df with column: date, earnings_day=1.
    """
    ensure_dir(cache_dir)
    t = ticker.upper().strip()
    out_path = cache_dir / f"{t}.earnings.csv"
    cached_df = None
    if out_path.exists():
        try:
            cached_df = pd.read_csv(out_path)
            cached_df["date"] = pd.to_datetime(cached_df["date"]).dt.date
            cached_df = cached_df.sort_values("date").reset_index(drop=True)
        except Exception:
            cached_df = None

    # If we have cached earnings dates, avoid re-fetching unless we're near the last known earnings date.
    # This greatly reduces calls while preserving usefulness around earnings windows.
    if cached_df is not None and not cached_df.empty:
        last_known = cached_df["date"].max()
        days_from_last = abs((date.today() - last_known).days)
        if days_from_last > 14:
            return cached_df

    if is_fresh(out_path, timedelta(days=ttl_days)) and cached_df is not None:
        return cached_df

    def _do():
        yt = _get_ticker(t)
        try:
            ed = yt.get_earnings_dates(limit=limit)
        except Exception:
            ed = None
        return ed

    ed = None
    try:
        ed = retry(_do, tries=3, base_delay_s=1.0, max_delay_s=10.0, name=f"yfinance.earnings({t})")
    except Exception as e:
        logger.warning("Earnings dates fetch failed for %s: %s", t, e)
        if out_path.exists():
            df = pd.read_csv(out_path)
            df["date"] = pd.to_datetime(df["date"]).dt.date
            return df.sort_values("date").reset_index(drop=True)
        return pd.DataFrame(columns=["date", "earnings_day"])

    if ed is None or (hasattr(ed, "empty") and ed.empty):
        df_out = pd.DataFrame(columns=["date", "earnings_day"])
    else:
        # yfinance returns index of datetimes; normalize to date
        idx = pd.to_datetime(getattr(ed, "index", []))
        ds = sorted({d.date() for d in idx})
        df_out = pd.DataFrame({"date": ds, "earnings_day": 1.0})

    atomic_write_df_csv(out_path, df_out)
    write_json(
        cache_dir / f"{t}.earnings.meta.json",
        {"provider": "yfinance_earnings", "ticker": t, "fetched_at_utc": utcnow().isoformat(), "rows": int(len(df_out))},
    )
    return df_out


