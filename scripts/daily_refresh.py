from __future__ import annotations

"""
Nightly data refresh script (Windows Task Scheduler friendly).

Goal:
- Update Yahoo OHLCV caches incrementally (only from last cached date forward).
- Update per-ticker external factor files incrementally (only new dates).
- NO retraining. Predictions will automatically use the newest cached row.

Run from repo root with the backend venv python:
  C:/Users/<you>/.venvs/marketresearchproj-backend/Scripts/python.exe scripts/daily_refresh.py
"""

import argparse
import sys
import time
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

import pandas as pd


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _ensure_backend_on_path() -> None:
    root = _repo_root()
    backend_dir = root / "backend"
    # Ensure both repo root (for `data.*`) and backend dir (for `app.*`) are importable.
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))


def _last_trading_day(d: date | None = None) -> date:
    """
    Approximate last trading day (Mon-Fri). Does not account for market holidays.
    Good enough for "after market close" refresh; worst case we fetch and get 0 new rows.
    """
    if d is None:
        d = date.today()
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def _cached_end_date(path: Path) -> date | None:
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        if df.empty or "date" not in df.columns:
            return None
        return pd.to_datetime(df["date"]).dt.date.max()
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Nightly cache refresh (OHLCV + external factors).")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--sleep-seconds", type=int, default=60, help="Base sleep between retries (multiplied by attempt).")
    parser.add_argument("--batch-size", type=int, default=3, help="Yahoo multi-ticker batch size (smaller = safer).")
    parser.add_argument("--backoff-seconds", type=int, default=15, help="Polite sleep between Yahoo batches.")
    args = parser.parse_args()

    _ensure_backend_on_path()

    from app.core.config import get_settings
    from data.yahoo_data_loader import ensure_cached_yahoo_ohlcv
    from data.external_factors.config import ExternalFactorConfig
    from data.external_factors.pipeline import update_factors_for_stock

    data_dir = Path(args.data_dir)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"daily_refresh_{date.today().isoformat()}.log"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line)
        log_path.write_text(log_path.read_text(encoding="utf-8") + line + "\n" if log_path.exists() else line + "\n", encoding="utf-8")

    settings = get_settings()
    tickers = settings.allowed_ticker_list()
    ltd = _last_trading_day()
    log(f"Last trading day (approx): {ltd}")
    log(f"Tickers: {tickers}")

    # ---------------------------------------------------------------------
    # 1) Yahoo OHLCV incremental refresh
    # ---------------------------------------------------------------------
    cache_dir = data_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def compute_price_need() -> list[str]:
        need: list[str] = []
        for t in tickers:
            end = _cached_end_date(cache_dir / f"{t}.csv")
            if end is None or end < ltd:
                need.append(t)
        return need

    for attempt in range(1, max(1, args.max_retries) + 1):
        need = compute_price_need()
        if not need:
            log("Prices: up to date (no Yahoo OHLCV calls needed).")
            break

        log(f"Prices: refresh attempt {attempt} (need={need})")
        results = ensure_cached_yahoo_ohlcv(
            tickers=need,
            data_dir=str(data_dir),
            max_age_hours=0,  # force freshness logic to consider end-date, not TTL
            batch_size=max(1, int(args.batch_size)),
            backoff_seconds=max(0, int(args.backoff_seconds)),
        )
        for r in results:
            log("Prices: " + str(asdict(r)))

        # If still behind, back off longer each attempt to avoid rate limits.
        need_after = compute_price_need()
        if not need_after:
            log("Prices: all caught up.")
            break
        sleep_s = int(args.sleep_seconds) * attempt
        log(f"Prices: still behind for {need_after}. Sleeping {sleep_s}s before retry.")
        time.sleep(sleep_s)

    # ---------------------------------------------------------------------
    # 2) External factors incremental refresh
    # ---------------------------------------------------------------------
    cfg = ExternalFactorConfig(data_dir=str(data_dir))
    factors_dir = data_dir / "factors"
    factors_dir.mkdir(parents=True, exist_ok=True)

    def factors_end(t: str) -> date | None:
        meta_p = factors_dir / f"{t}_factors.meta.json"
        if not meta_p.exists():
            # fall back to reading csv
            csv_p = factors_dir / f"{t}_factors.csv"
            return _cached_end_date(csv_p)
        try:
            import json
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            v = meta.get("date_end")
            if not v:
                return None
            return pd.to_datetime(v).date()
        except Exception:
            return None

    def compute_factors_need() -> list[str]:
        need: list[str] = []
        for t in tickers:
            price_end = _cached_end_date(cache_dir / f"{t}.csv")
            if price_end is None:
                continue
            f_end = factors_end(t)
            if f_end is None or f_end < price_end:
                need.append(t)
        return need

    for attempt in range(1, max(1, args.max_retries) + 1):
        need = compute_factors_need()
        if not need:
            log("Factors: up to date.")
            break

        log(f"Factors: refresh attempt {attempt} (need={need})")
        for t in need:
            try:
                price_csv = cache_dir / f"{t}.csv"
                dfp = pd.read_csv(price_csv)
                csv_path, meta_path = update_factors_for_stock(stock_ticker=t, stock_price_df=dfp, cfg=cfg)
                log(f"Factors: OK {t} -> {csv_path} ({meta_path})")
            except Exception as e:
                log(f"Factors: FAIL {t}: {e}")

        need_after = compute_factors_need()
        if not need_after:
            log("Factors: all caught up.")
            break
        sleep_s = int(args.sleep_seconds) * attempt
        log(f"Factors: still behind for {need_after}. Sleeping {sleep_s}s before retry.")
        time.sleep(sleep_s)

    # Final status
    missing_prices = compute_price_need()
    missing_factors = compute_factors_need()
    if missing_prices:
        log(f"FINAL: prices still behind for {missing_prices}")
    if missing_factors:
        log(f"FINAL: factors still behind for {missing_factors}")

    if missing_prices or missing_factors:
        log("FINAL: not fully up to date (likely rate-limited). Rerun later.")
        return 1

    log("FINAL: all caches up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


