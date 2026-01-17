from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from data.external_factors.config import ExternalFactorConfig, STOCKS_DEFAULT
from data.external_factors.pipeline import write_factors_for_stock


def _load_stock_price_csv(data_dir: str, ticker: str) -> pd.DataFrame:
    p = Path(data_dir) / "cache" / f"{ticker.upper()}.csv"
    if not p.exists():
        raise FileNotFoundError(
            f"Missing price cache for {ticker}: {p}. Run the Yahoo refresh endpoint first."
        )
    df = pd.read_csv(p)
    return df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    ap = argparse.ArgumentParser(description="Build external factor CSVs aligned to existing daily price data.")
    ap.add_argument("--data-dir", default="data", help="Base data directory (default: data/)")
    ap.add_argument("--tickers", default=",".join(STOCKS_DEFAULT), help="Comma-separated tickers")
    ap.add_argument("--include-peers", action="store_true", help="Include peer stock return/correlation features")
    args = ap.parse_args()

    cfg = ExternalFactorConfig(data_dir=args.data_dir, include_peers=bool(args.include_peers))
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]

    for t in tickers:
        price = _load_stock_price_csv(cfg.data_dir, t)
        csv_path, meta_path = write_factors_for_stock(stock_ticker=t, stock_price_df=price, cfg=cfg)
        print(f"{t}: wrote {csv_path} and {meta_path}")


if __name__ == "__main__":
    main()


