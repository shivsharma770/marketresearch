from __future__ import annotations

import argparse
from pathlib import Path

from app.core.config import get_settings
from app.returns_ml.data import load_price_only_dataset, load_merged_dataset
from app.returns_ml.model import train_all_horizons


def main() -> None:
    settings = get_settings()
    ap = argparse.ArgumentParser(description="Train OHLC prediction models for a ticker.")
    ap.add_argument("ticker", type=str, help="Ticker (must be in ALLOWED_TICKERS)")
    ap.add_argument("--data-dir", default=settings.data_dir, help="Base data directory (default from .env)")
    ap.add_argument("--with-factors", action="store_true", help="Include external factors (default: price-only)")
    args = ap.parse_args()

    ticker = args.ticker.upper().strip()
    if ticker not in set(settings.allowed_ticker_list()):
        raise SystemExit(f"Ticker not allowed: {ticker}")

    # Load price data (optionally with external factors)
    if args.with_factors:
        print(f"Loading {ticker} with external factors...")
        df = load_merged_dataset(data_dir=args.data_dir, ticker=ticker)
    else:
        print(f"Loading {ticker} price data only (OHLCV)...")
        df = load_price_only_dataset(data_dir=args.data_dir, ticker=ticker)
    
    print(f"Loaded {len(df)} rows of data for {ticker}")
    
    # Train OHLC prediction models
    out_dir = Path(args.data_dir) / "models_ohlc" / ticker
    
    print(f"\n{'='*60}")
    print(f"Training OHLC prediction models for {ticker}")
    print(f"Output directory: {out_dir}")
    print(f"{'='*60}")
    
    train_all_horizons(df=df, out_dir=out_dir)
    
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Saved models to: {out_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
