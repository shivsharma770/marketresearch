from __future__ import annotations

import argparse

from app.core.config import get_settings
from data.yahoo_data_loader import ensure_cached_yahoo_ohlcv
from app.ml.predict import predict_for_ticker
from app.ml.train import train_for_ticker
from app.services.data_cache import ensure_data_dirs, load_cached_ohlcv


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Stock prediction CLI")
    parser.add_argument("ticker", type=str, help="Ticker (must be in ALLOWED_TICKERS)")
    parser.add_argument("--refresh", action="store_true", help="Ingest 5y daily data from Yahoo (cached, 24h TTL)")
    parser.add_argument("--train", action="store_true", help="Train model from cached data")
    parser.add_argument("--predict", action="store_true", help="Predict from cached data + trained model")
    args = parser.parse_args()

    ticker = args.ticker.upper().strip()
    if ticker not in set(settings.allowed_ticker_list()):
        raise SystemExit(f"Ticker not allowed: {ticker}. Update ALLOWED_TICKERS in .env")

    paths = ensure_data_dirs(settings.data_dir)

    if args.refresh:
        res = ensure_cached_yahoo_ohlcv(
            tickers=[ticker],
            data_dir=settings.data_dir,
            max_age_hours=24,
            batch_size=10,
            backoff_seconds=10,
        )
        print(res[0])

    df = load_cached_ohlcv(paths.cache_dir, ticker)
    if df is None:
        raise SystemExit("No cached data. Use --refresh first.")

    if args.train:
        res = train_for_ticker(
            ticker=ticker,
            ohlcv=df,
            models_dir=paths.models_dir,
            newsapi_key=settings.newsapi_key,
        )
        print(res)

    if args.predict:
        res = predict_for_ticker(
            ticker=ticker,
            ohlcv=df,
            models_dir=paths.models_dir,
            newsapi_key=settings.newsapi_key,
        )
        print(res)


if __name__ == "__main__":
    main()


