from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from app.ml.constants import HORIZONS
from app.ml.features import align_and_merge_features, make_supervised_dataset
from app.ml.factors_loader import load_cached_factors
from app.ml.modeling import fit_multioutput_model, save_model
from app.ml.registry import model_paths, write_model_meta


@dataclass(frozen=True)
class TrainResult:
    ticker: str
    trained_on_last_date: date
    n_rows: int
    model_file: str


def train_for_ticker(
    *,
    ticker: str,
    ohlcv: pd.DataFrame,
    models_dir: Path,
    newsapi_key: str | None,
) -> TrainResult:
    if ohlcv.empty:
        raise ValueError(f"No OHLCV data for {ticker}.")

    start = pd.to_datetime(ohlcv["date"]).dt.date.min()
    end = pd.to_datetime(ohlcv["date"]).dt.date.max()

    # External factors should be precomputed and cached (no network calls in training).
    external = load_cached_factors(ticker=ticker, data_dir=str(models_dir.parent))  # models_dir is data/models
    if external is None:
        # Fall back to empty factors if not present; model still trains on price features.
        external = pd.DataFrame({"date": pd.date_range(start=start, end=end, freq="D").date})

    # Sentiment can be included via external factors pipeline; keep empty here to avoid network calls.
    sentiment = pd.DataFrame({"date": pd.date_range(start=start, end=end, freq="D").date})
    feature_df = align_and_merge_features(ohlcv=ohlcv, external=external, sentiment=sentiment)

    horizon_days = [HORIZONS[k] for k in ["1d", "1w", "1m", "3m", "6m", "1y"]]
    X, Y = make_supervised_dataset(feature_df, horizon_days=horizon_days)
    if len(X) < 250:
        raise ValueError(
            f"Not enough rows to train a stable model for {ticker} (got {len(X)})."
        )

    model = fit_multioutput_model(X, Y)

    paths = model_paths(models_dir, ticker)
    save_model(str(paths.model_path), model)
    write_model_meta(
        paths.meta_path,
        ticker=ticker,
        trained_on_last_date=end,
        n_rows=len(X),
    )

    return TrainResult(
        ticker=ticker.upper(),
        trained_on_last_date=end,
        n_rows=len(X),
        model_file=str(paths.model_path),
    )


