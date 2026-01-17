from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from app.ml.constants import HORIZONS, HORIZON_LABELS
from app.ml.features import align_and_merge_features
from app.ml.factors_loader import load_cached_factors
from app.ml.modeling import load_model, predict_one
from app.ml.registry import model_paths, read_model_meta


@dataclass(frozen=True)
class PredictionResponse:
    ticker: str
    as_of_date: date
    last_close: float
    predictions: dict
    model_meta: dict | None


def predict_for_ticker(
    *,
    ticker: str,
    ohlcv: pd.DataFrame,
    models_dir: Path,
    newsapi_key: str | None,
) -> PredictionResponse:
    if ohlcv.empty:
        raise ValueError(f"No OHLCV data for {ticker}.")

    start = pd.to_datetime(ohlcv["date"]).dt.date.min()
    end = pd.to_datetime(ohlcv["date"]).dt.date.max()
    # IMPORTANT: no network calls in prediction. Read cached factors only.
    external = load_cached_factors(ticker=ticker, data_dir=str(models_dir.parent))
    if external is None:
        external = pd.DataFrame({"date": pd.date_range(start=start, end=end, freq="D").date})
    sentiment = pd.DataFrame({"date": pd.date_range(start=start, end=end, freq="D").date})
    feature_df = align_and_merge_features(ohlcv=ohlcv, external=external, sentiment=sentiment)

    last_row = feature_df.sort_values("date").iloc[[-1]].copy()

    paths = model_paths(models_dir, ticker)
    if not paths.model_path.exists():
        raise FileNotFoundError(
            f"Model for {ticker} not found. Call refresh/train first: POST /tickers/{ticker}/refresh"
        )
    model = load_model(str(paths.model_path))
    raw_preds = predict_one(model, last_row)

    last_close = float(last_row["close"].iloc[0])
    preds_out = {}
    # targets are named target_close_t+{h}
    for key, days in HORIZONS.items():
        col = f"target_close_t+{days}"
        val = float(raw_preds.get(col))
        preds_out[key] = {
            "label": HORIZON_LABELS[key],
            "horizon_trading_days": days,
            "predicted_close": val,
            "direction": "up" if val >= last_close else "down",
            "delta": val - last_close,
            "delta_pct": (val - last_close) / last_close if last_close else 0.0,
        }

    meta = read_model_meta(paths.meta_path)
    return PredictionResponse(
        ticker=ticker.upper(),
        as_of_date=end,
        last_close=last_close,
        predictions=preds_out,
        model_meta=meta,
    )


