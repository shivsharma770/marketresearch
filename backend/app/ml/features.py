from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd


def build_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Input columns required: date, open, high, low, close, volume
    Output: same + engineered features.
    """
    out = df.copy()
    out = out.sort_values("date").reset_index(drop=True)

    out["return_1d"] = out["close"].pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out["hl_range"] = (out["high"] - out["low"]) / out["close"].replace(0, np.nan)
    out["oc_return"] = (out["close"] - out["open"]) / out["open"].replace(0, np.nan)
    out["vol_chg"] = out["volume"].pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)

    for lag in (1, 2, 3, 5, 10, 20):
        out[f"close_lag_{lag}"] = out["close"].shift(lag)
        out[f"return_lag_{lag}"] = out["return_1d"].shift(lag)
        out[f"volume_lag_{lag}"] = out["volume"].shift(lag)

    for win in (5, 10, 20, 60):
        out[f"close_sma_{win}"] = out["close"].rolling(win).mean()
        out[f"close_std_{win}"] = out["close"].rolling(win).std()
        out[f"return_sma_{win}"] = out["return_1d"].rolling(win).mean()

    # calendar features (simple, low leakage)
    dts = pd.to_datetime(out["date"])
    out["dow"] = dts.dt.dayofweek.astype(int)
    out["month"] = dts.dt.month.astype(int)

    return out


def align_and_merge_features(
    ohlcv: pd.DataFrame,
    external: pd.DataFrame,
    sentiment: pd.DataFrame,
) -> pd.DataFrame:
    df = ohlcv.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date

    external2 = external.copy()
    external2["date"] = pd.to_datetime(external2["date"]).dt.date
    sentiment2 = sentiment.copy()
    sentiment2["date"] = pd.to_datetime(sentiment2["date"]).dt.date

    df = df.merge(external2, on="date", how="left")
    df = df.merge(sentiment2, on="date", how="left")

    # Forward-fill external/sentiment features on trading days; fill remaining missing with 0.
    df = df.sort_values("date")
    for c in df.columns:
        if c in {"date", "open", "high", "low", "close", "volume"}:
            continue
        df[c] = df[c].ffill().fillna(0.0)

    df = build_price_features(df)
    return df.reset_index(drop=True)


def make_supervised_dataset(
    feature_df: pd.DataFrame, horizon_days: list[int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns X (features) and Y (multi-horizon targets).
    Targets are future close prices shifted by -h.
    """
    df = feature_df.copy().sort_values("date").reset_index(drop=True)
    y_cols = []
    for h in horizon_days:
        col = f"target_close_t+{h}"
        df[col] = df["close"].shift(-h)
        y_cols.append(col)

    # Choose feature columns (exclude obvious leakage/targets)
    exclude = {"date"} | set(y_cols)
    X = df.drop(columns=[c for c in exclude if c in df.columns])
    Y = df[y_cols]

    # Remove rows with missing targets (tail) and any missing features from lags (head)
    mask = (~Y.isna().any(axis=1)) & (~X.isna().any(axis=1))
    X = X[mask].reset_index(drop=True)
    Y = Y[mask].reset_index(drop=True)
    return X, Y











