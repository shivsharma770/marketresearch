from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd

from app.returns_ml.constants import HORIZONS


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for feature engineering."""
    ohlc_lags: tuple[int, ...] = (1, 2, 3, 5, 10, 21)  # Lagged OHLC days
    return_windows: tuple[int, ...] = (1, 5, 10, 21, 63)  # Return calculation windows
    vol_windows: tuple[int, ...] = (5, 10, 21, 63)  # Volatility windows
    ma_windows: tuple[int, ...] = (5, 10, 21, 50, 200)  # Moving average windows
    external_lags: tuple[int, ...] = (1, 5)  # Lags for external factors


def _safe_pct_change(s: pd.Series, periods: int = 1) -> pd.Series:
    """Safe percentage change that handles inf values."""
    r = s.pct_change(periods=periods, fill_method=None)
    r = r.replace([np.inf, -np.inf], np.nan)
    return r


def _rolling_std(s: pd.Series, win: int) -> pd.Series:
    return s.rolling(win, min_periods=win).std()


def _rolling_mean(s: pd.Series, win: int) -> pd.Series:
    return s.rolling(win, min_periods=win).mean()


def select_external_factor_columns(df: pd.DataFrame) -> List[str]:
    """
    External factors are everything except core OHLCV, date, and targets.
    """
    exclude_prefixes = ("y_", "target_")
    exclude = {"date", "open", "high", "low", "close", "volume"}
    cols = []
    for c in df.columns:
        if c in exclude:
            continue
        if any(c.startswith(p) for p in exclude_prefixes):
            continue
        cols.append(c)
    return cols


def add_ohlc_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates targets for predicting future OHLC values at each horizon.
    
    Targets:
      - y_open_{horizon}   = open[t + h]
      - y_high_{horizon}   = high[t + h]
      - y_low_{horizon}    = low[t + h]
      - y_close_{horizon}  = close[t + h]
    
    where h is the horizon in trading days.
    """
    out = df.copy().sort_values("date").reset_index(drop=True)
    
    for col in ["open", "high", "low", "close"]:
        if col not in out.columns:
            raise ValueError(f"Expected '{col}' column in dataset.")
        out[col] = pd.to_numeric(out[col], errors="coerce")
    
    for key, h in HORIZONS.items():
        out[f"y_open_{key}"] = out["open"].shift(-h)
        out[f"y_high_{key}"] = out["high"].shift(-h)
        out[f"y_low_{key}"] = out["low"].shift(-h)
        out[f"y_close_{key}"] = out["close"].shift(-h)
    
    return out


def build_ohlc_features(df: pd.DataFrame, cfg: FeatureConfig = FeatureConfig()) -> pd.DataFrame:
    """
    Build features using LAGGED OHLC data + external factors.
    
    Features include:
    - Lagged OHLC values (normalized by current close for scale invariance)
    - Returns at various windows
    - Volatility measures
    - Moving averages and price ratios
    - Volume features
    - Technical indicators
    - External factors (lagged to avoid look-ahead bias)
    """
    out = df.copy().sort_values("date").reset_index(drop=True)
    
    # Convert OHLCV to numeric
    open_p = pd.to_numeric(out["open"], errors="coerce")
    high = pd.to_numeric(out["high"], errors="coerce")
    low = pd.to_numeric(out["low"], errors="coerce")
    close = pd.to_numeric(out["close"], errors="coerce")
    vol = pd.to_numeric(out.get("volume", pd.Series(0, index=out.index)), errors="coerce").fillna(0)
    
    # =========================================================================
    # 1. LAGGED OHLC VALUES (normalized by current close for scale invariance)
    # =========================================================================
    for lag in cfg.ohlc_lags:
        out[f"open_lag_{lag}"] = open_p.shift(lag) / close  # Normalized
        out[f"high_lag_{lag}"] = high.shift(lag) / close
        out[f"low_lag_{lag}"] = low.shift(lag) / close
        out[f"close_lag_{lag}"] = close.shift(lag) / close
        out[f"volume_lag_{lag}"] = vol.shift(lag) / (vol.rolling(21).mean() + 1)  # Relative volume
    
    # =========================================================================
    # 2. RETURNS AT VARIOUS WINDOWS
    # =========================================================================
    for win in cfg.return_windows:
        out[f"return_{win}d"] = _safe_pct_change(close, periods=win)
        out[f"log_return_{win}d"] = np.log(close / close.shift(win))
    
    # =========================================================================
    # 3. VOLATILITY MEASURES
    # =========================================================================
    daily_return = _safe_pct_change(close)
    for win in cfg.vol_windows:
        out[f"volatility_{win}d"] = _rolling_std(daily_return, win)
        out[f"high_low_range_{win}d"] = ((high - low) / close).rolling(win).mean()
    
    # =========================================================================
    # 4. MOVING AVERAGES AND PRICE RATIOS
    # =========================================================================
    for win in cfg.ma_windows:
        sma = _rolling_mean(close, win)
        out[f"sma_{win}"] = sma / close  # Normalized
        out[f"close_to_sma_{win}"] = close / sma
        
        # EMA
        ema = close.ewm(span=win, adjust=False).mean()
        out[f"ema_{win}"] = ema / close
        out[f"close_to_ema_{win}"] = close / ema
    
    # =========================================================================
    # 5. PRICE ACTION / CANDLESTICK FEATURES
    # =========================================================================
    out["intraday_range"] = (high - low) / close
    out["intraday_return"] = (close - open_p) / open_p
    out["upper_shadow"] = (high - np.maximum(open_p, close)) / (high - low + 1e-8)
    out["lower_shadow"] = (np.minimum(open_p, close) - low) / (high - low + 1e-8)
    out["body_ratio"] = np.abs(close - open_p) / (high - low + 1e-8)
    out["gap"] = (open_p - close.shift(1)) / close.shift(1)  # Overnight gap
    
    # =========================================================================
    # 6. SUPPORT/RESISTANCE LEVELS
    # =========================================================================
    for win in (5, 10, 21, 63):
        out[f"high_{win}d_max"] = high.rolling(win).max() / close
        out[f"low_{win}d_min"] = low.rolling(win).min() / close
        out[f"close_position_{win}d"] = (close - low.rolling(win).min()) / (high.rolling(win).max() - low.rolling(win).min() + 1e-8)
    
    # =========================================================================
    # 7. VOLUME FEATURES
    # =========================================================================
    out["log_volume"] = np.log(vol.clip(lower=1))
    out["volume_change"] = _safe_pct_change(vol)
    for win in (5, 10, 21):
        vol_sma = _rolling_mean(vol, win)
        out[f"volume_ratio_{win}d"] = vol / (vol_sma + 1)
    
    # =========================================================================
    # 8. MOMENTUM INDICATORS
    # =========================================================================
    # RSI-like
    delta = close.diff()
    gain = delta.where(delta > 0, 0)
    loss = (-delta).where(delta < 0, 0)
    for win in (14, 21):
        avg_gain = gain.rolling(win).mean()
        avg_loss = loss.rolling(win).mean()
        rs = avg_gain / (avg_loss + 1e-8)
        out[f"rsi_{win}"] = 100 - (100 / (1 + rs))
    
    # MACD-like
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = (ema_12 - ema_26) / close
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_histogram"] = out["macd"] - out["macd_signal"]
    
    # =========================================================================
    # 9. EXTERNAL FACTORS (LAGGED)
    # =========================================================================
    ext_cols = select_external_factor_columns(out)
    for c in ext_cols:
        if c in out.columns:
            s = pd.to_numeric(out[c], errors="coerce")
            for lag in cfg.external_lags:
                out[f"{c}_lag_{lag}"] = s.shift(lag)
    
    # =========================================================================
    # 10. CALENDAR FEATURES
    # =========================================================================
    dts = pd.to_datetime(out["date"])
    out["day_of_week"] = dts.dt.dayofweek.astype(int)
    out["month"] = dts.dt.month.astype(int)
    out["day_of_month"] = dts.dt.day.astype(int)
    out["quarter"] = dts.dt.quarter.astype(int)
    
    # Current OHLC values (will be used as baseline for prediction)
    out["current_open"] = open_p
    out["current_high"] = high
    out["current_low"] = low
    out["current_close"] = close
    
    return out


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """
    Get all feature columns (exclude date, targets, and current OHLC baseline).
    """
    exclude_prefixes = ("y_", "target_", "current_")
    exclude = {"date", "open", "high", "low", "close", "volume"}
    
    cols = []
    for c in df.columns:
        if c in exclude:
            continue
        if any(c.startswith(p) for p in exclude_prefixes):
            continue
        cols.append(c)
    return cols


def make_ohlc_supervised(
    df: pd.DataFrame,
    *,
    horizon_key: str,
    feature_cols: List[str] | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Produce X (features) and Y (OHLC targets) for a single horizon.
    
    Returns:
        X: DataFrame of features
        Y: DataFrame with columns [y_open, y_high, y_low, y_close]
    """
    if horizon_key not in HORIZONS:
        raise ValueError(f"Unknown horizon: {horizon_key}")
    
    target_cols = [f"y_{col}_{horizon_key}" for col in ["open", "high", "low", "close"]]
    for tc in target_cols:
        if tc not in df.columns:
            raise ValueError(f"Missing target column: {tc}")
    
    if feature_cols is None:
        feature_cols = get_feature_columns(df)
    
    X = df[feature_cols].copy()
    Y = df[target_cols].copy()
    Y.columns = ["y_open", "y_high", "y_low", "y_close"]  # Standardize names
    
    # IMPORTANT:
    # We only require targets to exist. Features can be sparse (e.g., sentiment/wiki),
    # and dropping rows on "any NaN feature" can collapse a 10y dataset to only a
    # handful of recent rows. We fill missing feature values with 0 as an explicit
    # "unknown/unavailable" sentinel (no look-ahead).
    mask_y = ~Y.isna().any(axis=1)

    X = X.fillna(0.0)
    X = X.replace([np.inf, -np.inf], 0.0)

    return X.loc[mask_y].reset_index(drop=True), Y.loc[mask_y].reset_index(drop=True)


# Legacy functions for backward compatibility
def add_log_return_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Legacy: Creates log return targets."""
    out = df.copy().sort_values("date").reset_index(drop=True)
    if "close" not in out.columns:
        raise ValueError("Expected 'close' column in dataset.")
    close = pd.to_numeric(out["close"], errors="coerce")
    for key, h in HORIZONS.items():
        fut = close.shift(-h)
        out[f"y_ret_{key}"] = np.log(fut / close)
    return out


def build_features(df: pd.DataFrame, cfg: FeatureConfig = FeatureConfig()) -> pd.DataFrame:
    """Legacy: Build features (redirects to new OHLC features)."""
    return build_ohlc_features(df, cfg)


def build_price_only_features(df: pd.DataFrame, cfg: FeatureConfig = FeatureConfig()) -> pd.DataFrame:
    """Legacy: Build price-only features."""
    return build_ohlc_features(df, cfg)


def make_supervised(
    df: pd.DataFrame,
    *,
    horizon_key: str,
    feature_cols: List[str] | None = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Legacy: For backward compatibility, returns X and y_close only."""
    X, Y = make_ohlc_supervised(df, horizon_key=horizon_key, feature_cols=feature_cols)
    return X, Y["y_close"]
