from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
from joblib import load
import torch

from app.returns_ml.constants import HORIZONS
from app.returns_ml.features import FeatureConfig, build_ohlc_features, get_feature_columns
from app.returns_ml.model import (
    MLP_Small, MLP_Medium, MLP_Large, LSTM_Model, GRU_Model
)


TORCH_CLASSES = {
    "MLP_Small": MLP_Small,
    "MLP_Medium": MLP_Medium,
    "MLP_Large": MLP_Large,
    "LSTM": LSTM_Model,
    "GRU": GRU_Model,
}


@dataclass(frozen=True)
class OHLCPrediction:
    """Predicted OHLC values for a single horizon."""
    horizon: str
    horizon_days: int
    predicted_open: float
    predicted_high: float
    predicted_low: float
    predicted_close: float
    current_open: float
    current_high: float
    current_low: float
    current_close: float
    # Change from current
    open_change_pct: float
    high_change_pct: float
    low_change_pct: float
    close_change_pct: float
    direction: str  # "up" or "down" based on close
    # Model info
    models_used: Dict[str, str]  # {target: model_name}


@dataclass(frozen=True)
class OHLCPredictionResponse:
    """Full prediction response for a ticker."""
    ticker: str
    as_of_date: date
    predictions: Dict[str, OHLCPrediction]


def _load_model(model_path: Path) -> Dict[str, Any]:
    """Load a saved model."""
    return load(model_path)


def _predict_single_target(
    model_data: Dict[str, Any],
    X_scaled: np.ndarray,
    device: torch.device,
) -> float:
    """Make prediction for a single target."""
    model_type = model_data["model_type"]
    model_name = model_data["model_name"]
    
    if model_type == "baseline":
        # Baseline predicts no change - this is handled by caller
        return None
    
    if model_type == "sklearn":
        model = model_data["model_obj"]
        pred = model.predict(X_scaled)
        return float(pred[0])
    
    if model_type == "torch":
        model_class = TORCH_CLASSES.get(model_name)
        if not model_class:
            return None
        
        input_size = model_data["input_size"]
        model = model_class(input_size, 1).to(device)
        model.load_state_dict(model_data["model_state"])
        model.eval()
        
        with torch.no_grad():
            X_t = torch.tensor(X_scaled, dtype=torch.float32).to(device)
            is_seq = model_data.get("model_config", {}).get("is_seq", False)
            if is_seq:
                X_t = X_t.unsqueeze(1)
            pred = model(X_t).cpu().numpy().flatten()
        return float(pred[0])
    
    return None


def predict_ohlc_for_ticker(
    *,
    ticker: str,
    df: pd.DataFrame,
    models_dir: Path,
) -> OHLCPredictionResponse:
    """
    Generate OHLC predictions for all horizons using trained models.
    
    Args:
        ticker: Stock ticker symbol
        df: DataFrame with OHLCV data (and optionally external factors)
        models_dir: Directory containing saved models for this ticker
    
    Returns:
        OHLCPredictionResponse with predictions for each horizon
    """
    if df.empty:
        raise ValueError(f"No data for {ticker}.")
    
    # Build features for the entire dataset
    work = build_ohlc_features(df.copy(), cfg=FeatureConfig())
    
    # Get the last row (most recent data point)
    last_row = work.sort_values("date").iloc[[-1]]
    as_of_date = pd.to_datetime(last_row["date"].iloc[0]).date()
    
    # Current OHLC values
    current_open = float(last_row["current_open"].iloc[0])
    current_high = float(last_row["current_high"].iloc[0])
    current_low = float(last_row["current_low"].iloc[0])
    current_close = float(last_row["current_close"].iloc[0])
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    predictions = {}
    
    for horizon_key, horizon_days in HORIZONS.items():
        # Load models for each OHLC target
        target_predictions = {}
        models_used = {}
        
        targets = {
            "y_open": current_open,
            "y_high": current_high,
            "y_low": current_low,
            "y_close": current_close,
        }
        
        for target_name, current_val in targets.items():
            model_path = models_dir / f"model_{horizon_key}_{target_name}.joblib"
            
            if not model_path.exists():
                # No model - use baseline (predict current value)
                target_predictions[target_name] = current_val
                models_used[target_name] = "Baseline"
                continue
            
            model_data = _load_model(model_path)
            
            # Get feature columns and scale
            feature_cols = model_data["feature_columns"]
            scaler = model_data["scaler"]
            
            # Extract features for last row
            X = last_row[feature_cols].copy()
            # Match training-time handling: allow sparse factors by filling missing
            # feature values with a safe sentinel (0.0). This avoids scaler/model
            # failures when some factors are unavailable for a ticker.
            X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
            X_scaled = scaler.transform(X.values)
            
            # Predict
            pred = _predict_single_target(model_data, X_scaled, device)
            
            if pred is None:
                # Fallback to baseline
                target_predictions[target_name] = current_val
                models_used[target_name] = "Baseline"
            else:
                target_predictions[target_name] = pred
                models_used[target_name] = model_data["model_name"]
        
        # Extract predicted values
        pred_open = target_predictions["y_open"]
        pred_high = target_predictions["y_high"]
        pred_low = target_predictions["y_low"]
        pred_close = target_predictions["y_close"]
        
        # Calculate changes
        def pct_change(pred, curr):
            if curr == 0:
                return 0.0
            return ((pred - curr) / curr) * 100
        
        predictions[horizon_key] = OHLCPrediction(
            horizon=horizon_key,
            horizon_days=horizon_days,
            predicted_open=pred_open,
            predicted_high=pred_high,
            predicted_low=pred_low,
            predicted_close=pred_close,
            current_open=current_open,
            current_high=current_high,
            current_low=current_low,
            current_close=current_close,
            open_change_pct=pct_change(pred_open, current_open),
            high_change_pct=pct_change(pred_high, current_high),
            low_change_pct=pct_change(pred_low, current_low),
            close_change_pct=pct_change(pred_close, current_close),
            direction="up" if pred_close >= current_close else "down",
            models_used=models_used,
        )
    
    return OHLCPredictionResponse(
        ticker=ticker.upper(),
        as_of_date=as_of_date,
        predictions=predictions,
    )


# Legacy function for backward compatibility
def predict_returns_for_ticker(
    *,
    ticker: str,
    df: pd.DataFrame,
    models_dir: Path,
):
    """Legacy wrapper - redirects to OHLC prediction."""
    return predict_ohlc_for_ticker(ticker=ticker, df=df, models_dir=models_dir)
