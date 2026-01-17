from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Any, List

import numpy as np
import pandas as pd
from joblib import dump
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from app.returns_ml.constants import HORIZONS
from app.returns_ml.features import (
    FeatureConfig, 
    add_ohlc_targets, 
    build_ohlc_features, 
    make_ohlc_supervised,
    get_feature_columns,
)
from app.returns_ml.split import time_based_split


# Target columns we predict
OHLC_TARGETS = ["y_open", "y_high", "y_low", "y_close"]


@dataclass(frozen=True)
class Metrics:
    rmse: float
    r2: float
    mape: float  # Mean Absolute Percentage Error
    directional_accuracy: float


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error"""
    mask = y_true != 0
    if not mask.any():
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def _directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray, baseline: np.ndarray) -> float:
    """
    Measures if the predicted direction (up/down from baseline) matches actual direction.
    """
    true_dir = np.sign(y_true - baseline)
    pred_dir = np.sign(y_pred - baseline)
    return float(np.mean(true_dir == pred_dir))


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, baseline: np.ndarray = None) -> Metrics:
    if baseline is None:
        baseline = np.zeros_like(y_true)
    return Metrics(
        rmse=_rmse(y_true, y_pred),
        r2=_r2(y_true, y_pred),
        mape=_mape(y_true, y_pred),
        directional_accuracy=_directional_accuracy(y_true, y_pred, baseline),
    )


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Neural Network Architectures
# ---------------------------------------------------------------------------

class MLP_Small(nn.Module):
    def __init__(self, input_size, output_size=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_size)
        )
    def forward(self, x):
        return self.net(x)


class MLP_Medium(nn.Module):
    def __init__(self, input_size, output_size=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_size)
        )
    def forward(self, x):
        return self.net(x)


class MLP_Large(nn.Module):
    def __init__(self, input_size, output_size=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, output_size)
        )
    def forward(self, x):
        return self.net(x)


class LSTM_Model(nn.Module):
    def __init__(self, input_size, output_size=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, 64, 2, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_size)
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class GRU_Model(nn.Module):
    def __init__(self, input_size, output_size=1):
        super().__init__()
        self.gru = nn.GRU(input_size, 64, 2, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_size)
        )
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


# ---------------------------------------------------------------------------
# Model Registry
# ---------------------------------------------------------------------------

# Fast model configs for quick training
MODEL_CONFIGS = {
    "Ridge": {"type": "sklearn", "class": Ridge},
    "RandomForest": {"type": "sklearn", "class": RandomForestRegressor},
    "XGBoost": {"type": "sklearn", "class": XGBRegressor},
    "LightGBM": {"type": "sklearn", "class": LGBMRegressor},
}


def _build_sklearn_model(model_name: str, config: dict) -> Any:
    """Build a scikit-learn compatible model."""
    if config["class"] == "poly":
        return Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("linear", Ridge(alpha=1.0))
        ])
    elif config["class"] == RandomForestRegressor:
        return RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    elif config["class"] == GradientBoostingRegressor:
        return GradientBoostingRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
    elif config["class"] == XGBRegressor:
        return XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=6, random_state=42, n_jobs=-1)
    elif config["class"] == LGBMRegressor:
        return LGBMRegressor(n_estimators=200, learning_rate=0.05, max_depth=6, random_state=42, n_jobs=-1, verbosity=-1)
    elif config["class"] == Ridge:
        return Ridge(alpha=1.0)
    else:
        return config["class"]()


def _train_sklearn_model(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> Any:
    """Train a scikit-learn model."""
    model.fit(X_train, y_train)
    return model


def _train_torch_model(
    model_name: str,
    config: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    input_size: int,
    output_size: int = 1,
    max_epochs: int = 150,
    patience: int = 15,
) -> Tuple[nn.Module, float]:
    """Train a PyTorch model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_class = config["class"]
    is_seq = config.get("is_seq", False)
    
    model = model_class(input_size, output_size).to(device)
    
    X_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_t = torch.tensor(y_train, dtype=torch.float32).to(device)
    if y_t.ndim == 1:
        y_t = y_t.view(-1, 1)
    
    X_v = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_v = torch.tensor(y_val, dtype=torch.float32).to(device)
    if y_v.ndim == 1:
        y_v = y_v.view(-1, 1)
    
    if is_seq:
        X_t = X_t.unsqueeze(1)
        X_v = X_v.unsqueeze(1)
    
    train_ds = TensorDataset(X_t, y_t)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    best_val_loss = float('inf')
    best_state = None
    trigger = 0
    
    for epoch in range(max_epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        model.eval()
        with torch.no_grad():
            v_pred = model(X_v)
            v_loss = criterion(v_pred, y_v).item()
        
        scheduler.step(v_loss)
        
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            trigger = 0
        else:
            trigger += 1
            if trigger >= patience:
                break
    
    if best_state:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    
    return model, best_val_loss


def train_single_target(
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    baseline_test: np.ndarray,
    target_name: str,
) -> Dict[str, Any]:
    """
    Train all models for a SINGLE target (e.g., y_close) and return the best one.
    """
    input_size = X_train.shape[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    results = []
    
    print(f"      Target: {target_name}")
    
    for model_name, config in MODEL_CONFIGS.items():
        try:
            if config["type"] == "sklearn":
                model = _build_sklearn_model(model_name, config)
                model = _train_sklearn_model(model, X_train, y_train)
                yhat = model.predict(X_test)
            else:
                model, _ = _train_torch_model(
                    model_name, config, X_train, y_train, X_val, y_val, input_size, output_size=1
                )
                model.eval()
                with torch.no_grad():
                    X_t = torch.tensor(X_test, dtype=torch.float32).to(device)
                    if config.get("is_seq", False):
                        X_t = X_t.unsqueeze(1)
                    yhat = model(X_t).cpu().numpy().flatten()
            
            metrics = evaluate(y_test, yhat, baseline_test)
            
            results.append({
                "name": model_name,
                "model": model,
                "config": config,
                "metrics": metrics,
            })
            
        except Exception as e:
            print(f"        {model_name}: FAILED ({e})")
    
    # Add baseline model (predict current value = no change)
    baseline_metrics = evaluate(y_test, baseline_test, baseline_test)
    results.append({
        "name": "Baseline",
        "model": None,
        "config": {"type": "baseline"},
        "metrics": baseline_metrics,
    })
    
    # Select best by R²
    best = max(results, key=lambda x: x["metrics"].r2)
    print(f"        Best: {best['name']} (R²={best['metrics'].r2*100:.2f}%, MAPE={best['metrics'].mape:.2f}%)")
    
    return {
        "best": best,
        "all_results": results,
    }


def train_one_horizon(
    *,
    df: pd.DataFrame,
    horizon_key: str,
    out_dir: Path,
    feature_cfg: FeatureConfig = FeatureConfig(),
) -> dict:
    """
    Train models for ALL 4 OHLC targets at a single horizon.
    Each target gets its own best model.
    """
    if horizon_key not in HORIZONS:
        raise ValueError(f"Unknown horizon: {horizon_key}")
    
    print(f"\n  === Horizon: {horizon_key} ({HORIZONS[horizon_key]} trading days) ===")
    
    # 1. Add targets and build features
    work = add_ohlc_targets(df)
    work = build_ohlc_features(work, cfg=feature_cfg)
    
    # 2. Get features and targets
    feature_cols = get_feature_columns(work)
    X, Y = make_ohlc_supervised(work, horizon_key=horizon_key, feature_cols=feature_cols)
    
    if len(X) < 100:
        print(f"    [Skipping] Not enough data: {len(X)} rows")
        return {"error": "not enough data", "horizon": horizon_key}
    
    # 3. Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.values)
    
    # 4. Time-based split: 85% train (with 15% of that for validation), 15% test
    split = time_based_split(len(X_scaled), train_frac=0.85)
    
    X_train = X_scaled[split.train_idx]
    X_val = X_scaled[split.val_idx]
    X_test = X_scaled[split.test_idx]
    
    # Get current OHLC values for baseline comparison
    current_cols = ["current_open", "current_high", "current_low", "current_close"]
    current_ohlc = work[current_cols].iloc[:len(X)].loc[X.index].reset_index(drop=True)
    
    # 5. Train models for each OHLC target
    horizon_results = {}
    saved_models = {}
    
    target_to_current = {
        "y_open": "current_open",
        "y_high": "current_high", 
        "y_low": "current_low",
        "y_close": "current_close",
    }
    
    for target_name in OHLC_TARGETS:
        y = Y[target_name].values
        y_train = y[split.train_idx]
        y_val = y[split.val_idx]
        y_test = y[split.test_idx]
        
        # Baseline is current value (predicting no change)
        current_col = target_to_current[target_name]
        baseline_test = current_ohlc[current_col].iloc[split.test_idx].values
        
        result = train_single_target(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            baseline_test=baseline_test,
            target_name=target_name,
        )
        
        best = result["best"]
        horizon_results[target_name] = {
            "best_model": best["name"],
            "metrics": {
                "rmse": best["metrics"].rmse,
                "r2": best["metrics"].r2,
                "mape": best["metrics"].mape,
                "directional_accuracy": best["metrics"].directional_accuracy,
            },
            "all_models_tried": [
                {"name": r["name"], "r2": r["metrics"].r2, "mape": r["metrics"].mape}
                for r in result["all_results"]
            ],
        }
        saved_models[target_name] = best
    
    # 6. Save models
    _ensure_dir(out_dir)
    
    for target_name, best in saved_models.items():
        model_path = out_dir / f"model_{horizon_key}_{target_name}.joblib"
        
        save_dict = {
            "horizon": horizon_key,
            "target": target_name,
            "feature_columns": feature_cols,
            "model_name": best["name"],
            "model_type": best["config"]["type"],
            "scaler": scaler,
            "input_size": X_train.shape[1],
        }
        
        if best["config"]["type"] == "torch":
            save_dict["model_state"] = {k: v.cpu() for k, v in best["model"].state_dict().items()}
            save_dict["model_config"] = {"is_seq": best["config"].get("is_seq", False)}
        elif best["config"]["type"] == "sklearn":
            save_dict["model_obj"] = best["model"]
        elif best["config"]["type"] == "baseline":
            save_dict["model_obj"] = "baseline"
        
        dump(save_dict, model_path)
    
    # 7. Save summary
    out = {
        "horizon": horizon_key,
        "horizon_days": HORIZONS[horizon_key],
        "n_samples": int(len(X)),
        "split": {
            "train": int(len(split.train_idx)),
            "val": int(len(split.val_idx)),
            "test": int(len(split.test_idx)),
        },
        "targets": horizon_results,
    }
    
    _save_json(out_dir / f"metrics_{horizon_key}.json", out)
    return out


def train_all_horizons(
    *,
    df: pd.DataFrame,
    out_dir: Path,
    do_walk_forward: bool = False,
    price_only: bool = True,  # Ignored now, we use all available features
) -> dict:
    """
    Train OHLC prediction models for all horizons.
    """
    results = {}
    for h in HORIZONS.keys():
        results[h] = train_one_horizon(
            df=df,
            horizon_key=h,
            out_dir=out_dir,
        )
    _save_json(out_dir / "summary.json", {"horizons": results})
    return results
