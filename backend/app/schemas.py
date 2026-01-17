from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"


class TickersResponse(BaseModel):
    tickers: List[str]


class OHLCVPoint(BaseModel):
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: float


class HistoryResponse(BaseModel):
    ticker: str
    points: List[OHLCVPoint]


class TrainResponse(BaseModel):
    ticker: str
    trained_on_last_date: date
    n_rows: int
    model_file: str


class HorizonPrediction(BaseModel):
    label: str
    horizon_trading_days: int
    predicted_close: float
    direction: str = Field(pattern="^(up|down)$")
    delta: float
    delta_pct: float


class PredictionsResponse(BaseModel):
    ticker: str
    as_of_date: date
    last_close: float
    predictions: Dict[str, HorizonPrediction]
    model_meta: Optional[Dict[str, Any]] = None


class YahooIngestRequest(BaseModel):
    tickers: List[str]


class YahooIngestItem(BaseModel):
    ticker: str
    used_cache: bool
    refreshed: bool
    rows: int
    start_date: Optional[str] = None
    end_date: Optional[str] = None


class YahooIngestResponse(BaseModel):
    results: List[YahooIngestItem]


class FactorsIngestRequest(BaseModel):
    tickers: List[str]


class FactorsIngestItem(BaseModel):
    ticker: str
    ok: bool
    factors_csv: Optional[str] = None
    factors_meta: Optional[str] = None
    rows: Optional[int] = None
    error: Optional[str] = None


class FactorsIngestResponse(BaseModel):
    results: List[FactorsIngestItem]


class FullPipelineRequest(BaseModel):
    tickers: List[str]


# ---------------------------------------------------------------------------
# OHLC Prediction Schemas (NEW)
# ---------------------------------------------------------------------------

class OHLCPredictionItem(BaseModel):
    """Predicted OHLC values for a single horizon."""
    horizon: str
    horizon_days: int
    # Predicted values
    predicted_open: float
    predicted_high: float
    predicted_low: float
    predicted_close: float
    # Current values
    current_open: float
    current_high: float
    current_low: float
    current_close: float
    # Changes
    open_change_pct: float
    high_change_pct: float
    low_change_pct: float
    close_change_pct: float
    direction: str  # "up" or "down"
    # Model info
    models_used: Dict[str, str]


class OHLCPredictionsResponse(BaseModel):
    """Full OHLC prediction response for a ticker."""
    ticker: str
    as_of_date: date
    predictions: Dict[str, OHLCPredictionItem]


class OHLCTargetMetrics(BaseModel):
    """Metrics for a single OHLC target."""
    best_model: str
    rmse: float
    r2: str
    mape: str
    directional_accuracy: str


class OHLCHorizonMetrics(BaseModel):
    """Metrics for all OHLC targets at a single horizon."""
    horizon: str
    horizon_days: int
    n_train: int
    n_val: int
    n_test: int
    targets: Dict[str, OHLCTargetMetrics]


class OHLCTrainItem(BaseModel):
    """Per-ticker result from OHLC model training."""
    ticker: str
    ok: bool = False
    output_dir: Optional[str] = None
    summary_json: Optional[str] = None
    metrics: Optional[Dict[str, OHLCHorizonMetrics]] = None
    error: Optional[str] = None


class OHLCTrainRequest(BaseModel):
    """Request body for batch OHLC model training."""
    tickers: List[str]


class OHLCTrainResponse(BaseModel):
    """Response from OHLC model training endpoints."""
    results: List[OHLCTrainItem]


# ---------------------------------------------------------------------------
# Full Pipeline (includes OHLC training now)
# ---------------------------------------------------------------------------

class FullPipelineItem(BaseModel):
    ticker: str
    ok: bool
    price: Optional[YahooIngestItem] = None
    factors: Optional[FactorsIngestItem] = None
    training: Optional[TrainResponse] = None
    ohlc_training: Optional[OHLCTrainItem] = None
    error: Optional[str] = None


class FullPipelineResponse(BaseModel):
    results: List[FullPipelineItem]


# ---------------------------------------------------------------------------
# Legacy Return-prediction schemas (for backward compatibility)
# ---------------------------------------------------------------------------

class ReturnsPredictionItem(BaseModel):
    label: str
    horizon_trading_days: int
    predicted_return: float
    predicted_close: float
    direction: str
    delta_pct: float
    best_model: str


class ReturnsPredictionsResponse(BaseModel):
    ticker: str
    as_of_date: date
    last_close: float
    predictions: Dict[str, ReturnsPredictionItem]


class ReturnsHorizonMetrics(BaseModel):
    """Test-set metrics for one prediction horizon."""
    horizon: str
    best_model: str
    rmse: float
    r2: str
    directional_accuracy: str
    spearman_ic: str
    n_train: int
    n_val: int
    n_test: int


class ReturnsTrainRequest(BaseModel):
    """Request body for batch return-model training."""
    tickers: List[str]
    walk_forward: bool = False


class ReturnsTrainItem(BaseModel):
    """Per-ticker result from return-model training."""
    ticker: str
    ok: bool = False
    output_dir: Optional[str] = None
    summary_json: Optional[str] = None
    metrics: Optional[Dict[str, ReturnsHorizonMetrics]] = None
    error: Optional[str] = None


class ReturnsTrainResponse(BaseModel):
    """Response from return-model training endpoints."""
    results: List[ReturnsTrainItem]
