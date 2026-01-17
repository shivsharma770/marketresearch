from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException

from app.core.config import get_settings
from app.ml.predict import predict_for_ticker
from app.ml.train import train_for_ticker
from app.schemas import (
    HealthResponse,
    HistoryResponse,
    PredictionsResponse,
    TickersResponse,
    TrainResponse,
    FactorsIngestItem,
    FactorsIngestRequest,
    FactorsIngestResponse,
    FullPipelineItem,
    FullPipelineRequest,
    FullPipelineResponse,
    OHLCPredictionItem,
    OHLCPredictionsResponse,
    OHLCTargetMetrics,
    OHLCHorizonMetrics,
    OHLCTrainItem,
    OHLCTrainRequest,
    OHLCTrainResponse,
    YahooIngestItem,
    YahooIngestRequest,
    YahooIngestResponse,
)
from data.yahoo_data_loader import ensure_cached_yahoo_ohlcv
from data.external_factors.config import ExternalFactorConfig
from data.external_factors.pipeline import write_factors_for_stock, update_factors_for_stock
from app.returns_ml.data import load_merged_dataset
from app.returns_ml.model import train_all_horizons
from app.returns_ml.predict import predict_ohlc_for_ticker
from app.services.data_cache import (
    ensure_data_dirs,
    load_cached_ohlcv,
    latest_cached_date,
)


router = APIRouter()


def _last_trading_day(d=None):
    """
    Approximate last trading day (Mon-Fri). Does not account for market holidays.
    """
    from datetime import date as _date, timedelta as _timedelta

    if d is None:
        d = _date.today()
    while d.weekday() >= 5:
        d = d - _timedelta(days=1)
    return d


def _assert_allowed_ticker(ticker: str) -> str:
    settings = get_settings()
    t = ticker.upper().strip()
    if t not in set(settings.allowed_ticker_list()):
        raise HTTPException(status_code=400, detail=f"Ticker not allowed: {ticker}")
    return t


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


@router.get("/tickers", response_model=TickersResponse)
def tickers() -> TickersResponse:
    settings = get_settings()
    return TickersResponse(tickers=settings.allowed_ticker_list())


@router.get("/tickers/{ticker}/history", response_model=HistoryResponse)
def history(ticker: str, limit: int = 400) -> HistoryResponse:
    t = _assert_allowed_ticker(ticker)
    settings = get_settings()
    paths = ensure_data_dirs(settings.data_dir)
    df = load_cached_ohlcv(paths.cache_dir, t)
    if df is None or df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No cached data for {t}. Call POST /tickers/{t}/refresh first.",
        )
    df = df.sort_values("date").tail(max(1, min(limit, 5000)))
    points = df.to_dict(orient="records")
    return HistoryResponse(ticker=t, points=points)


@router.post("/tickers/{ticker}/refresh", response_model=TrainResponse)
def refresh(ticker: str) -> TrainResponse:
    """
    Fetches last 10y daily bars from Yahoo Finance (yfinance) IF cache is older than 24h,
    caches locally, then trains model.
    """
    t = _assert_allowed_ticker(ticker)
    settings = get_settings()
    paths = ensure_data_dirs(settings.data_dir)

    try:
        _ = ensure_cached_yahoo_ohlcv(tickers=[t], data_dir=settings.data_dir, max_age_hours=24)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Yahoo ingestion failed: {e}")

    df = load_cached_ohlcv(paths.cache_dir, t)
    if df is None or df.empty:
        raise HTTPException(status_code=404, detail=f"No cached data for {t} after ingestion.")

    try:
        res = train_for_ticker(
            ticker=t,
            ohlcv=df,
            models_dir=paths.models_dir,
            newsapi_key=settings.newsapi_key,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {e}")

    return TrainResponse(
        ticker=res.ticker,
        trained_on_last_date=res.trained_on_last_date,
        n_rows=res.n_rows,
        model_file=res.model_file,
    )


@router.get("/tickers/{ticker}/predictions", response_model=PredictionsResponse)
def predictions(ticker: str) -> PredictionsResponse:
    """
    Returns fixed-horizon predictions from cached data + trained model.
    """
    t = _assert_allowed_ticker(ticker)
    settings = get_settings()
    paths = ensure_data_dirs(settings.data_dir)

    df = load_cached_ohlcv(paths.cache_dir, t)
    if df is None or df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No cached data for {t}. Call POST /tickers/{t}/refresh first.",
        )

    try:
        res = predict_for_ticker(
            ticker=t,
            ohlcv=df,
            models_dir=paths.models_dir,
            newsapi_key=settings.newsapi_key,
        )
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"No trained model for {t}. Call POST /tickers/{t}/refresh first.",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    return PredictionsResponse(
        ticker=res.ticker,
        as_of_date=res.as_of_date,
        last_close=res.last_close,
        predictions=res.predictions,
        model_meta=res.model_meta,
    )


@router.post("/tickers/ingest", response_model=YahooIngestResponse)
def ingest(req: YahooIngestRequest) -> YahooIngestResponse:
    """
    Batch ingestion using yfinance multi-ticker download.
    """
    settings = get_settings()
    allowed = set(settings.allowed_ticker_list())
    tickers = [t.upper().strip() for t in req.tickers if t and t.strip()]
    tickers = [t for t in tickers if t in allowed]
    if not tickers:
        raise HTTPException(status_code=400, detail="No valid tickers provided.")

    try:
        results = ensure_cached_yahoo_ohlcv(
            tickers=tickers,
            data_dir=settings.data_dir,
            max_age_hours=24,
            batch_size=3,
            backoff_seconds=10,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Yahoo ingestion failed: {e}")

    items = [
        YahooIngestItem(
            ticker=r.ticker,
            used_cache=r.used_cache,
            refreshed=r.refreshed,
            rows=r.rows,
            start_date=r.start_date,
            end_date=r.end_date,
        )
        for r in results
    ]
    return YahooIngestResponse(results=items)


@router.post("/tickers/{ticker}/factors/refresh", response_model=FactorsIngestResponse)
def refresh_factors(ticker: str) -> FactorsIngestResponse:
    """
    Builds / updates external factor files for a single ticker.
    """
    t = _assert_allowed_ticker(ticker)
    settings = get_settings()
    paths = ensure_data_dirs(settings.data_dir)
    df = load_cached_ohlcv(paths.cache_dir, t)
    if df is None or df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No cached price data for {t}. Call POST /tickers/{t}/refresh first.",
        )

    try:
        cfg = ExternalFactorConfig(data_dir=settings.data_dir)
        csv_path, meta_path = update_factors_for_stock(stock_ticker=t, stock_price_df=df, cfg=cfg)
        item = FactorsIngestItem(
            ticker=t,
            ok=True,
            factors_csv=str(csv_path),
            factors_meta=str(meta_path),
        )
        return FactorsIngestResponse(results=[item])
    except Exception as e:
        item = FactorsIngestItem(ticker=t, ok=False, error=str(e))
        return FactorsIngestResponse(results=[item])


@router.post("/tickers/factors/ingest", response_model=FactorsIngestResponse)
def ingest_factors(req: FactorsIngestRequest) -> FactorsIngestResponse:
    """
    Batch factors generation for multiple tickers.
    """
    settings = get_settings()
    allowed = set(settings.allowed_ticker_list())
    tickers = [t.upper().strip() for t in req.tickers if t and t.strip()]
    tickers = [t for t in tickers if t in allowed]
    if not tickers:
        raise HTTPException(status_code=400, detail="No valid tickers provided.")

    paths = ensure_data_dirs(settings.data_dir)
    cfg = ExternalFactorConfig(data_dir=settings.data_dir)
    results: list[FactorsIngestItem] = []
    for t in tickers:
        df = load_cached_ohlcv(paths.cache_dir, t)
        if df is None or df.empty:
            results.append(
                FactorsIngestItem(
                    ticker=t,
                    ok=False,
                    error=f"No cached price data. Call POST /tickers/{t}/refresh first.",
                )
            )
            continue
        try:
            csv_path, meta_path = update_factors_for_stock(stock_ticker=t, stock_price_df=df, cfg=cfg)
            results.append(
                FactorsIngestItem(
                    ticker=t,
                    ok=True,
                    factors_csv=str(csv_path),
                    factors_meta=str(meta_path),
                )
            )
        except Exception as e:
            results.append(FactorsIngestItem(ticker=t, ok=False, error=str(e)))

    return FactorsIngestResponse(results=results)


# ---------------------------------------------------------------------------
# OHLC Prediction Endpoints (NEW)
# ---------------------------------------------------------------------------

def _extract_ohlc_metrics(results: dict) -> dict[str, OHLCHorizonMetrics]:
    """Convert train_all_horizons() output into OHLCHorizonMetrics per horizon."""
    out = {}
    for h, data in results.items():
        if "error" in data:
            continue
        
        targets_metrics = {}
        for target_name, target_data in data.get("targets", {}).items():
            tm = target_data.get("metrics", {})
            targets_metrics[target_name] = OHLCTargetMetrics(
                best_model=target_data.get("best_model", "unknown"),
                rmse=tm.get("rmse", 0.0),
                r2=f"{tm.get('r2', 0) * 100:.2f}%",
                mape=f"{tm.get('mape', 0):.2f}%",
                directional_accuracy=f"{tm.get('directional_accuracy', 0) * 100:.2f}%",
            )
        
        sp = data.get("split", {})
        out[h] = OHLCHorizonMetrics(
            horizon=h,
            horizon_days=data.get("horizon_days", 0),
            n_train=sp.get("train", 0),
            n_val=sp.get("val", 0),
            n_test=sp.get("test", 0),
            targets=targets_metrics,
        )
    return out


@router.post("/tickers/{ticker}/ohlc/train", response_model=OHLCTrainResponse)
def ohlc_train_single(ticker: str) -> OHLCTrainResponse:
    """
    Train OHLC prediction models for a single ticker.
    
    Uses:
      - Lagged OHLC values as features
      - External factors (if available) as features
      - Predicts: Open, High, Low, Close for each horizon (1d, 1m, 3m, 1y)
    
    Trains multiple model types and selects the best for each OHLC target.
    """
    t = _assert_allowed_ticker(ticker)
    settings = get_settings()
    
    try:
        df = load_merged_dataset(data_dir=settings.data_dir, ticker=t)
        out_dir = Path(settings.data_dir) / "models_ohlc" / t
        
        print(f"\n{'='*60}")
        print(f"Training OHLC models for {t}")
        print(f"{'='*60}")
        
        results = train_all_horizons(df=df, out_dir=out_dir)
        metrics = _extract_ohlc_metrics(results)
        
        item = OHLCTrainItem(
            ticker=t,
            ok=True,
            output_dir=str(out_dir),
            summary_json=str(out_dir / "summary.json"),
            metrics=metrics,
        )
        return OHLCTrainResponse(results=[item])
    except Exception as e:
        return OHLCTrainResponse(results=[OHLCTrainItem(ticker=t, ok=False, error=str(e))])


@router.post("/tickers/ohlc/train", response_model=OHLCTrainResponse)
def ohlc_train_batch(req: OHLCTrainRequest) -> OHLCTrainResponse:
    """
    Batch train OHLC prediction models for multiple tickers.
    Each ticker is trained INDIVIDUALLY - no data mixing between stocks.
    """
    settings = get_settings()
    allowed = set(settings.allowed_ticker_list())
    tickers = [t.upper().strip() for t in req.tickers if t and t.strip()]
    tickers = [t for t in tickers if t in allowed]
    if not tickers:
        raise HTTPException(status_code=400, detail="No valid tickers provided.")

    out: list[OHLCTrainItem] = []
    for t in tickers:
        try:
            df = load_merged_dataset(data_dir=settings.data_dir, ticker=t)
            out_dir = Path(settings.data_dir) / "models_ohlc" / t
            
            print(f"\n{'='*60}")
            print(f"Training OHLC models for {t}")
            print(f"{'='*60}")
            
            results = train_all_horizons(df=df, out_dir=out_dir)
            metrics = _extract_ohlc_metrics(results)
            
            out.append(OHLCTrainItem(
                ticker=t,
                ok=True,
                output_dir=str(out_dir),
                summary_json=str(out_dir / "summary.json"),
                metrics=metrics,
            ))
        except Exception as e:
            out.append(OHLCTrainItem(ticker=t, ok=False, error=str(e)))
    
    return OHLCTrainResponse(results=out)


@router.get("/tickers/{ticker}/ohlc/predictions", response_model=OHLCPredictionsResponse)
def ohlc_predictions(ticker: str) -> OHLCPredictionsResponse:
    """
    Get OHLC predictions for a ticker using trained models.
    
    Returns predicted Open, High, Low, Close values for each horizon.
    """
    t = _assert_allowed_ticker(ticker)
    settings = get_settings()
    
    try:
        # Best-effort cache refresh (NO retraining):
        # - Update Yahoo OHLCV only if the cached end-date is behind the last trading day
        # - Update external factors only if their cached end-date is behind the price end-date
        paths = ensure_data_dirs(settings.data_dir)
        price_df = load_cached_ohlcv(paths.cache_dir, t)
        last_td = _last_trading_day()

        if price_df is None or price_df.empty:
            # No cache yet -> bootstrap
            ensure_cached_yahoo_ohlcv(
                tickers=[t],
                data_dir=settings.data_dir,
                max_age_hours=0,
                batch_size=20,
                backoff_seconds=10,
            )
            price_df = load_cached_ohlcv(paths.cache_dir, t)
        else:
            try:
                price_end = latest_cached_date(price_df)
            except Exception:
                price_end = None
            if price_end is None or price_end < last_td:
                ensure_cached_yahoo_ohlcv(
                    tickers=[t],
                    data_dir=settings.data_dir,
                    max_age_hours=0,
                    batch_size=20,
                    backoff_seconds=10,
                )
                price_df = load_cached_ohlcv(paths.cache_dir, t)

        if price_df is not None and not price_df.empty:
            try:
                cfg = ExternalFactorConfig(data_dir=settings.data_dir)
                _ = update_factors_for_stock(stock_ticker=t, stock_price_df=price_df, cfg=cfg)
            except Exception:
                # Do not fail predictions if a factor source is temporarily unavailable.
                pass

        df = load_merged_dataset(data_dir=settings.data_dir, ticker=t)
        models_dir = Path(settings.data_dir) / "models_ohlc" / t
        
        if not models_dir.exists():
            raise HTTPException(
                status_code=404,
                detail=f"No trained models for {t}. Call POST /tickers/{t}/ohlc/train first."
            )
        
        res = predict_ohlc_for_ticker(ticker=t, df=df, models_dir=models_dir)
        
        return OHLCPredictionsResponse(
            ticker=res.ticker,
            as_of_date=res.as_of_date,
            predictions={
                k: OHLCPredictionItem(
                    horizon=v.horizon,
                    horizon_days=v.horizon_days,
                    predicted_open=v.predicted_open,
                    predicted_high=v.predicted_high,
                    predicted_low=v.predicted_low,
                    predicted_close=v.predicted_close,
                    current_open=v.current_open,
                    current_high=v.current_high,
                    current_low=v.current_low,
                    current_close=v.current_close,
                    open_change_pct=v.open_change_pct,
                    high_change_pct=v.high_change_pct,
                    low_change_pct=v.low_change_pct,
                    close_change_pct=v.close_change_pct,
                    direction=v.direction,
                    models_used=v.models_used,
                )
                for k, v in res.predictions.items()
            }
        )
    except HTTPException:
        raise
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"Model files missing for {t}. Call POST /tickers/{t}/ohlc/train first."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


# ---------------------------------------------------------------------------
# Full Pipeline (ONE-BUTTON: Ingest + Factors + Train OHLC)
# ---------------------------------------------------------------------------

@router.post("/tickers/{ticker}/pipeline/refresh", response_model=FullPipelineResponse)
def pipeline_refresh(ticker: str, include_peers: bool = False) -> FullPipelineResponse:
    """
    ONE-BUTTON pipeline for a single ticker:
    1) Ensure Yahoo price cache (10y, 24h TTL)
    2) Build external factors file (cached, rate-limit safe)
    3) Train OHLC prediction models (each target gets best model)
    """
    t = _assert_allowed_ticker(ticker)
    settings = get_settings()
    paths = ensure_data_dirs(settings.data_dir)

    try:
        # 1) Price cache
        r = ensure_cached_yahoo_ohlcv(
            tickers=[t],
            data_dir=settings.data_dir,
            max_age_hours=24,
            batch_size=3,
            backoff_seconds=10,
        )[0]
        price_item = YahooIngestItem(
            ticker=r.ticker,
            used_cache=r.used_cache,
            refreshed=r.refreshed,
            rows=r.rows,
            start_date=r.start_date,
            end_date=r.end_date,
        )

        df = load_cached_ohlcv(paths.cache_dir, t)
        if df is None or df.empty:
            return FullPipelineResponse(
                results=[FullPipelineItem(ticker=t, ok=False, price=price_item, error="No cached price data after ingest.")]
            )

        # 2) Factors (cached sources + TTLs)
        cfg = ExternalFactorConfig(data_dir=settings.data_dir, include_peers=bool(include_peers))
        factors_csv, factors_meta = write_factors_for_stock(stock_ticker=t, stock_price_df=df, cfg=cfg)
        factors_item = FactorsIngestItem(
            ticker=t, ok=True, factors_csv=str(factors_csv), factors_meta=str(factors_meta)
        )

        # 3) Train OHLC models
        merged_df = load_merged_dataset(data_dir=settings.data_dir, ticker=t)
        out_ohlc_dir = Path(settings.data_dir) / "models_ohlc" / t
        
        print(f"\n{'='*60}")
        print(f"Training OHLC models for {t}")
        print(f"{'='*60}")
        
        results_ohlc = train_all_horizons(df=merged_df, out_dir=out_ohlc_dir)
        metrics_ohlc = _extract_ohlc_metrics(results_ohlc)
        ohlc_item = OHLCTrainItem(
            ticker=t,
            ok=True,
            output_dir=str(out_ohlc_dir),
            summary_json=str(out_ohlc_dir / "summary.json"),
            metrics=metrics_ohlc,
        )

        return FullPipelineResponse(
            results=[
                FullPipelineItem(
                    ticker=t, 
                    ok=True, 
                    price=price_item, 
                    factors=factors_item, 
                    ohlc_training=ohlc_item
                )
            ]
        )
    except Exception as e:
        return FullPipelineResponse(results=[FullPipelineItem(ticker=t, ok=False, error=str(e))])


@router.post("/tickers/pipeline/ingest", response_model=FullPipelineResponse)
def pipeline_ingest(req: FullPipelineRequest, include_peers: bool = False) -> FullPipelineResponse:
    """
    ONE-BUTTON pipeline for multiple tickers.
    Each ticker is processed INDIVIDUALLY - no data mixing.
    """
    settings = get_settings()
    allowed = set(settings.allowed_ticker_list())
    tickers = [t.upper().strip() for t in req.tickers if t and t.strip()]
    tickers = [t for t in tickers if t in allowed]
    if not tickers:
        raise HTTPException(status_code=400, detail="No valid tickers provided.")

    paths = ensure_data_dirs(settings.data_dir)
    cfg = ExternalFactorConfig(data_dir=settings.data_dir, include_peers=bool(include_peers))

    # 1) Batch price ingestion
    ingest_results = ensure_cached_yahoo_ohlcv(
        tickers=tickers,
        data_dir=settings.data_dir,
        max_age_hours=24,
        batch_size=3,
        backoff_seconds=10,
    )
    by_ticker = {r.ticker: r for r in ingest_results}

    out: list[FullPipelineItem] = []
    for t in tickers:
        try:
            r = by_ticker.get(t)
            price_item = None
            if r is not None:
                price_item = YahooIngestItem(
                    ticker=r.ticker,
                    used_cache=r.used_cache,
                    refreshed=r.refreshed,
                    rows=r.rows,
                    start_date=r.start_date,
                    end_date=r.end_date,
                )

            df = load_cached_ohlcv(paths.cache_dir, t)
            if df is None or df.empty:
                out.append(FullPipelineItem(ticker=t, ok=False, price=price_item, error="No cached price data."))
                continue

            factors_csv, factors_meta = write_factors_for_stock(stock_ticker=t, stock_price_df=df, cfg=cfg)
            factors_item = FactorsIngestItem(
                ticker=t, ok=True, factors_csv=str(factors_csv), factors_meta=str(factors_meta)
            )

            # Train OHLC models for this ticker
            merged_df = load_merged_dataset(data_dir=settings.data_dir, ticker=t)
            out_ohlc_dir = Path(settings.data_dir) / "models_ohlc" / t
            
            print(f"\n{'='*60}")
            print(f"Training OHLC models for {t}")
            print(f"{'='*60}")
            
            results_ohlc = train_all_horizons(df=merged_df, out_dir=out_ohlc_dir)
            metrics_ohlc = _extract_ohlc_metrics(results_ohlc)
            ohlc_item = OHLCTrainItem(
                ticker=t,
                ok=True,
                output_dir=str(out_ohlc_dir),
                summary_json=str(out_ohlc_dir / "summary.json"),
                metrics=metrics_ohlc,
            )

            out.append(
                FullPipelineItem(
                    ticker=t, 
                    ok=True, 
                    price=price_item, 
                    factors=factors_item, 
                    ohlc_training=ohlc_item
                )
            )
        except Exception as e:
            out.append(FullPipelineItem(ticker=t, ok=False, error=str(e)))

    return FullPipelineResponse(results=out)
