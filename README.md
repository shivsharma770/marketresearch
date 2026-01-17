# Stock Price Prediction Platform (Low-Cost, Automated)

Monorepo scaffold:
- `backend/`: FastAPI API + Yahoo Finance (yfinance) ingestion + caching + feature engineering + sentiment + ML training/prediction
- `frontend-web/`: React web app (Vite)
- `mobile-app/`: React Native app (Expo)

This project intentionally **does not** expose custom date ranges or custom horizons. Users only select a ticker from a predefined list.

## What you get (working baseline)
- **Yahoo Finance (yfinance)** bulk download for **last 10 years** of daily OHLCV (adjusted prices where applicable).
- **Local cache** to reduce API calls (`data/cache/*.csv`, refreshed only if older than 24h).
- **External factors** (free Stooq daily series): S&P 500 / NASDAQ proxies (configurable, best-effort).
- **Sentiment feature**: optional NewsAPI headlines + VADER scoring (free tier); falls back to neutral if no key.
- **Predictive modeling**: fixed horizons with an automated scikit-learn baseline (multi-output regression).
- **API** endpoints for tickers, history, refresh/train, and predictions.
- **Web + Mobile** UIs that show the fixed horizon predictions (cards + optional chart on web).

## Fixed horizons (not user-configurable)
We map horizons to approximate **trading days**:
- 1d = 1
- 1m = 21
- 3m = 63
- 1y = 252

## Backend quickstart

### 1) Configure environment
Copy and fill:
- `backend/env.example` → `backend/.env`

### 2) Install deps

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3) Run API

```bash
cd backend
uvicorn app.main:app --reload
```

Open docs at `http://127.0.0.1:8000/docs`.

## Automatic nightly data refresh (Windows Task Scheduler, midnight)
If you want the app to automatically pull **new OHLCV + external factors** after each trading day, you can schedule a nightly refresh.

### What it does
- Updates `data/cache/{TICKER}.csv` (Yahoo OHLCV) **incrementally** from the last cached date forward
- Updates `data/factors/{TICKER}_factors.csv` (external factors) **incrementally** from the last cached date forward
- **No retraining** (predictions will reflect the newest cached row automatically)

### Setup (Task Scheduler)
1. Open **Task Scheduler** → **Create Task**
2. **Triggers** → New → Daily → **12:00:00 AM**
3. **Actions** → New:
   - **Program/script**: `powershell.exe`
   - **Add arguments**:
     - `-ExecutionPolicy Bypass -File "C:\Users\shiva\OneDrive\Desktop\MIG\Projects\Stock\marketresearchproj\scripts\run_daily_refresh.ps1"`
   - **Start in**:
     - `C:\Users\shiva\OneDrive\Desktop\MIG\Projects\Stock\marketresearchproj`
4. Save the task.

Logs will be written to `logs/daily_refresh_YYYY-MM-DD.log`.

### One-liner alternative (create the task from a terminal)
Run PowerShell as Administrator:

```bash
schtasks /Create /TN "MarketResearchProj-DailyRefresh" /SC DAILY /ST 00:00 /F ^
  /TR "powershell.exe -ExecutionPolicy Bypass -File \"C:\Users\shiva\OneDrive\Desktop\MIG\Projects\Stock\marketresearchproj\scripts\run_daily_refresh.ps1\""
```

### 4) Typical flow
- `GET /tickers` (predefined list)
- `POST /tickers/{ticker}/refresh` (ingest 10y daily data if cache is older than 24h + train legacy baseline)
- `POST /tickers/{ticker}/factors/refresh` (build external-factor file for a ticker; cached + rate-limit safe)
- `POST /tickers/factors/ingest` (batch build external-factor files for multiple tickers)
- `POST /tickers/{ticker}/ohlc/train` (train OHLC models for 1d/1m/3m/1y; Open/High/Low/Close targets)
- `POST /tickers/ohlc/train` (batch train OHLC models)
- `GET /tickers/{ticker}/ohlc/predictions` (serve OHLC predictions; does best-effort cache refresh without retraining)
- `POST /tickers/{ticker}/pipeline/refresh` (ONE button: price ingest + factors + train OHLC)
- `POST /tickers/pipeline/ingest` (ONE button batch: price ingest + factors + train OHLC)
- `GET /tickers/{ticker}/history?limit=400` (for charting)

## Yahoo Finance rate-limit safety (important)
- `GET /tickers/{ticker}/history` reads only from the local CSV cache.
- `GET /tickers/{ticker}/ohlc/predictions` does a **best-effort incremental refresh** if your cache is behind the last trading day. If Yahoo (or a factor source) is rate-limited/unavailable, the API will fall back to existing cached data and still return predictions.
- Historical data ingestion can be triggered via:
  - `POST /tickers/{ticker}/refresh` (single ticker)
  - `POST /tickers/ingest` (batch tickers)
- Cached CSVs are refreshed only if **older than 24 hours**.

## Frontend quickstart (web)

```bash
cd frontend-web
npm install
npm run dev
```

Set API base in `frontend-web/.env` (see `frontend-web/env.example`).

## Mobile quickstart (Expo)

```bash
cd mobile-app
npm install
npx expo start
```

Set API base via `mobile-app/.env` (see `mobile-app/env.example`).

## Cursor build prompts (step-by-step)
Use these prompts in Cursor to iterate safely:

### Backend layer
- **Yahoo ingestion**: “Implement yfinance loader that bulk downloads `period='5y'` `interval='1d'` with `auto_adjust=True`, caches per ticker, only refreshes if older than 24h, supports batch tickers, and falls back to cache on rate-limit.”
- **Feature engineering**: “Add a feature pipeline that joins OHLCV with external series (Stooq) and sentiment, aligns by date, forward-fills missing, and produces lag/rolling features for ML.”
- **Modeling**: “Train a multi-output regression model to predict `Close` at the fixed horizons (1,5,21,63,126,252 trading days). Persist the trained pipeline to disk and add a `predict()` that returns structured JSON.”
- **API**: “Expose `/tickers`, `/tickers/{ticker}/history`, `/tickers/{ticker}/refresh`, `/tickers/{ticker}/predictions` with input validation against the predefined ticker list.”

### Web app
- “Create a dropdown ticker selector bound to `GET /tickers`, then call `GET /tickers/{ticker}/predictions` and render cards for each horizon with up/down indicators and a lightweight chart using historical + predicted points.”

### Mobile app
- “Create an Expo RN screen with a ticker picker, a refresh button calling `/refresh`, and prediction cards identical to web. Keep UI minimal and responsive.”

## Notes / constraints
- **No custom horizons**: horizons are fixed in `backend/app/ml/constants.py`.
- **Low cost**: free Stooq for externals; NewsAPI optional; no paid infra required.
- **Accuracy roadmap**: once the pipeline is in place, you can swap the sklearn baseline with:
  - LightGBM/XGBoost (if allowed)
  - Temporal Fusion Transformer / LSTM/GRU
  - Probabilistic models + prediction intervals


