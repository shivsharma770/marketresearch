import { useState } from 'react';
import './styles.css';

// Stylized Bull Icon SVG
const BullIcon = ({ className = '' }: { className?: string }) => (
  <svg className={`animal-icon bull ${className}`} viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
    {/* Horns */}
    <path d="M8 16C4 8 8 4 14 6C16 7 18 10 18 14" stroke="currentColor" strokeWidth="3" strokeLinecap="round"/>
    <path d="M56 16C60 8 56 4 50 6C48 7 46 10 46 14" stroke="currentColor" strokeWidth="3" strokeLinecap="round"/>
    {/* Head */}
    <ellipse cx="32" cy="32" rx="18" ry="16" fill="currentColor" opacity="0.2"/>
    <ellipse cx="32" cy="32" rx="18" ry="16" stroke="currentColor" strokeWidth="2.5"/>
    {/* Ears */}
    <path d="M14 22C10 18 10 24 14 26" stroke="currentColor" strokeWidth="2" strokeLinecap="round"/>
    <path d="M50 22C54 18 54 24 50 26" stroke="currentColor" strokeWidth="2" strokeLinecap="round"/>
    {/* Eyes */}
    <circle cx="24" cy="28" r="3" fill="currentColor"/>
    <circle cx="40" cy="28" r="3" fill="currentColor"/>
    {/* Nostrils */}
    <ellipse cx="27" cy="40" rx="3" ry="2" fill="currentColor"/>
    <ellipse cx="37" cy="40" rx="3" ry="2" fill="currentColor"/>
    {/* Nose ring */}
    <path d="M28 44C28 48 36 48 36 44" stroke="currentColor" strokeWidth="2" strokeLinecap="round"/>
    {/* Power lines */}
    <path d="M32 52L32 58" stroke="currentColor" strokeWidth="2" strokeLinecap="round" opacity="0.6"/>
    <path d="M26 54L26 58" stroke="currentColor" strokeWidth="2" strokeLinecap="round" opacity="0.4"/>
    <path d="M38 54L38 58" stroke="currentColor" strokeWidth="2" strokeLinecap="round" opacity="0.4"/>
  </svg>
);

// Stylized Bear Icon SVG
const BearIcon = ({ className = '' }: { className?: string }) => (
  <svg className={`animal-icon bear ${className}`} viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
    {/* Ears */}
    <circle cx="14" cy="14" r="8" fill="currentColor" opacity="0.2"/>
    <circle cx="14" cy="14" r="8" stroke="currentColor" strokeWidth="2"/>
    <circle cx="14" cy="14" r="4" fill="currentColor" opacity="0.3"/>
    <circle cx="50" cy="14" r="8" fill="currentColor" opacity="0.2"/>
    <circle cx="50" cy="14" r="8" stroke="currentColor" strokeWidth="2"/>
    <circle cx="50" cy="14" r="4" fill="currentColor" opacity="0.3"/>
    {/* Head */}
    <ellipse cx="32" cy="34" rx="20" ry="18" fill="currentColor" opacity="0.2"/>
    <ellipse cx="32" cy="34" rx="20" ry="18" stroke="currentColor" strokeWidth="2.5"/>
    {/* Eyes - angry slant */}
    <path d="M20 28L28 32" stroke="currentColor" strokeWidth="3" strokeLinecap="round"/>
    <path d="M44 28L36 32" stroke="currentColor" strokeWidth="3" strokeLinecap="round"/>
    <circle cx="24" cy="32" r="2" fill="currentColor"/>
    <circle cx="40" cy="32" r="2" fill="currentColor"/>
    {/* Snout */}
    <ellipse cx="32" cy="42" rx="8" ry="6" fill="currentColor" opacity="0.15"/>
    <ellipse cx="32" cy="42" rx="8" ry="6" stroke="currentColor" strokeWidth="2"/>
    {/* Nose */}
    <ellipse cx="32" cy="40" rx="4" ry="3" fill="currentColor"/>
    {/* Mouth - frown */}
    <path d="M26 48C28 46 36 46 38 48" stroke="currentColor" strokeWidth="2" strokeLinecap="round"/>
    {/* Claw marks */}
    <path d="M8 56L12 52" stroke="currentColor" strokeWidth="2" strokeLinecap="round" opacity="0.5"/>
    <path d="M10 58L14 54" stroke="currentColor" strokeWidth="2" strokeLinecap="round" opacity="0.4"/>
    <path d="M12 60L16 56" stroke="currentColor" strokeWidth="2" strokeLinecap="round" opacity="0.3"/>
  </svg>
);

interface OHLCPrediction {
  horizon: string;
  horizon_days: number;
  predicted_open: number;
  predicted_high: number;
  predicted_low: number;
  predicted_close: number;
  current_open: number;
  current_high: number;
  current_low: number;
  current_close: number;
  open_change_pct: number;
  high_change_pct: number;
  low_change_pct: number;
  close_change_pct: number;
  direction: 'up' | 'down';
  models_used: Record<string, string>;
}

interface PredictionResult {
  ticker: string;
  horizon: string;
  horizonLabel: string;
  predictions: Record<string, OHLCPrediction>;
  current: {
    asOfDate?: string;
    open: number;
    high: number;
    low: number;
    close: number;
  };
}

const HORIZONS = [
  { value: '1d', label: '1 Day' },
  { value: '1m', label: '1 Month' },
  { value: '3m', label: '3 Months' },
  { value: '1y', label: '1 Year' },
];

const API_BASE = 'http://127.0.0.1:8000';

function App() {
  const [ticker, setTicker] = useState('');
  const [horizon, setHorizon] = useState('1m');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);

  const getMood = (p: OHLCPrediction): 'bull' | 'bear' | 'neutral' => {
    const changes = [p.open_change_pct, p.high_change_pct, p.low_change_pct, p.close_change_pct];
    const bullish = changes.filter((x) => x >= 0).length;
    const bearish = changes.length - bullish;
    if (bullish >= 3) return 'bull';
    if (bearish >= 3) return 'bear';
    return 'neutral';
  };

  const globalMood =
    result && result.predictions && result.predictions[result.horizon]
      ? getMood(result.predictions[result.horizon])
      : 'neutral';

  const handlePredict = async () => {
    if (!ticker.trim()) {
      setError('Please enter a stock ticker');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      // Get OHLC predictions
      const predRes = await fetch(`${API_BASE}/tickers/${ticker.toUpperCase()}/ohlc/predictions`);
      if (!predRes.ok) {
        const err = await predRes.json();
        throw new Error(err.detail || 'Failed to fetch predictions. Make sure the model is trained.');
      }
      const predData = await predRes.json();
      
      const predictions: Record<string, OHLCPrediction> = predData.predictions || {};
      const predictionForHorizon = predictions[horizon];
      if (!predictionForHorizon) {
        throw new Error(`No prediction for ${horizon} horizon. Train the model first.`);
      }

      // Canonical "current" OHLC (shared across all horizons) taken from this single response.
      // This prevents UI confusion if the user runs separate requests per horizon while caches update.
      const firstKey = Object.keys(predictions)[0];
      const canonical = (predictions['1d'] || (firstKey ? predictions[firstKey] : null)) as OHLCPrediction | null;
      if (!canonical) {
        throw new Error('No predictions returned from the API.');
      }

      const horizonLabel = HORIZONS.find(h => h.value === horizon)?.label || horizon;

      setResult({
        ticker: ticker.toUpperCase(),
        horizon,
        horizonLabel,
        predictions,
        current: {
          asOfDate: predData.as_of_date,
          open: canonical.current_open,
          high: canonical.current_high,
          low: canonical.current_low,
          close: canonical.current_close,
        },
      });
    } catch (err: any) {
      setError(err.message || 'An error occurred');
    } finally {
      setLoading(false);
    }
  };

  const handleKeyPress = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') {
      handlePredict();
    }
  };

  const formatPrice = (price: number) => {
    return new Intl.NumberFormat('en-US', {
      style: 'currency',
      currency: 'USD',
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    }).format(price);
  };

  const formatPct = (pct: number) => {
    const sign = pct >= 0 ? '+' : '';
    return sign + pct.toFixed(2) + '%';
  };

  return (
    <>
      <div className="bg-grid" />
      {result && (() => {
        const p = result.predictions[result.horizon];
        if (!p) return null;
        const mood = getMood(p);
        if (mood === 'neutral') return null;
        return (
          <>
            <div className={`mood-glow ${mood}`} />
            <div className={`mood-bg ${mood}`}>
              {mood === 'bull' ? <BullIcon className="mood-bg-icon" /> : <BearIcon className="mood-bg-icon" />}
            </div>
          </>
        );
      })()}

      <div className={`app-container ${globalMood !== 'neutral' ? `mood-${globalMood}` : ''}`}>
        <header className="header">
          <h1 className="logo">NEURAL PREDICT</h1>
          <p className="tagline">AI-Powered Stock OHLC Forecasting</p>
        </header>

        <main className="main-card">
          {/* Neon battle background (behind card content) */}
          <div className={`battle-bg ${globalMood}`}>
            <div className={`battle-side bull ${globalMood === 'bull' ? 'active' : globalMood === 'bear' ? 'inactive' : ''}`}>
              <BullIcon className="battle-icon" />
            </div>
            <div className={`battle-side bear ${globalMood === 'bear' ? 'active' : globalMood === 'bull' ? 'inactive' : ''}`}>
              <BearIcon className="battle-icon" />
            </div>
            <div className="battle-sparks" />
          </div>

          <div className="main-card-content">
            <div className="input-section">
              <div className="input-group">
                <label className="input-label">Stock Ticker</label>
                <input
                  type="text"
                  className="input-field"
                  placeholder="e.g. AAPL"
                  value={ticker}
                  onChange={(e) => setTicker(e.target.value.toUpperCase())}
                  onKeyPress={handleKeyPress}
                  maxLength={5}
                />
              </div>
              <div className="input-group">
                <label className="input-label">Time Horizon</label>
                <select
                  className="select-field"
                  value={horizon}
                  onChange={(e) => setHorizon(e.target.value)}
                >
                  {HORIZONS.map((h) => (
                    <option key={h.value} value={h.value}>
                      {h.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <button
              className="predict-btn"
              onClick={handlePredict}
              disabled={loading}
            >
              {loading ? 'Analyzing...' : 'Get Prediction'}
            </button>

            {loading && (
              <div className="loading">
                <div className="loading-spinner" />
                <p className="loading-text">Running neural network analysis...</p>
              </div>
            )}

            {error && (
              <div className="results-section">
                <div className="error-message">{error}</div>
              </div>
            )}

            {result && !loading && (
              <div className="results-section">
                {(() => {
                  const prediction = result.predictions[result.horizon];
                  if (!prediction) return null;
                  // Force the displayed "current" values to be identical across horizons.
                  const displayPrediction: OHLCPrediction = {
                    ...prediction,
                    current_open: result.current.open,
                    current_high: result.current.high,
                    current_low: result.current.low,
                    current_close: result.current.close,
                  };
                  const mood = getMood(displayPrediction);
                // IMPORTANT: card icons must reflect EACH component's direction (Open/High/Low/Close),
                // even if the overall "mood" is majority bullish/bearish. Mood only affects the
                // background glow/watermark + header badge.
                const iconForCard = (isUp: boolean) => (isUp ? <BullIcon /> : <BearIcon />);

                  return (
                    <>
                <div className="results-header">
                  <div className="ticker-badge">
                    <span className="ticker-symbol">{result.ticker}</span>
                    <span className="horizon-badge">{result.horizonLabel} Forecast</span>
                  </div>
                  <span className={`direction-badge ${mood === 'neutral' ? displayPrediction.direction : mood === 'bull' ? 'up' : 'down'}`}>
                    {mood === 'bull'
                      ? '↑ MAJORITY BULLISH'
                      : mood === 'bear'
                        ? '↓ MAJORITY BEARISH'
                        : displayPrediction.direction === 'up'
                          ? '↑ BULLISH'
                          : '↓ BEARISH'}
                  </span>
                </div>

                {/* OHLC Prediction Grid */}
                <div className="ohlc-grid">
                  {/* Open */}
                  <div className={`ohlc-card ${displayPrediction.open_change_pct >= 0 ? 'bullish' : 'bearish'}`}>
                    <div className="ohlc-header">
                      <div className="ohlc-label">OPEN</div>
                      {iconForCard(displayPrediction.open_change_pct >= 0)}
                    </div>
                    <div className="ohlc-current">
                      <span className="label">Current</span>
                      <span className="value">{formatPrice(displayPrediction.current_open)}</span>
                    </div>
                    <div className="ohlc-predicted">
                      <span className="label">Predicted</span>
                      <span className={`value ${displayPrediction.open_change_pct >= 0 ? 'up' : 'down'}`}>
                        {formatPrice(displayPrediction.predicted_open)}
                      </span>
                    </div>
                    <div className={`ohlc-change ${displayPrediction.open_change_pct >= 0 ? 'up' : 'down'}`}>
                      {formatPct(displayPrediction.open_change_pct)}
                    </div>
                    <div className="ohlc-model">
                      Model: {displayPrediction.models_used['y_open']}
                    </div>
                  </div>

                  {/* High */}
                  <div className={`ohlc-card ${displayPrediction.high_change_pct >= 0 ? 'bullish' : 'bearish'}`}>
                    <div className="ohlc-header">
                      <div className="ohlc-label">HIGH</div>
                      {iconForCard(displayPrediction.high_change_pct >= 0)}
                    </div>
                    <div className="ohlc-current">
                      <span className="label">Current</span>
                      <span className="value">{formatPrice(displayPrediction.current_high)}</span>
                    </div>
                    <div className="ohlc-predicted">
                      <span className="label">Predicted</span>
                      <span className={`value ${displayPrediction.high_change_pct >= 0 ? 'up' : 'down'}`}>
                        {formatPrice(displayPrediction.predicted_high)}
                      </span>
                    </div>
                    <div className={`ohlc-change ${displayPrediction.high_change_pct >= 0 ? 'up' : 'down'}`}>
                      {formatPct(displayPrediction.high_change_pct)}
                    </div>
                    <div className="ohlc-model">
                      Model: {displayPrediction.models_used['y_high']}
                    </div>
                  </div>

                  {/* Low */}
                  <div className={`ohlc-card ${displayPrediction.low_change_pct >= 0 ? 'bullish' : 'bearish'}`}>
                    <div className="ohlc-header">
                      <div className="ohlc-label">LOW</div>
                      {iconForCard(displayPrediction.low_change_pct >= 0)}
                    </div>
                    <div className="ohlc-current">
                      <span className="label">Current</span>
                      <span className="value">{formatPrice(displayPrediction.current_low)}</span>
                    </div>
                    <div className="ohlc-predicted">
                      <span className="label">Predicted</span>
                      <span className={`value ${displayPrediction.low_change_pct >= 0 ? 'up' : 'down'}`}>
                        {formatPrice(displayPrediction.predicted_low)}
                      </span>
                    </div>
                    <div className={`ohlc-change ${displayPrediction.low_change_pct >= 0 ? 'up' : 'down'}`}>
                      {formatPct(displayPrediction.low_change_pct)}
                    </div>
                    <div className="ohlc-model">
                      Model: {displayPrediction.models_used['y_low']}
                    </div>
                  </div>

                  {/* Close */}
                  <div className={`ohlc-card highlight ${displayPrediction.close_change_pct >= 0 ? 'bullish' : 'bearish'}`}>
                    <div className="ohlc-header">
                      <div className="ohlc-label">CLOSE</div>
                      {iconForCard(displayPrediction.close_change_pct >= 0)}
                    </div>
                    <div className="ohlc-current">
                      <span className="label">Current</span>
                      <span className="value">{formatPrice(displayPrediction.current_close)}</span>
                    </div>
                    <div className="ohlc-predicted">
                      <span className="label">Predicted</span>
                      <span className={`value ${displayPrediction.close_change_pct >= 0 ? 'up' : 'down'}`}>
                        {formatPrice(displayPrediction.predicted_close)}
                      </span>
                    </div>
                    <div className={`ohlc-change ${displayPrediction.close_change_pct >= 0 ? 'up' : 'down'}`}>
                      {formatPct(displayPrediction.close_change_pct)}
                    </div>
                    <div className="ohlc-model">
                      Model: {displayPrediction.models_used['y_close']}
                    </div>
                  </div>
                </div>

                <div className="forecast-note">
                  <p>
                    Forecast for {displayPrediction.horizon_days} trading days ahead
                    {result.current.asOfDate ? ` • As of ${result.current.asOfDate}` : ''}
                  </p>
                </div>
                    </>
                  );
                })()}
              </div>
            )}
          </div>
        </main>

        <footer className="footer">
          <p>Powered by Machine Learning • Data from Yahoo Finance</p>
        </footer>
      </div>
    </>
  );
}

export default App;
