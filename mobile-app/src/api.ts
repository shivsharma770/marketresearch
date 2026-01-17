export type TickersResponse = { tickers: string[] };

export type HorizonPrediction = {
  label: string;
  horizon_trading_days: number;
  predicted_close: number;
  direction: "up" | "down";
  delta: number;
  delta_pct: number;
};

export type PredictionsResponse = {
  ticker: string;
  as_of_date: string;
  last_close: number;
  predictions: Record<string, HorizonPrediction>;
};

const API_BASE_URL =
  process.env.EXPO_PUBLIC_API_BASE_URL || "http://127.0.0.1:8000";

async function http<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}

export function getTickers() {
  return http<TickersResponse>("/tickers");
}

export function refreshTicker(ticker: string) {
  return http(`/tickers/${ticker}/refresh`, { method: "POST" });
}

export function getPredictions(ticker: string) {
  return http<PredictionsResponse>(`/tickers/${ticker}/predictions`);
}











