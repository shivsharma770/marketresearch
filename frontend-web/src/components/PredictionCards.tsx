import type { PredictionsResponse } from "../api";

const ORDER = ["1d", "1w", "1m", "3m", "6m", "1y"] as const;

export function PredictionCards({ data }: { data: PredictionsResponse }) {
  return (
    <div className="grid">
      {ORDER.map((k) => {
        const p = data.predictions[k];
        const dirClass = p.direction === "up" ? "up" : "down";
        const sign = p.delta >= 0 ? "+" : "";
        return (
          <div className="card" key={k}>
            <div className="cardTitle">{p.label}</div>
            <div className="priceRow">
              <div className="price">${p.predicted_close.toFixed(2)}</div>
              <div className={`badge ${dirClass}`}>
                {p.direction.toUpperCase()}
              </div>
            </div>
            <div className="meta">
              <div>
                Δ {sign}
                {p.delta.toFixed(2)} ({sign}
                {(p.delta_pct * 100).toFixed(2)}%)
              </div>
              <div className="muted">{p.horizon_trading_days} trading days</div>
            </div>
          </div>
        );
      })}
    </div>
  );
}











