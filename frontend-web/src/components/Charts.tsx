import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { HistoryResponse, PredictionsResponse } from "../api";

export function HistoryChart({ history }: { history: HistoryResponse }) {
  const data = history.points.map((p) => ({ date: p.date, close: p.close }));
  return (
    <div className="chartCard">
      <div className="cardTitle">Historical Close</div>
      <div style={{ height: 260 }}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="date" tick={{ fontSize: 12 }} minTickGap={24} />
            <YAxis tick={{ fontSize: 12 }} domain={["auto", "auto"]} />
            <Tooltip />
            <Line type="monotone" dataKey="close" stroke="#2563eb" dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export function PredictionsBarChart({ pred }: { pred: PredictionsResponse }) {
  const order = ["1d", "1w", "1m", "3m", "6m", "1y"];
  const data = order.map((k) => ({
    horizon: k,
    label: pred.predictions[k].label,
    predicted: pred.predictions[k].predicted_close,
    last: pred.last_close,
  }));
  return (
    <div className="chartCard">
      <div className="cardTitle">Predicted Close (by horizon)</div>
      <div style={{ height: 260 }}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="horizon" tick={{ fontSize: 12 }} />
            <YAxis tick={{ fontSize: 12 }} domain={["auto", "auto"]} />
            <Tooltip />
            <Bar dataKey="predicted" fill="#16a34a" />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}











