import React from "react";
import { View, Text, StyleSheet } from "react-native";
import type { PredictionsResponse } from "../api";

const ORDER = ["1d", "1w", "1m", "3m", "6m", "1y"] as const;

export function PredictionCards({ data }: { data: PredictionsResponse }) {
  return (
    <View style={styles.grid}>
      {ORDER.map((k) => {
        const p = data.predictions[k];
        const up = p.direction === "up";
        return (
          <View style={styles.card} key={k}>
            <Text style={styles.title}>{p.label}</Text>
            <View style={styles.row}>
              <Text style={styles.price}>${p.predicted_close.toFixed(2)}</Text>
              <View style={[styles.badge, up ? styles.up : styles.down]}>
                <Text style={styles.badgeText}>{p.direction.toUpperCase()}</Text>
              </View>
            </View>
            <Text style={styles.meta}>
              Δ {(p.delta >= 0 ? "+" : "") + p.delta.toFixed(2)} (
              {(p.delta >= 0 ? "+" : "") + (p.delta_pct * 100).toFixed(2)}%)
            </Text>
            <Text style={styles.metaMuted}>{p.horizon_trading_days} trading days</Text>
          </View>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  grid: {
    gap: 12,
  },
  card: {
    borderRadius: 14,
    borderWidth: 1,
    borderColor: "rgba(148,163,184,0.25)",
    backgroundColor: "rgba(15,26,48,0.6)",
    padding: 14,
  },
  title: {
    color: "rgba(229,231,235,0.92)",
    fontWeight: "700",
    fontSize: 13,
  },
  row: {
    marginTop: 10,
    marginBottom: 10,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
  },
  price: {
    color: "#E5E7EB",
    fontWeight: "800",
    fontSize: 22,
  },
  badge: {
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 999,
    borderWidth: 1,
  },
  up: {
    backgroundColor: "rgba(22,163,74,0.18)",
    borderColor: "rgba(22,163,74,0.35)",
  },
  down: {
    backgroundColor: "rgba(220,38,38,0.18)",
    borderColor: "rgba(220,38,38,0.35)",
  },
  badgeText: {
    color: "#E5E7EB",
    fontSize: 11,
    fontWeight: "700",
  },
  meta: {
    color: "#94A3B8",
    fontSize: 12,
  },
  metaMuted: {
    color: "#94A3B8",
    fontSize: 12,
    marginTop: 2,
  },
});











