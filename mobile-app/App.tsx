import React, { useEffect, useState } from "react";
import { SafeAreaView, View, Text, StyleSheet, Pressable, ScrollView } from "react-native";
import { StatusBar } from "expo-status-bar";
import { Picker } from "@react-native-picker/picker";

import { getPredictions, getTickers, refreshTicker, type PredictionsResponse } from "./src/api";
import { PredictionCards } from "./src/components/PredictionCards";

export default function App() {
  const [tickers, setTickers] = useState<string[]>([]);
  const [ticker, setTicker] = useState<string>("");
  const [pred, setPred] = useState<PredictionsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getTickers()
      .then((r) => {
        setTickers(r.tickers);
        setTicker((cur) => cur || r.tickers[0] || "");
      })
      .catch((e) => setError(String(e)));
  }, []);

  useEffect(() => {
    if (!ticker) return;
    setLoading(true);
    setError(null);
    getPredictions(ticker)
      .then((p) => setPred(p))
      .catch((e) => {
        setError(String(e));
        setPred(null);
      })
      .finally(() => setLoading(false));
  }, [ticker]);

  async function onRefresh() {
    if (!ticker) return;
    setLoading(true);
    setError(null);
    try {
      await refreshTicker(ticker);
      const p = await getPredictions(ticker);
      setPred(p);
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  }

  return (
    <SafeAreaView style={styles.safe}>
      <StatusBar style="light" />
      <ScrollView contentContainerStyle={styles.page}>
        <Text style={styles.title}>Stock Prediction</Text>
        <Text style={styles.subtitle}>Fixed horizons • minimal inputs</Text>

        <View style={styles.controls}>
          <View style={styles.pickerWrap}>
            <Picker
              selectedValue={ticker}
              onValueChange={(v) => setTicker(String(v))}
              dropdownIconColor="#E5E7EB"
              style={styles.picker}
            >
              {tickers.map((t) => (
                <Picker.Item label={t} value={t} key={t} />
              ))}
            </Picker>
          </View>

          <Pressable onPress={onRefresh} disabled={loading || !ticker} style={styles.button}>
            <Text style={styles.buttonText}>{loading ? "Working…" : "Refresh & Train"}</Text>
          </Pressable>
        </View>

        {error && <Text style={styles.error}>{error}</Text>}
        {loading && <Text style={styles.muted}>Loading…</Text>}

        {pred && (
          <>
            <View style={styles.summary}>
              <View style={styles.summaryItem}>
                <Text style={styles.muted}>As of</Text>
                <Text style={styles.strong}>{pred.as_of_date}</Text>
              </View>
              <View style={styles.summaryItem}>
                <Text style={styles.muted}>Last close</Text>
                <Text style={styles.strong}>${pred.last_close.toFixed(2)}</Text>
              </View>
            </View>
            <PredictionCards data={pred} />
          </>
        )}
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safe: {
    flex: 1,
    backgroundColor: "#0b1220",
  },
  page: {
    padding: 16,
    gap: 12,
  },
  title: {
    color: "#E5E7EB",
    fontWeight: "800",
    fontSize: 22,
  },
  subtitle: {
    color: "#94A3B8",
    fontSize: 13,
  },
  controls: {
    gap: 10,
    marginTop: 8,
  },
  pickerWrap: {
    borderRadius: 12,
    borderWidth: 1,
    borderColor: "rgba(148,163,184,0.25)",
    overflow: "hidden",
    backgroundColor: "rgba(15,26,48,0.8)",
  },
  picker: {
    color: "#E5E7EB",
  },
  button: {
    borderRadius: 12,
    paddingVertical: 12,
    paddingHorizontal: 12,
    borderWidth: 1,
    borderColor: "rgba(148,163,184,0.25)",
    backgroundColor: "rgba(37,99,235,0.85)",
    alignItems: "center",
  },
  buttonText: {
    color: "#E5E7EB",
    fontWeight: "700",
  },
  error: {
    color: "#FCA5A5",
    borderWidth: 1,
    borderColor: "rgba(220,38,38,0.4)",
    backgroundColor: "rgba(220,38,38,0.12)",
    borderRadius: 12,
    padding: 12,
  },
  muted: {
    color: "#94A3B8",
  },
  summary: {
    flexDirection: "row",
    gap: 12,
  },
  summaryItem: {
    flex: 1,
    borderRadius: 12,
    borderWidth: 1,
    borderColor: "rgba(148,163,184,0.25)",
    backgroundColor: "rgba(15,26,48,0.6)",
    padding: 12,
  },
  strong: {
    color: "#E5E7EB",
    fontWeight: "800",
    marginTop: 4,
  },
});











