from __future__ import annotations

from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # Load env from either repo root or backend folder (helps on Windows/OneDrive setups)
        env_file=("backend/.env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "stock-prediction-platform"
    log_level: str = "INFO"

    # Optional sentiment
    newsapi_key: str | None = None

    # CORS
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Users can only select from this list
    allowed_tickers: str = "AAPL,TSLA,NVDA,MSFT,GOOGL,PLTR,META,AMZN,NFLX,SPY,QQQ"

    # Local storage
    data_dir: str = "data"

    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def allowed_ticker_list(self) -> List[str]:
        # normalize and dedupe while preserving order
        seen = set()
        out: List[str] = []
        for raw in self.allowed_tickers.split(","):
            t = raw.strip().upper()
            if not t or t in seen:
                continue
            seen.add(t)
            out.append(t)
        return out


@lru_cache
def get_settings() -> Settings:
    return Settings()


