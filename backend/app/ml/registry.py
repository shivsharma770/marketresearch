from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class ModelPaths:
    model_path: Path
    meta_path: Path


def model_paths(models_dir: Path, ticker: str) -> ModelPaths:
    safe = ticker.upper().replace("/", "_").replace("\\", "_")
    return ModelPaths(
        model_path=models_dir / f"{safe}.joblib",
        meta_path=models_dir / f"{safe}.meta.json",
    )


def write_model_meta(
    meta_path: Path,
    *,
    ticker: str,
    trained_on_last_date: date,
    n_rows: int,
) -> None:
    meta = {
        "ticker": ticker.upper(),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "trained_on_last_date": str(trained_on_last_date),
        "n_rows": int(n_rows),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def read_model_meta(meta_path: Path) -> Optional[dict]:
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None











