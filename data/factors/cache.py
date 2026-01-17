from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd


@dataclass(frozen=True)
class CachePaths:
    root: Path
    raw_dir: Path
    meta_dir: Path
    unified_dir: Path


def ensure_factor_dirs(data_dir: str = "data") -> CachePaths:
    root = Path(data_dir) / "factors"
    raw_dir = root / "raw"
    meta_dir = root / "meta"
    unified_dir = root / "unified"
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    unified_dir.mkdir(parents=True, exist_ok=True)
    return CachePaths(root=root, raw_dir=raw_dir, meta_dir=meta_dir, unified_dir=unified_dir)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _safe_name(name: str) -> str:
    return (
        name.strip()
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
        .replace("^", "caret_")
        .replace("=", "_")
    )


def raw_path(paths: CachePaths, source: str, key: str) -> Path:
    d = paths.raw_dir / _safe_name(source)
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{_safe_name(key)}.csv"


def meta_path(paths: CachePaths, source: str, key: str) -> Path:
    d = paths.meta_dir / _safe_name(source)
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{_safe_name(key)}.json"


def unified_path(paths: CachePaths, ticker: str) -> Path:
    return paths.unified_dir / f"{_safe_name(ticker.upper())}.csv"


def unified_meta_path(paths: CachePaths, ticker: str) -> Path:
    return paths.unified_dir / f"{_safe_name(ticker.upper())}.meta.json"


def is_fresh(path: Path, max_age_hours: int) -> bool:
    if not path.exists():
        return False
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return (_utcnow() - mtime) <= timedelta(hours=max_age_hours)


def read_csv_cached(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def write_csv_atomic(path: Path, df: pd.DataFrame) -> None:
    tmp = Path(str(path) + ".tmp")
    df2 = df.copy()
    if "date" in df2.columns:
        df2["date"] = pd.to_datetime(df2["date"]).dt.date.astype(str)
    df2.to_csv(tmp, index=False)
    os.replace(tmp, path)


def write_meta(path: Path, meta: dict[str, Any]) -> None:
    meta = dict(meta)
    meta["written_at_utc"] = _utcnow().isoformat()
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def read_meta(path: Path) -> Optional[dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


