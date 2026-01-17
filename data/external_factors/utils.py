from __future__ import annotations

import json
import logging
import os
import random
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional, TypeVar

import pandas as pd
import requests

logger = logging.getLogger(__name__)
T = TypeVar("T")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def is_fresh(path: Path, max_age: timedelta) -> bool:
    if not path.exists():
        return False
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return (utcnow() - mtime) <= max_age


def atomic_write_text(path: Path, text: str) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_df_csv(path: Path, df: pd.DataFrame) -> None:
    tmp = Path(str(path) + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def read_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_json(path: Path, payload: dict) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True))


def http_get_text(url: str, *, params: dict | None = None, timeout_s: int = 60) -> str:
    resp = requests.get(url, params=params, timeout=timeout_s)
    resp.raise_for_status()
    return resp.text


def retry(
    fn: Callable[[], T],
    *,
    tries: int = 3,
    base_delay_s: float = 1.0,
    max_delay_s: float = 15.0,
    jitter_s: float = 0.35,
    name: str = "operation",
) -> T:
    """
    Exponential backoff with jitter. Never tight-loops.
    """
    last_err: Exception | None = None
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:
            last_err = e
            if attempt >= tries:
                break
            delay = min(max_delay_s, base_delay_s * (2 ** (attempt - 1)))
            delay = delay + random.uniform(0, jitter_s)
            logger.warning("%s failed (attempt %s/%s): %s. Sleeping %.2fs", name, attempt, tries, e, delay)
            time.sleep(delay)
    assert last_err is not None
    raise last_err


@dataclass(frozen=True)
class FactorMeta:
    source: str
    frequency: str  # daily/monthly/quarterly
    description: str











