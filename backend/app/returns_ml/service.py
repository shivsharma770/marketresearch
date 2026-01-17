from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class ReturnsJobPaths:
    out_dir: Path
    status_path: Path
    summary_path: Path


def returns_job_paths(data_dir: str, ticker: str) -> ReturnsJobPaths:
    out_dir = Path(data_dir) / "models_returns" / ticker.upper()
    return ReturnsJobPaths(
        out_dir=out_dir,
        status_path=out_dir / "train_status.json",
        summary_path=out_dir / "summary.json",
    )


def write_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    payload["updated_at_utc"] = _utc_now_iso()
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_status(path: Path) -> Optional[dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


