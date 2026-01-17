from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

import requests

logger = logging.getLogger(__name__)


def get_json_with_backoff(
    url: str,
    *,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 30,
    retries: int = 3,
    backoff_base_seconds: float = 1.5,
) -> dict:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            last_err = e
            sleep_s = backoff_base_seconds * (2**attempt)
            logger.warning("GET failed (%s), retrying in %.1fs: %s", url, sleep_s, e)
            time.sleep(sleep_s)
    raise RuntimeError(f"GET failed after {retries} retries: {url}") from last_err


def get_text_with_backoff(
    url: str,
    *,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 30,
    retries: int = 3,
    backoff_base_seconds: float = 1.5,
) -> str:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            resp.raise_for_status()
            return resp.text
        except Exception as e:
            last_err = e
            sleep_s = backoff_base_seconds * (2**attempt)
            logger.warning("GET failed (%s), retrying in %.1fs: %s", url, sleep_s, e)
            time.sleep(sleep_s)
    raise RuntimeError(f"GET failed after {retries} retries: {url}") from last_err


