from __future__ import annotations

from datetime import date, datetime, timedelta, timezone


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def today_utc_date() -> date:
    return utc_now().date()


def years_ago_utc_date(years: int) -> date:
    # Good-enough helper for coarse lookbacks.
    return today_utc_date() - timedelta(days=365 * years)


