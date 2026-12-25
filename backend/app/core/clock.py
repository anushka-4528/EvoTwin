"""Application clock for day-based logic (recurring-pattern detection).

``utcnow()`` is the real time plus an offset that is zero in production.
Tests and the multi-session benchmark set the offset to simulate later days.
"""

from datetime import datetime, timedelta

_offset = timedelta(0)


def utcnow() -> datetime:
    return datetime.utcnow() + _offset


def set_offset_days(days: float) -> None:
    global _offset
    _offset = timedelta(days=days)


def reset() -> None:
    set_offset_days(0)
