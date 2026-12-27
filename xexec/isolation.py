"""Out-of-sample isolation.

The final-test period starts 2023-12-04. In this phase no code path may download
or read a file dated on or after that day. The cap is hard-coded on purpose and
has no override; opening the final test requires a deliberate code change.
"""
from __future__ import annotations

import datetime as dt
import re

DEV_START = dt.date(2023, 5, 18)
DEV_END = dt.date(2023, 9, 14)
VAL_START = dt.date(2023, 9, 15)
VAL_END = dt.date(2023, 12, 3)
FINAL_TEST_START = dt.date(2023, 12, 4)
FINAL_TEST_END = dt.date(2024, 3, 30)
MAX_ALLOWED_DATE = FINAL_TEST_END  # unsealed for the one-time final test

_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


class IsolationError(RuntimeError):
    """Raised when code attempts to touch final-test data."""


def as_date(d) -> dt.date:
    if isinstance(d, dt.datetime):
        return d.date()
    if isinstance(d, dt.date):
        return d
    return dt.date.fromisoformat(str(d))


def assert_allowed(d) -> dt.date:
    d = as_date(d)
    if d > MAX_ALLOWED_DATE:
        raise IsolationError(
            f"date {d} is after the phase cap {MAX_ALLOWED_DATE}; final-test data are sealed"
        )
    return d


def date_from_filename(name: str) -> dt.date:
    m = _DATE_RE.findall(str(name))
    if not m:
        raise IsolationError(f"cannot parse a date from file name {name!r}; refusing to read")
    # use the last date-like token (the file name, not a directory)
    return dt.date.fromisoformat(m[-1])


def assert_file_allowed(path) -> dt.date:
    return assert_allowed(date_from_filename(path))


def split_of(d) -> str:
    d = as_date(d)
    if DEV_START <= d <= DEV_END:
        return "dev"
    if VAL_START <= d <= VAL_END:
        return "val"
    if FINAL_TEST_START <= d <= FINAL_TEST_END:
        return "test"
    return "excluded"


def days(start, end):
    start, end = as_date(start), as_date(end)
    out = []
    d = start
    while d <= end:
        out.append(d)
        d += dt.timedelta(days=1)
    return out
