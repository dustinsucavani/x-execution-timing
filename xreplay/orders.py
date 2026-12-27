"""The fixed batch of orders and the two order samples.

One order per aligned window [t0, t0 + T) and per side; order_id = window index m.
  S0  archived rule: uses information up to t0 + T + L.
  S1  ex-ante rule: only information available at t0.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from xexec.asof import bad_gap_intervals, overlaps_bad
from xexec.grid import FUNDING_BUFFER_MS, FUNDING_HOURS, MAX_WINDOW_GAP_MS, MS_PER_DAY, WINDOW_PRE_MS

from .book import DayBook

SAMPLES = ("S0", "S1")


@dataclasses.dataclass(frozen=True)
class OrderBatch:
    symbol: str
    date: object
    T_ms: int
    L_ms: int
    N: int
    delta: int
    sample: str
    order_id: np.ndarray  # window index m
    k0: np.ndarray        # grid index of t0
    t0_ms: np.ndarray

    def __len__(self) -> int:
        return len(self.k0)


def n_decisions(T_ms: int, L_ms: int, delta: int = 100) -> int:
    """Decision steps n = 0..N with arrival t0 + n*delta + L <= t0 + T (deadline on arrival)."""
    return (T_ms - L_ms) // delta


def all_windows(book: DayBook, T_ms: int) -> np.ndarray:
    return book.grid.window_starts(T_ms)


def funding_mask(book: DayBook, k0: np.ndarray, T_ms: int) -> np.ndarray:
    t0 = book.g[k0]
    fund = np.zeros(len(k0), dtype=bool)
    for day_off in (0, 1):
        for h in FUNDING_HOURS:
            S = book.start + day_off * MS_PER_DAY + h * 3_600_000
            fund |= (t0 <= S + FUNDING_BUFFER_MS) & (t0 + T_ms > S - FUNDING_BUFFER_MS)
    return fund


def archived_valid(book: DayBook, T_ms: int, L_ms: int) -> tuple[np.ndarray, np.ndarray]:
    """S0: the frozen rule, computed by the frozen code."""
    k0, valid, _ = book.grid.window_valid(T_ms, L_ms)
    return k0, valid


def exante_valid(book: DayBook, T_ms: int) -> tuple[np.ndarray, dict]:
    """S1: funding calendar, observed book at t0 present and uncrossed, last published
    record <= 2 s old, no completed published-record gap > 2 s ending in (t0 - 1 s, t0]."""
    k0 = all_windows(book, T_ms)
    t0 = book.g[k0]
    fund = funding_mask(book, k0, T_ms)
    o = book.observed(0)
    found = o.found[k0]
    crossed = o.crossed[k0]
    age = np.where(found, t0 - o.et[k0], np.iinfo(np.int64).max)
    stale = age > MAX_WINDOW_GAP_MS
    et = np.sort(book.rec.et)
    d = np.diff(et)
    hi = et[1:][d > MAX_WINDOW_GAP_MS]  # end of each completed gap (sorted)
    n_gap = np.searchsorted(hi, t0, side="right") - np.searchsorted(hi, t0 - WINDOW_PRE_MS, side="right")
    past_gap = n_gap > 0
    valid = ~fund & ~crossed & ~stale & ~past_gap
    info = {"n_windows": int(len(k0)), "n_valid": int(valid.sum()), "excl_funding": int(fund.sum()),
            "excl_crossed_or_missing_at_t0": int((~fund & crossed).sum()),
            "excl_stale_at_t0": int((~fund & ~crossed & stale).sum()),
            "excl_past_gap": int((~fund & ~crossed & ~stale & past_gap).sum())}
    return valid, info


def make_batch(book: DayBook, T_ms: int, L_ms: int, sample: str) -> OrderBatch:
    steps = T_ms // book.delta
    if sample == "S0":
        k0, valid = archived_valid(book, T_ms, L_ms)
    elif sample == "S1":
        k0 = all_windows(book, T_ms)
        valid, _ = exante_valid(book, T_ms)
    else:
        raise ValueError(f"unknown sample {sample}")
    k = k0[valid]
    return OrderBatch(symbol=book.symbol, date=book.date, T_ms=T_ms, L_ms=L_ms,
                      N=n_decisions(T_ms, L_ms, book.delta), delta=book.delta, sample=sample,
                      order_id=(k // steps).astype(np.int64), k0=k, t0_ms=book.g[k])


def orders_table(book: DayBook, T_ms: int, L_list) -> pd.DataFrame:
    """Every window of the day with its sample membership and the reasons it is excluded."""
    steps = T_ms // book.delta
    k0 = all_windows(book, T_ms)
    t0 = book.g[k0]
    df = pd.DataFrame({"order_id": (k0 // steps).astype(np.int32), "t0_ms": t0,
                       "deadline_ms": t0 + T_ms})
    s1, _ = exante_valid(book, T_ms)
    df["in_S1"] = s1
    fund = funding_mask(book, k0, T_ms)
    for L in L_list:
        _, v = archived_valid(book, T_ms, L)
        df[f"in_S0_L{L}"] = v
    # why S0 (L = 100 ms) drops a window that S1 keeps: future gap or future crossed book
    L = 100
    a, b = t0 - WINDOW_PRE_MS, t0 + T_ms + L
    bad_et = bad_gap_intervals(book.rec.et, MAX_WINDOW_GAP_MS)
    bad_tt = bad_gap_intervals(book.rec.tt, MAX_WINDOW_GAP_MS)
    df["gap_in_window_L100"] = overlaps_bad(*bad_et, a, b) | overlaps_bad(*bad_tt, a, b)
    N = n_decisions(T_ms, L, book.delta)
    obs_x = book.grid.obs.crossed[k0[:, None] + np.arange(steps)[None, :]].any(axis=1)
    fill_x = book.grid.fill(L).crossed[k0[:, None] + np.arange(N + 1)[None, :]].any(axis=1)
    df["crossed_in_window_L100"] = obs_x | fill_x
    df["funding"] = fund
    return df
