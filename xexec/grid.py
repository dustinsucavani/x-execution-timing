"""Day grid construction.

All prices are integer ticks. Grid index k corresponds to time day_start + k*delta.
Observation arrays use the event_time clock; fill arrays use the transaction_time
clock (EVTFILL scenario: event_time clock).
"""
from __future__ import annotations

import dataclasses
import datetime as dt

import numpy as np
import pandas as pd

from .asof import asof_index, bad_gap_intervals, overlaps_bad
from .ticks import to_ticks

MS_PER_DAY = 86_400_000
FUNDING_HOURS = (0, 8, 16)
FUNDING_BUFFER_MS = 60_000
WINDOW_PRE_MS = 1_000
MAX_WINDOW_GAP_MS = 2_000
BAD_DAY_GAP_MS = 60_000
BAD_DAY_EDGE_MS = 60_000
OBSLAG_MS = 50
BUSY_LOOKBACK_MS = 1_000


def day_start_ms(d: dt.date) -> int:
    return int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp() * 1000)


@dataclasses.dataclass
class Book:
    """Book values looked up on some clock at some query times."""
    bid: np.ndarray  # int ticks
    ask: np.ndarray
    bq: np.ndarray   # contracts
    aq: np.ndarray
    found: np.ndarray  # bool: a record existed at or before the query time

    @property
    def crossed(self) -> np.ndarray:
        return (self.bid >= self.ask) | ~self.found


@dataclasses.dataclass
class Records:
    uid: np.ndarray
    et: np.ndarray
    tt: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    bq: np.ndarray
    aq: np.ndarray

    @classmethod
    def from_frame(cls, df: pd.DataFrame, tick: float) -> tuple["Records", int]:
        bid, off_b = to_ticks(df["best_bid_price"].to_numpy(), tick)
        ask, off_a = to_ticks(df["best_ask_price"].to_numpy(), tick)
        return cls(
            uid=df["update_id"].to_numpy(np.int64), et=df["event_time"].to_numpy(np.int64),
            tt=df["transaction_time"].to_numpy(np.int64), bid=bid, ask=ask,
            bq=df["best_bid_qty"].to_numpy(np.float64), aq=df["best_ask_qty"].to_numpy(np.float64),
        ), off_b + off_a

    def lookup(self, clock: str, q: np.ndarray) -> Book:
        times = self.et if clock == "event" else self.tt
        idx = asof_index(times, self.uid, q)
        found = idx >= 0
        j = np.where(found, idx, 0)
        return Book(self.bid[j], self.ask[j], self.bq[j], self.aq[j], found)


def day_quality(rec: Records, d: dt.date) -> dict:
    s = day_start_ms(d)
    et = np.sort(rec.et)
    gaps = np.diff(et) if len(et) > 1 else np.array([MS_PER_DAY])
    first, last = (int(et[0] - s), int(s + MS_PER_DAY - et[-1])) if len(et) else (MS_PER_DAY, MS_PER_DAY)
    max_gap = int(gaps.max()) if len(gaps) else MS_PER_DAY
    bad = first > BAD_DAY_EDGE_MS or last > BAD_DAY_EDGE_MS or max_gap > BAD_DAY_GAP_MS
    return {"first_offset_ms": first, "last_offset_ms": last, "max_gap_ms": max_gap, "bad_day": bool(bad)}


class DayGrid:
    """Grid arrays for one contract-day, with lazily computed fill books per latency."""

    def __init__(self, rec: Records, d: dt.date, delta_ms: int = 100):
        self.rec = rec
        self.date = d
        self.delta = delta_ms
        self.start = day_start_ms(d)
        self.n = MS_PER_DAY // delta_ms
        self.g = self.start + np.arange(self.n, dtype=np.int64) * delta_ms
        self.obs = rec.lookup("event", self.g)
        tot = self.obs.bq + self.obs.aq
        self.imb = np.where(tot > 0, self.obs.bq / np.where(tot > 0, tot, 1.0), 0.5)
        self._fill: dict[tuple[str, int], Book] = {}
        self._obs_lag: Book | None = None
        self._bad: dict[int, tuple] = {}

    def _bad_intervals(self, max_gap_ms: int):
        if max_gap_ms not in self._bad:
            self._bad[max_gap_ms] = (bad_gap_intervals(self.rec.et, max_gap_ms),
                                     bad_gap_intervals(self.rec.tt, max_gap_ms))
        return self._bad[max_gap_ms]

    # ---- lookups -------------------------------------------------------
    def fill(self, L_ms: int, clock: str = "transaction") -> Book:
        key = (clock, int(L_ms))
        if key not in self._fill:
            self._fill[key] = self.rec.lookup(clock, self.g + int(L_ms))
        return self._fill[key]

    def obs_lag(self) -> Book:
        if self._obs_lag is None:
            self._obs_lag = self.rec.lookup("event", self.g - OBSLAG_MS)
        return self._obs_lag

    def imb_lag(self) -> np.ndarray:
        b = self.obs_lag()
        tot = b.bq + b.aq
        return np.where(tot > 0, b.bq / np.where(tot > 0, tot, 1.0), 0.5)

    def update_count_1s(self) -> np.ndarray:
        """Number of records with event_time in (g - 1000, g]."""
        et = np.sort(self.rec.et)
        return np.searchsorted(et, self.g, side="right") - np.searchsorted(et, self.g - BUSY_LOOKBACK_MS, side="right")

    def mid_price(self, tick: float) -> np.ndarray:
        return 0.5 * (self.obs.bid + self.obs.ask) * tick

    # ---- windows -------------------------------------------------------
    def window_starts(self, T_ms: int) -> np.ndarray:
        """Grid indices of aligned non-overlapping window starts."""
        step = T_ms // self.delta
        return np.arange(0, self.n - step + 1, step, dtype=np.int64)

    def n_decisions(self, T_ms: int, L_ms: int) -> int:
        """N such that decision steps are n = 0..N (N+1 points)."""
        return (T_ms - L_ms) // self.delta

    def window_valid(self, T_ms: int, L_ms: int, max_gap_ms: int = MAX_WINDOW_GAP_MS) -> tuple[np.ndarray, np.ndarray, dict]:
        """Frozen rule: max_gap_ms = 2000. Other values are used only for
        the GAP60 sensitivity and never for estimation or the H1 label."""
        k0 = self.window_starts(T_ms)
        t0 = self.g[k0]
        a = t0 - WINDOW_PRE_MS
        b = t0 + T_ms + L_ms
        bad_et, bad_tt = self._bad_intervals(max_gap_ms)
        ok_gap = ~overlaps_bad(*bad_et, a, b) & ~overlaps_bad(*bad_tt, a, b)
        # funding buffer
        fund = np.zeros(len(k0), dtype=bool)
        for day_off in (0, 1):
            for h in FUNDING_HOURS:
                S = self.start + day_off * MS_PER_DAY + h * 3_600_000
                # window [t0, t0+T) is half-open; buffer [S-B, S+B] is closed
                fund |= (t0 <= S + FUNDING_BUFFER_MS) & (t0 + T_ms > S - FUNDING_BUFFER_MS)
        steps = T_ms // self.delta
        N = self.n_decisions(T_ms, L_ms)
        obs_idx = k0[:, None] + np.arange(steps)[None, :]
        crossed_obs = self.obs.crossed[obs_idx].any(axis=1)
        f = self.fill(L_ms)
        fill_idx = k0[:, None] + np.arange(N + 1)[None, :]
        crossed_fill = f.crossed[fill_idx].any(axis=1)
        valid = ok_gap & ~fund & ~crossed_obs & ~crossed_fill
        info = {
            "n_windows": int(len(k0)), "n_valid": int(valid.sum()),
            "excl_gap": int((~ok_gap).sum()), "excl_funding": int(fund.sum()),
            "excl_crossed": int((ok_gap & ~fund & (crossed_obs | crossed_fill)).sum()),
        }
        return k0, valid, info

    def point_mask(self, T_ms: int, L_ms: int) -> np.ndarray:
        """Grid points lying in valid windows (used for estimation)."""
        k0, valid, _ = self.window_valid(T_ms, L_ms)
        steps = T_ms // self.delta
        m = np.zeros(self.n, dtype=bool)
        idx = (k0[valid][:, None] + np.arange(steps)[None, :]).ravel()
        m[idx] = True
        return m
