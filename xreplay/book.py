"""Book data on two clocks, with record indices for the order log.

The observation clock is `event_time` (when the exchange published a record); the
fill clock is `transaction_time` (when the matching engine changed the book). Both
lookups pick the record with the largest update_id among records at or before the
query time, exactly as xexec.grid.DayGrid does; this module also keeps the record
index so that every fill in the order log can name the record it hit.
"""
from __future__ import annotations

import functools
import pathlib

import numpy as np

from xexec.asof import asof_index
from xexec.grid import OBSLAG_MS, Book, DayGrid
from xexec.screening import load_grid


def _same(a: Book, b: Book) -> None:
    """The frozen DayGrid lookup and this module's lookup must agree exactly."""
    for f in ("bid", "ask", "bq", "aq", "found"):
        if not np.array_equal(getattr(a, f), getattr(b, f)):
            raise AssertionError(f"book lookup mismatch in {f}")


class BookArrays:
    """Book values on one clock at the day's grid times plus an offset.

    bid/ask/bq/aq/found are shared with the frozen DayGrid's own cached Book for the same
    lookup (no second copy); uid/et/tt/imb are computed on first use."""

    def __init__(self, rec, idx: np.ndarray, book):
        self._rec = rec
        self.idx = idx
        self.bid, self.ask, self.bq, self.aq, self.found = book.bid, book.ask, book.bq, book.aq, book.found

    def _take(self, a):
        return np.where(self.found, a[np.where(self.found, self.idx, 0)], -1)

    @functools.cached_property
    def uid(self) -> np.ndarray:   # update_id of the record (-1 if none)
        return self._take(self._rec.uid)

    @functools.cached_property
    def et(self) -> np.ndarray:    # event_time of the record (ms)
        return self._take(self._rec.et)

    @functools.cached_property
    def tt(self) -> np.ndarray:    # transaction_time of the record (ms)
        return self._take(self._rec.tt)

    @functools.cached_property
    def imb(self) -> np.ndarray:
        tot = self.bq + self.aq
        return np.where(tot > 0, self.bq / np.where(tot > 0, tot, 1.0), 0.5)

    @property
    def crossed(self) -> np.ndarray:
        return (self.bid >= self.ask) | ~self.found


class DayBook:
    """One contract-day. Wraps the frozen DayGrid (used by the estimation code)."""

    def __init__(self, grid: DayGrid, symbol: str, tick: float, info: dict | None = None):
        self.grid = grid
        self.rec = grid.rec
        self.symbol = symbol
        self.tick = float(tick)
        self.info = dict(info or {})
        self.date = grid.date
        self.start = grid.start
        self.delta = grid.delta
        self.g = grid.g
        self._arr: dict[tuple[str, int], BookArrays] = {}
        self._cnt: np.ndarray | None = None

    @classmethod
    def load(cls, path, symbol: str, ref_tick: float) -> "DayBook":
        grid, info = load_grid(pathlib.Path(path), ref_tick)
        return cls(grid, symbol, info["tick_inferred"], info)

    def arrays(self, clock: str, offset_ms: int) -> BookArrays:
        """Book on `clock` ('event' or 'transaction') at grid time + offset_ms."""
        key = (clock, int(offset_ms))
        if key not in self._arr:
            r = self.rec
            times = r.et if clock == "event" else r.tt
            idx = asof_index(times, r.uid, self.g + int(offset_ms))
            found = idx >= 0
            j = np.where(found, idx, 0)  # same fallback as DayGrid.lookup
            book = Book(r.bid[j], r.ask[j], r.bq[j], r.aq[j], found)
            g = self.grid
            # share arrays with the DayGrid caches used by the frozen estimation code
            if key == ("event", 0):
                _same(g.obs, book)
                book = g.obs
            elif clock == "event" and offset_ms == -OBSLAG_MS:
                if g._obs_lag is None:
                    g._obs_lag = book
                _same(g._obs_lag, book)
                book = g._obs_lag
            elif offset_ms > 0:
                fk = (clock, int(offset_ms))
                if fk not in g._fill:
                    g._fill[fk] = book
                _same(g._fill[fk], book)
                book = g._fill[fk]
            self._arr[key] = BookArrays(r, idx, book)
        return self._arr[key]

    def observed(self, lag_ms: int = 0) -> BookArrays:
        """What a trader has seen at each grid time: records published by grid time - lag."""
        return self.arrays("event", -int(lag_ms))

    def update_count_1s(self) -> np.ndarray:
        if self._cnt is None:
            self._cnt = self.grid.update_count_1s()
        return self._cnt

    def mid_ticks(self) -> np.ndarray:
        o = self.observed(0)
        return 0.5 * (o.bid + o.ask).astype(np.float64)

    def rel_tick_bp(self) -> float:
        """Reference price for bp conversion: 1e4 * mean over uncrossed grid points of 1/mid_ticks."""
        o = self.observed(0)
        ok = ~o.crossed
        return float(1e4 * np.mean(1.0 / (0.5 * (o.bid[ok] + o.ask[ok]).astype(np.float64))))
