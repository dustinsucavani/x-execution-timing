"""Historical tick inference."""
from __future__ import annotations

import numpy as np


def _positive_spreads(bid, ask) -> np.ndarray:
    s = np.asarray(ask, dtype=np.float64) - np.asarray(bid, dtype=np.float64)
    return s[s > 0]


def infer_tick(bid: np.ndarray, ask: np.ndarray) -> float:
    """Modal positive spread, snapped to 10 significant digits.

    The mode is used instead of the minimum positive spread, which a
    single off-grid quote breaks (seen on BTCUSDT asks). The mode equals the minimum
    on every large-tick screening day.
    """
    s = _positive_spreads(bid, ask)
    if len(s) == 0:
        raise ValueError("no positive spread; cannot infer tick")
    vals, cnt = np.unique(np.round(s, 12), return_counts=True)
    return float(f"{float(vals[np.argmax(cnt)]):.10g}")


def min_positive_spread(bid: np.ndarray, ask: np.ndarray) -> float:
    s = _positive_spreads(bid, ask)
    return float(f"{float(np.min(s)):.10g}") if len(s) else float("nan")


def to_ticks(price: np.ndarray, tick: float, tol: float = 1e-4) -> tuple[np.ndarray, int]:
    """Convert prices to integer ticks. Returns (ticks, n_off_grid) where n_off_grid
    counts prices that are not an integer multiple of `tick` within `tol` ticks."""
    x = np.asarray(price, dtype=np.float64) / tick
    r = np.rint(x)
    off = np.abs(x - r) > tol
    return r.astype(np.int64), int(off.sum())


def tick_report(bid: np.ndarray, ask: np.ndarray, ref_tick: float | None) -> dict:
    t = infer_tick(bid, ask)
    _, off_b = to_ticks(bid, t)
    _, off_a = to_ticks(ask, t)
    return {
        "tick_inferred": t,
        "min_positive_spread": min_positive_spread(bid, ask),
        "n_off_grid": off_b + off_a,
        "n_off_grid_bid": off_b,
        "n_off_grid_ask": off_a,
        "matches_ref": None if ref_tick is None else bool(abs(t - ref_tick) <= 1e-9 * max(ref_tick, 1e-12)),
    }
