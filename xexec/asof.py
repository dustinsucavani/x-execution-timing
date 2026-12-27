"""As-of lookup on a given clock.

asof_index(times, uid, q) returns, for every query time q, the index of the
record with the largest update_id among records whose `times` value is <= q,
or -1 when no such record exists. It does not assume `times` is monotone in
update_id: it sorts by time and keeps a running arg-max of update_id.
"""
from __future__ import annotations

import numpy as np


def asof_index(times: np.ndarray, uid: np.ndarray, q: np.ndarray) -> np.ndarray:
    times = np.asarray(times)
    uid = np.asarray(uid)
    q = np.asarray(q)
    if len(times) == 0:
        return np.full(q.shape, -1, dtype=np.int64)
    order = np.lexsort((uid, times))  # by time, then uid
    t_sorted = times[order]
    u_sorted = uid[order]
    run_max = np.maximum.accumulate(u_sorted)
    pos = np.arange(len(u_sorted))
    is_new_max = u_sorted == run_max  # uids unique => exactly where a new max is set
    best_pos = np.maximum.accumulate(np.where(is_new_max, pos, 0))
    p = np.searchsorted(t_sorted, q, side="right") - 1
    out = np.full(q.shape, -1, dtype=np.int64)
    ok = p >= 0
    out[ok] = order[best_pos[p[ok]]]
    return out


def bad_gap_intervals(times: np.ndarray, max_gap_ms: int) -> tuple[np.ndarray, np.ndarray]:
    """Open intervals (lo, hi) between consecutive sorted times with hi - lo > max_gap_ms,
    plus (-inf, first) and (last, +inf) for out-of-coverage time."""
    t = np.sort(np.asarray(times, dtype=np.int64))
    big = np.iinfo(np.int64).max // 4
    if len(t) == 0:
        return np.array([-big]), np.array([big])
    d = np.diff(t)
    k = np.nonzero(d > max_gap_ms)[0]
    lo = np.concatenate([[-big], t[k], [t[-1]]])
    hi = np.concatenate([[t[0]], t[k + 1], [big]])
    return lo, hi


def overlaps_bad(lo: np.ndarray, hi: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """True where closed interval [a, b] intersects any open interval (lo, hi).
    lo/hi are sorted and disjoint."""
    a = np.asarray(a)
    b = np.asarray(b)
    i = np.searchsorted(hi, a, side="right")  # first gap with hi > a
    i_c = np.minimum(i, len(lo) - 1)
    return (i < len(lo)) & (lo[i_c] < b)
