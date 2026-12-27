"""Markov-chain estimation and finite-horizon optimal stopping.

Notation: per side, X = bid (sell) or -ask (buy), in ticks.
  p[i, j]  = P(s_{t+delta} = j | s_t = i)
  Gd[i]    = E[X^obs_{t+delta} - X^obs_t | s_t = i]
  GL[i]    = E[X^fill_{t+L}   - X^obs_t | s_t = i]
  V[N, i]  = GL[i]
  V[n, i]  = max(GL[i], C[n, i]),  C[n, i] = Gd[i] + sum_j p[i, j] V[n+1, j]
  stop[n, i] = GL[i] >= C[n, i]  (ties stop); stop[N, :] = True
"""
from __future__ import annotations

import dataclasses

import numpy as np

DECILE_PROBS = np.arange(1, 10) / 10.0


def decile_edges(x: np.ndarray, probs: np.ndarray = DECILE_PROBS) -> np.ndarray:
    """Empirical quantile edges with duplicates merged."""
    if len(x) == 0:
        raise ValueError("no observations for decile edges")
    return np.unique(np.quantile(x, probs))


def discretise(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """State index 0..len(edges); state i holds edges[i-1] < x <= edges[i]."""
    return np.searchsorted(edges, x, side="left").astype(np.int64)


@dataclasses.dataclass
class Chain:
    p: np.ndarray
    Gd: np.ndarray
    GL: np.ndarray
    counts: np.ndarray  # observations per state used for GL

    @property
    def n_states(self) -> int:
        return len(self.GL)


def estimate_chain(s: np.ndarray, x_obs: np.ndarray, x_fill_L: np.ndarray, mask: np.ndarray,
                   n_states: int) -> Chain:
    """Frequency estimates from one day's grid.

    s, x_obs, x_fill_L are grid arrays (same length). mask marks usable grid points.
    Transitions use pairs (k, k+1) with both points usable.
    """
    s = np.asarray(s)
    mask = np.asarray(mask, dtype=bool)
    m_pair = mask[:-1] & mask[1:]
    i0, i1 = s[:-1][m_pair], s[1:][m_pair]
    dx = (x_obs[1:] - x_obs[:-1])[m_pair].astype(np.float64)
    trans = np.zeros((n_states, n_states))
    np.add.at(trans, (i0, i1), 1.0)
    row = trans.sum(axis=1)
    p = np.where(row[:, None] > 0, trans / np.where(row[:, None] > 0, row[:, None], 1.0), 0.0)
    empty = row == 0
    p[empty, empty.nonzero()[0]] = 1.0  # unseen state: absorbing, zero drift
    Gd = np.zeros(n_states)
    np.add.at(Gd, i0, dx)
    Gd = np.where(row > 0, Gd / np.where(row > 0, row, 1.0), 0.0)
    sm = s[mask]
    dL = (x_fill_L - x_obs)[mask].astype(np.float64)
    cnt = np.bincount(sm, minlength=n_states).astype(np.float64)
    GL = np.bincount(sm, weights=dL, minlength=n_states)
    GL = np.where(cnt > 0, GL / np.where(cnt > 0, cnt, 1.0), 0.0)
    return Chain(p=p, Gd=Gd, GL=GL, counts=cnt)


def solve(chain: Chain, N: int) -> tuple[np.ndarray, np.ndarray]:
    """Backward induction. Returns V (N+1, S) and stop (N+1, S) bool."""
    S = chain.n_states
    V = np.empty((N + 1, S))
    stop = np.empty((N + 1, S), dtype=bool)
    V[N] = chain.GL
    stop[N] = True
    for n in range(N - 1, -1, -1):
        C = chain.Gd + chain.p @ V[n + 1]
        stop[n] = chain.GL >= C
        V[n] = np.where(stop[n], chain.GL, C)
    return V, stop


def myopic_stop(chain: Chain, N: int) -> np.ndarray:
    """Baseline B3: stop iff GL >= Gd + p @ GL (one-step look-ahead); stop at N."""
    one = chain.GL >= chain.Gd + chain.p @ chain.GL
    stop = np.tile(one, (N + 1, 1))
    stop[N] = True
    return stop


def threshold_form(stop_row: np.ndarray, side: str) -> bool:
    """True if a stopping set over ordered states has threshold form.

    sell (X = bid): favourable to stop when imbalance is low -> lower set {i <= i*}.
    buy  (X = -ask): stop when imbalance is high -> upper set {i >= i*}.
    Empty and full sets count as threshold form.
    """
    r = np.asarray(stop_row, dtype=bool)
    if side == "buy":
        r = r[::-1]
    # lower set: once False, never True again
    if not r.any():
        return True
    first_false = np.argmin(r) if not r.all() else len(r)
    return not r[first_false:].any()
