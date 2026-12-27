"""Synthetic bookTicker days with a known Markov truth (for algorithm validation).

Hidden state h_k in {0..K-1} follows a Markov chain P on the 100 ms grid. Each
step emits one record:
  - imbalance I = (h + 0.5)/K + small uniform noise inside the state's band
    (so decile bins split hidden states without mixing them);
  - spread fixed at 1 tick; bid moves by +1/-1/0 with
    P(+1) = base + mu[h]/2, P(-1) = base - mu[h]/2, so E[dbid | h] = mu[h].
Record clocks: transaction_time = g_k - 3 ms, event_time = g_k - 1 ms, so the
observation at g_k and the fill at g_k + 100 ms see steps k and k+1.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .grid import MS_PER_DAY, day_start_ms


def default_kernel(K: int = 5, stay: float = 0.9) -> np.ndarray:
    """Stochastically monotone, doubly stochastic birth-death kernel.

    Doubly stochastic => uniform stationary law, so empirical deciles split hidden
    states without mixing them (the decile chain is then exactly Markov). A
    non-uniform stationary law makes decile bins lump hidden states and the
    estimated chain is only an approximation."""
    P = np.zeros((K, K))
    for i in range(K):
        for j in (i - 1, i + 1):
            if 0 <= j < K:
                P[i, j] = (1 - stay) / 2
        P[i, i] = 1 - P[i].sum()
    return P


def stationary(P: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    return pi / pi.sum()


def simulate_day(d: dt.date, P: np.ndarray, mu: np.ndarray, base: float = 0.1, seed: int = 0,
                 start_price_ticks: int = 7000, tick: float = 1e-5, delta_ms: int = 100,
                 h0: int | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    K = len(mu)
    n = MS_PER_DAY // delta_ms
    cum = np.cumsum(P, axis=1)
    h = np.empty(n, dtype=np.int64)
    h[0] = rng.integers(K) if h0 is None else h0
    u = rng.random(n)
    for k in range(1, n):
        h[k] = min(int(np.searchsorted(cum[h[k - 1]], u[k], side="right")), K - 1)
    pu = base + mu[h] / 2.0
    pd_ = base - mu[h] / 2.0
    if np.any(pu < 0) or np.any(pd_ < 0) or np.any(pu + pd_ > 1):
        raise ValueError("invalid move probabilities")
    r = rng.random(n)
    step = np.where(r < pu, 1, np.where(r < pu + pd_, -1, 0))
    # move applied between k and k+1 depends on state at k
    bid = start_price_ticks + np.concatenate([[0], np.cumsum(step[:-1])])
    I = (h + 0.1 + 0.8 * rng.random(n)) / K
    tot = 1e6
    g = day_start_ms(d) + np.arange(n, dtype=np.int64) * delta_ms
    df = pd.DataFrame({
        "update_id": np.arange(n, dtype=np.int64) + 10_000_000,
        "best_bid_price": bid * tick,
        "best_bid_qty": I * tot,
        "best_ask_price": (bid + 1) * tick,
        "best_ask_qty": (1 - I) * tot,
        "transaction_time": g - 3,
        "event_time": g - 1,
    })
    # the first record of the day sits before midnight only in time; keep it inside the day
    df.loc[0, ["transaction_time", "event_time"]] = [g[0], g[0]]
    return df


def true_chain_value(P: np.ndarray, mu: np.ndarray, N: int, side: str = "sell", L_steps: int = 1) -> float:
    """Expected savings vs immediate of the optimal policy on the true hidden chain,
    with window start drawn from the stationary distribution. Latency L = L_steps*delta,
    so GL = sum_{m < L_steps} P^m mu."""
    from .dp import Chain, solve
    sgn = 1.0 if side == "sell" else -1.0
    g = sgn * np.asarray(mu, dtype=float)
    GL = np.zeros_like(g)
    Pm = np.eye(len(g))
    for _ in range(L_steps):
        GL += Pm @ g
        Pm = Pm @ P
    ch = Chain(p=P, Gd=g, GL=GL, counts=np.ones(len(mu)))
    V, _ = solve(ch, N)
    pi = stationary(P)
    return float(pi @ (V[0] - ch.GL))
