"""Latency-fill replay.

Inputs are matrices over windows w (rows) and decision steps n = 0..N (columns):
  S[w, n]   state observed at decision time t0 + n*delta
  Xf[w, n]  per-side fill value X^fill at t0 + n*delta + L (ticks)
  Xo[w, n]  per-side observed value at decision time (ticks)
A stopping rule is a boolean table stop[n, s] (column N forced True) or any
boolean matrix M[w, n]; tau[w] = first n with M[w, n].
Savings vs immediate = Xf[w, tau] - Xf[w, 0].
"""
from __future__ import annotations

import numpy as np


def window_matrix(arr: np.ndarray, k0: np.ndarray, N: int) -> np.ndarray:
    return arr[k0[:, None] + np.arange(N + 1)[None, :]]


def first_true(M: np.ndarray) -> np.ndarray:
    M = np.array(M, dtype=bool, copy=True)
    M[:, -1] = True
    return np.argmax(M, axis=1)


def tau_from_table(stop: np.ndarray, S: np.ndarray) -> np.ndarray:
    N = S.shape[1] - 1
    if stop.shape[0] != N + 1:
        raise ValueError("stop table horizon does not match window matrix")
    M = stop[np.arange(N + 1)[None, :], S]
    return first_true(M)


def take(X: np.ndarray, tau: np.ndarray) -> np.ndarray:
    return X[np.arange(X.shape[0]), tau]


def savings(Xf: np.ndarray, tau: np.ndarray) -> np.ndarray:
    return take(Xf, tau) - Xf[:, 0]


def perfect_foresight(Xf: np.ndarray) -> np.ndarray:
    return Xf.max(axis=1) - Xf[:, 0]


def random_tau(n_windows: int, N: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, N + 1, size=n_windows)


def adverse_rate(Xf: np.ndarray, Xo: np.ndarray, tau: np.ndarray) -> tuple[float, int]:
    """Among orders sent at n > 0: share with fill value worse than the value
    observed at decision time (CJS miss rate for a no-discretion limit order)."""
    late = tau > 0
    if not late.any():
        return float("nan"), 0
    worse = take(Xf, tau)[late] < take(Xo, tau)[late]
    return float(worse.mean()), int(late.sum())


def depth_adjusted(Xf: np.ndarray, opp_qty: np.ndarray, q_contracts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """DEPTH scenario: the shortfall fraction of the order fills one tick worse.
    Returns (adjusted Xf, shortfall indicator)."""
    short = np.clip(1.0 - opp_qty / q_contracts, 0.0, 1.0)
    return Xf - short, short > 0
