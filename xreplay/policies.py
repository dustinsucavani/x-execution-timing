"""Execution policies: SEND or WAIT at each decision step.

Contract between a policy and the engine:
  fit(ctx)       optional; ctx.est is the PREVIOUS day (all of it may be used).
  start(ctx)     the replay batch is about to start; ctx holds only metadata
                 (symbol, date, side, number of orders, N), no market data.
  decide(step)   step n of every order in the batch; returns a bool array (True = SEND).
                 `step` holds copies of the book published at or before the decision
                 time t_n (on the OBSLAG scenario, at or before t_n - 50 ms). A policy is
                 never given the replay day's book object, the fill clock or any fill.
The engine forces SEND at n = N. To add a policy, subclass Policy here or anywhere
else; nothing in execution, orderlog or evaluate changes.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from xexec import dp, replay
from xexec.pipeline import _b2_choose, _seed, side_values

from .book import DayBook


@dataclasses.dataclass(frozen=True)
class FitContext:
    est: DayBook
    side: str
    T_ms: int
    L_ms: int
    N: int


@dataclasses.dataclass(frozen=True)
class StartContext:
    symbol: str
    date: object
    side: str
    T_ms: int
    L_ms: int
    N: int
    n_orders: int


@dataclasses.dataclass(frozen=True)
class ObsStep:
    n: int
    N: int
    t_ms: np.ndarray           # decision time of each order
    bid: np.ndarray            # observed best bid (ticks)
    ask: np.ndarray
    bq: np.ndarray
    aq: np.ndarray
    imb: np.ndarray            # bq / (bq + aq)
    last_event_ms: np.ndarray  # event_time of the observed record (always <= t_ms)


class Policy:
    name = "policy"

    def fit(self, ctx: FitContext) -> None:  # noqa: B027 - optional hook
        pass

    def start(self, ctx: StartContext) -> None:  # noqa: B027 - optional hook
        pass

    def decide(self, step: ObsStep) -> np.ndarray:
        raise NotImplementedError


class Immediate(Policy):
    name = "immediate"

    def decide(self, step):
        return np.ones(len(step.t_ms), dtype=bool)


class FixedWait(Policy):
    """Send at step k (or at N if k > N), whatever the book shows."""

    def __init__(self, k: int):
        self.k = int(k)
        self.name = f"fixed_wait_{self.k}"

    def decide(self, step):
        return np.full(len(step.t_ms), step.n >= min(self.k, step.N), dtype=bool)


class StaticThreshold(Policy):
    """Sell when I <= theta_sell; buy when I >= theta_buy. Fixed thresholds (tests, examples)."""
    name = "static_threshold"

    def __init__(self, theta_sell: float, theta_buy: float):
        self.theta = {"sell": float(theta_sell), "buy": float(theta_buy)}
        self.side = None

    def start(self, ctx):
        self.side = ctx.side

    def decide(self, step):
        th = self.theta[self.side]
        return step.imb <= th if self.side == "sell" else step.imb >= th


class Threshold(Policy):
    """Archived baseline B2: one threshold on I, chosen on the previous day to maximise
    that day's replay savings over the quantiles 0.05..0.50 (mirrored for buys)."""
    name = "threshold"

    def __init__(self):
        self.theta = None
        self.side = None

    def fit(self, ctx):
        est, N = ctx.est.grid, ctx.N
        mask_e = est.point_mask(ctx.T_ms, ctx.L_ms)
        k0e, vale, _ = est.window_valid(ctx.T_ms, ctx.L_ms)
        k0e = k0e[vale]
        Ie = replay.window_matrix(est.imb, k0e, N)
        Xfe = replay.window_matrix(side_values(est.fill(ctx.L_ms), ctx.side), k0e, N)
        self.theta = _b2_choose(Ie, Xfe, est.imb[mask_e], ctx.side)
        self.side = ctx.side

    def decide(self, step):
        return step.imb <= self.theta if self.side == "sell" else step.imb >= self.theta


class DPPolicy(Policy):
    """Stoikov-Waeber DP on imbalance deciles, estimated on the previous day."""
    name = "dp"

    def __init__(self, myopic: bool = False):
        self.myopic = myopic
        self.name = "myopic" if myopic else "dp"

    def fit(self, ctx):
        est, N = ctx.est.grid, ctx.N
        mask_e = est.point_mask(ctx.T_ms, ctx.L_ms)
        self.edges = dp.decile_edges(est.imb[mask_e])
        S_est = dp.discretise(est.imb, self.edges)
        self.chain = dp.estimate_chain(S_est, side_values(est.obs, ctx.side),
                                       side_values(est.fill(ctx.L_ms), ctx.side), mask_e, len(self.edges) + 1)
        self.V, stop = dp.solve(self.chain, N)
        self.stop = dp.myopic_stop(self.chain, N) if self.myopic else stop
        self.N = N

    def state(self, imb: np.ndarray) -> np.ndarray:
        return dp.discretise(imb, self.edges)

    def decide(self, step):
        return self.stop[step.n, self.state(step.imb)]

    def explain(self, n: int, imb: float) -> dict:
        """Why SEND or WAIT: value of sending now vs expected value of waiting one more step."""
        s = int(self.state(np.array([imb]))[0])
        send = float(self.chain.GL[s])
        cont = float(self.chain.Gd[s] + self.chain.p[s] @ self.V[n + 1]) if n < self.N else float("nan")
        return {"state": s, "n_states": len(self.edges) + 1, "send_value": send, "continue_value": cont,
                "stop": bool(self.stop[n, s])}

    def predicted_saving(self, imb0: np.ndarray) -> np.ndarray:
        s0 = self.state(imb0)
        return self.V[0, s0] - self.chain.GL[s0]


class Scheduled(Policy):
    """Send at a step fixed in advance for each order (placebos)."""

    def __init__(self, taus: np.ndarray, name: str):
        self.taus = np.asarray(taus, dtype=np.int64)
        self.name = name

    def decide(self, step):
        return self.taus == step.n


class RandomUniform(Policy):
    """Archived placebo B1: n uniform on 0..N with the archived seed."""
    name = "random"

    def start(self, ctx):
        self.taus = replay.random_tau(ctx.n_orders, ctx.N, _seed(ctx.symbol, ctx.date, ctx.T_ms, ctx.L_ms, ctx.side))

    def decide(self, step):
        return self.taus == step.n


def shuffled_taus(taus: np.ndarray, symbol: str, date, T_ms: int, L_ms: int, side: str, sample: str) -> np.ndarray:
    """Post-hoc diagnostic: DP's stopping steps permuted across the day's orders."""
    rng = np.random.default_rng(_seed("dp_shuffle", sample, symbol, date, T_ms, L_ms, side))
    return rng.permutation(np.asarray(taus))
