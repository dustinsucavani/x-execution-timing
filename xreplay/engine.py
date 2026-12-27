"""Drive a policy step by step over an order batch.

At step n the policy receives an ObsStep built from copies of the observed book at the
orders' decision times t0 + n * delta. It never sees later steps, the fill clock, or
any fill. Orders not sent by step N are sent at N.
"""
from __future__ import annotations

import numpy as np

from .book import DayBook
from .orders import OrderBatch
from .policies import ObsStep, Policy, StartContext


def observation_step(book: DayBook, batch: OrderBatch, n: int, lag_ms: int = 0) -> ObsStep:
    o = book.observed(lag_ms)
    k = batch.k0 + n
    return ObsStep(n=n, N=batch.N, t_ms=book.g[k].copy(), bid=o.bid[k], ask=o.ask[k], bq=o.bq[k], aq=o.aq[k],
                   imb=o.imb[k], last_event_ms=o.et[k])


def run_policy(policy: Policy, book: DayBook, batch: OrderBatch, side: str, lag_ms: int = 0) -> np.ndarray:
    """Returns tau: the step at which each order is sent."""
    policy.start(StartContext(symbol=book.symbol, date=book.date, side=side, T_ms=batch.T_ms,
                              L_ms=batch.L_ms, N=batch.N, n_orders=len(batch)))
    tau = np.full(len(batch), batch.N, dtype=np.int64)
    active = np.ones(len(batch), dtype=bool)
    o = book.observed(lag_ms)
    imb = o.imb
    for n in range(batch.N + 1):
        if not active.any():
            break
        k = batch.k0 + n
        step = ObsStep(n=n, N=batch.N, t_ms=book.g[k], bid=o.bid[k], ask=o.ask[k], bq=o.bq[k], aq=o.aq[k],
                       imb=imb[k], last_event_ms=o.et[k])
        send = np.asarray(policy.decide(step), dtype=bool)
        if send.shape != (len(batch),):
            raise ValueError(f"{policy.name}: decide() must return one bool per order")
        if n == batch.N:
            send = np.ones(len(batch), dtype=bool)
        new = active & send
        tau[new] = n
        active &= ~send
    return tau
