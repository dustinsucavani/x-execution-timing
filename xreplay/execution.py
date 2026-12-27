"""Latency and fill simulation. The only module that computes fills.

Given an order batch and the step n at which each order was sent:
  decision time  t_dec   = t0 + n * delta
  latency        L, or 2L under BUSY when the trailing 1 s update count at t_dec >= the
                 estimation-day p90
  arrival time   t_arr   = t_dec + latency            (<= t0 + T for latency L)
  fill           the opposite best on the fill clock at t_arr: the record with the largest
                 update_id among records with transaction_time <= t_arr (EVTFILL:
                 event_time <= t_arr); full quantity at that price
  DEPTH          the fraction of Q (in contracts, at the mid seen at t_dec) beyond the
                 displayed opposite quantity fills one tick worse
Fill value X = bid for a sell and -ask for a buy (ticks), minus the DEPTH shortfall.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from .book import DayBook
from .orders import OrderBatch


@dataclasses.dataclass(frozen=True)
class Scenario:
    name: str
    obs_lag_ms: int = 0
    busy: bool = False
    depth: bool = False
    fill_clock: str = "transaction"


SCENARIOS = {
    "BASE": Scenario("BASE"),
    "DEPTH": Scenario("DEPTH", depth=True),
    "BUSY": Scenario("BUSY", busy=True),
    "OBSLAG": Scenario("OBSLAG", obs_lag_ms=50),
    "EVTFILL": Scenario("EVTFILL", fill_clock="event"),
    "PESS": Scenario("PESS", obs_lag_ms=50, busy=True, depth=True),
}


@dataclasses.dataclass
class Fills:
    tau: np.ndarray
    decision_ms: np.ndarray
    latency_ms: np.ndarray
    arrival_ms: np.ndarray
    fill_px: np.ndarray      # opposite best price hit (ticks)
    fill_qty: np.ndarray     # opposite best quantity at arrival (contracts)
    fill_uid: np.ndarray     # update_id of the record hit
    shortfall: np.ndarray    # DEPTH: fraction filled one tick worse
    fill_value: np.ndarray   # X in ticks


class ExecutionSim:
    def __init__(self, book: DayBook, L_ms: int, scenario: Scenario, q_usdt: float = 100.0,
                 busy_threshold: float | None = None):
        if scenario.busy and busy_threshold is None:
            raise ValueError("BUSY needs the estimation-day threshold")
        self.book, self.L, self.sc, self.q, self.busy_thr = book, int(L_ms), scenario, float(q_usdt), busy_threshold

    def execute(self, batch: OrderBatch, side: str, tau: np.ndarray) -> Fills:
        tau = np.asarray(tau, dtype=np.int64)
        if len(tau) != len(batch) or (tau.min(initial=0) < 0) or (tau.max(initial=0) > batch.N):
            raise ValueError("stopping steps outside 0..N")
        kd = batch.k0 + tau
        lat = np.full(len(kd), self.L, dtype=np.int64)
        if self.sc.busy:
            lat = np.where(self.book.update_count_1s()[kd] >= self.busy_thr, 2 * self.L, self.L)
        b1 = self.book.arrays(self.sc.fill_clock, self.L)
        b2 = self.book.arrays(self.sc.fill_clock, 2 * self.L) if self.sc.busy else b1
        two = lat == 2 * self.L
        pick = lambda a1, a2: np.where(two, a2[kd], a1[kd])  # noqa: E731
        if side == "sell":
            px, qty, value = pick(b1.bid, b2.bid), pick(b1.bq, b2.bq), pick(b1.bid, b2.bid).astype(np.float64)
        else:
            px, qty, value = pick(b1.ask, b2.ask), pick(b1.aq, b2.aq), -pick(b1.ask, b2.ask).astype(np.float64)
        short = np.zeros(len(kd))
        if self.sc.depth:
            mid = self.book.grid.mid_price(self.book.tick)[kd]
            qc = self.q / np.where(mid > 0, mid, np.nan)
            short = np.clip(1.0 - qty / qc, 0.0, 1.0)
        t_dec = batch.t0_ms + tau * batch.delta
        return Fills(tau=tau, decision_ms=t_dec, latency_ms=lat, arrival_ms=t_dec + lat, fill_px=px,
                     fill_qty=qty, fill_uid=pick(b1.uid, b2.uid), shortfall=short, fill_value=value - short)

    def value_matrix(self, batch: OrderBatch, side: str) -> np.ndarray:
        """BASE fill value for every step of every order (only for the perfect-foresight oracle)."""
        b = self.book.arrays(self.sc.fill_clock, self.L)
        k = batch.k0[:, None] + np.arange(batch.N + 1)[None, :]
        return b.bid[k].astype(np.float64) if side == "sell" else -b.ask[k].astype(np.float64)
