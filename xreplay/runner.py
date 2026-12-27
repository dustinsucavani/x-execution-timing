"""One replay day: fit on day k, build the order batches of day k + 1, run every policy
through the same execution code, and return the order log plus a day summary.

Configurations:
  S0|L100|BASE         all policies, placebos and the perfect-foresight oracle (rich log)
  S1|L100|BASE         main policies, DP-timing shuffle and the oracle      (rich log)
  S0|L100|<scenario>   main policies under DEPTH, BUSY, OBSLAG, EVTFILL, PESS
  S0|L<L>|BASE         main policies and the oracle, L in the latency grid
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import orderlog
from .book import DayBook
from .engine import run_policy
from .execution import SCENARIOS, ExecutionSim
from .orders import make_batch, n_decisions, orders_table
from .policies import (DPPolicy, FitContext, FixedWait, Immediate, RandomUniform, Scheduled, Threshold,
                       shuffled_taus)

T_MS = 10_000
H1_L = 100
L_GRID = (10, 50, 100, 200, 500, 1000)
FW_MAIN = 50
FW_CURVE = (10, 25, 50, 75, 99)
SIDES = ("sell", "buy")
RICH_CONFIGS = (orderlog.config_name("S0", H1_L, "BASE"), orderlog.config_name("S1", H1_L, "BASE"))
SENS_SCENARIOS = ("DEPTH", "BUSY", "OBSLAG", "EVTFILL", "PESS")


def _seen(book: DayBook, batch, tau, side, lag):
    o = book.observed(lag)
    k = batch.k0 + tau
    return o.imb[k], (o.bid[k] if side == "sell" else o.ask[k])


def _run(book, batch, side, policy, ex, sc, config, logs, name=None):
    tau = run_policy(policy, book, batch, side, lag_ms=sc.obs_lag_ms)
    f = ex.execute(batch, side, tau)
    imb, px = _seen(book, batch, tau, side, sc.obs_lag_ms)
    logs.append(orderlog.rows(config, name or policy.name, side, batch, f, imb, px))
    return tau


def _oracle(book, batch, side, ex, config, logs):
    X = ex.value_matrix(batch, side)
    tau = np.argmax(X, axis=1)
    f = ex.execute(batch, side, tau)
    imb, px = _seen(book, batch, tau, side, 0)
    logs.append(orderlog.rows(config, "oracle", side, batch, f, imb, px))


def process_pair(est: DayBook, rep: DayBook, q_usdt: float = 100.0, T_ms: int = T_MS,
                 l_grid=L_GRID, scenarios: bool = True, s1: bool = True):
    logs: list[pd.DataFrame] = []
    summ = {"symbol": rep.symbol, "replay_date": rep.date.isoformat(), "est_date": est.date.isoformat(),
            "tick": rep.tick, "rel_tick_bp": rep.rel_tick_bp(), "cells": {}}
    busy_thr = float(np.quantile(est.update_count_1s(), 0.9))
    summ["busy_threshold_est_p90"] = busy_thr
    for L in l_grid:
        N = n_decisions(T_ms, L, rep.delta)
        b0 = make_batch(rep, T_ms, L, "S0")
        cell = {"N": N, "n_S0": len(b0)}
        for side in SIDES:
            ctx = FitContext(est=est, side=side, T_ms=T_ms, L_ms=L, N=N)
            dpp, thr = DPPolicy(), Threshold()
            dpp.fit(ctx)
            thr.fit(ctx)
            cell[f"{side}_theta"] = thr.theta
            cell["n_states"] = len(dpp.edges) + 1
            if len(b0):
                cell[f"{side}_pred_mean"] = float(np.mean(dpp.predicted_saving(rep.observed(0).imb[b0.k0])))
            main = [Immediate(), FixedWait(FW_MAIN), thr, dpp]
            base = SCENARIOS["BASE"]
            ex = ExecutionSim(rep, L, base, q_usdt)
            cfg = orderlog.config_name("S0", L, "BASE")
            if L == H1_L:
                myo = DPPolicy(myopic=True)
                myo.fit(ctx)
                extra = [FixedWait(k) for k in FW_CURVE if k != FW_MAIN] + [RandomUniform(), myo]
                for p in main + extra:
                    tau = _run(rep, b0, side, p, ex, base, cfg, logs)
                    if p is dpp:
                        dp_tau = tau
                if len(b0):
                    sh = shuffled_taus(dp_tau, rep.symbol, rep.date, T_ms, L, side, "S0")
                    _run(rep, b0, side, Scheduled(sh, "dp_shuffle"), ex, base, cfg, logs)
                _oracle(rep, b0, side, ex, cfg, logs)
                if scenarios:
                    for scn in SENS_SCENARIOS:
                        sc = SCENARIOS[scn]
                        exs = ExecutionSim(rep, L, sc, q_usdt, busy_thr)
                        for p in main:
                            _run(rep, b0, side, p, exs, sc, orderlog.config_name("S0", L, scn), logs)
                if s1:
                    b1 = make_batch(rep, T_ms, L, "S1")
                    cell["n_S1"] = len(b1)
                    cfg1 = orderlog.config_name("S1", L, "BASE")
                    for p in main:
                        tau = _run(rep, b1, side, p, ex, base, cfg1, logs)
                        if p is dpp:
                            dp_tau1 = tau
                    if len(b1):
                        sh = shuffled_taus(dp_tau1, rep.symbol, rep.date, T_ms, L, side, "S1")
                        _run(rep, b1, side, Scheduled(sh, "dp_shuffle"), ex, base, cfg1, logs)
                    _oracle(rep, b1, side, ex, cfg1, logs)
            else:
                for p in main:
                    _run(rep, b0, side, p, ex, base, cfg, logs)
                _oracle(rep, b0, side, ex, cfg, logs)
        summ["cells"][str(L)] = cell
    log = pd.concat(logs, ignore_index=True) if logs else pd.DataFrame(columns=orderlog.LOG_COLUMNS)
    orders = orders_table(rep, T_ms, l_grid)
    summ["n_windows_day"] = int(len(orders))
    return orders, log, summ
