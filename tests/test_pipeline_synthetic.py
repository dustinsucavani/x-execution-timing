"""End-to-end on synthetic days with a known Markov truth (algorithm validation)."""
import datetime as dt

import numpy as np
import pytest

from xexec import io as xio
from xexec.grid import DayGrid, Records
from xexec.pipeline import evaluate_pair
from xexec.synthetic import default_kernel, simulate_day, true_chain_value

TICK = 1e-5


def _grid(d, P, mu, seed):
    df, _ = xio.clean(simulate_day(d, P, mu, seed=seed, tick=TICK))
    return DayGrid(Records.from_frame(df, TICK)[0], d)


@pytest.fixture(scope="module")
def signal_days():
    P = default_kernel(5, 0.9)
    mu = np.array([-0.15, -0.07, 0.0, 0.07, 0.15])
    return P, mu, _grid(dt.date(2023, 6, 1), P, mu, 1), _grid(dt.date(2023, 6, 2), P, mu, 2)


@pytest.fixture(scope="module")
def null_days():
    P = default_kernel(5, 0.9)
    mu = np.zeros(5)
    return _grid(dt.date(2023, 6, 1), P, mu, 3), _grid(dt.date(2023, 6, 2), P, mu, 4)


def test_null_gives_no_savings(null_days):
    est, rep = null_days
    r = evaluate_pair(est, rep, 10_000, 100, TICK, 100.0, "SYN", scenarios=False)
    se = r["dp_window_sd"] / np.sqrt(r["n_windows_used"])
    assert abs(r["dp_mean"]) < 4 * se + 1e-9
    assert abs(r["b1_mean"]) < 0.05


def test_signal_savings_match_true_chain_value(signal_days):
    P, mu, est, rep = signal_days
    r = evaluate_pair(est, rep, 10_000, 100, TICK, 100.0, "SYN", scenarios=True)
    N = r["N"]
    truth = 0.5 * (true_chain_value(P, mu, N, "sell") + true_chain_value(P, mu, N, "buy"))
    se = r["dp_window_sd"] / np.sqrt(r["n_windows_used"])
    assert truth > 0.3
    assert abs(r["dp_mean"] - truth) < 4 * se + 0.02 * truth
    # model-predicted value close to truth (estimation error only)
    assert r["pred_mean"] == pytest.approx(truth, rel=0.08)
    # ordering: perfect foresight >= DP >= myopic-ish baselines >= placebo ~ 0
    assert r["ub_mean"] >= r["dp_mean"]
    assert r["dp_mean"] >= r["b3_mean"] - 3 * se
    assert abs(r["b1_mean"]) < 0.1
    # with one record per 100 ms and depth >> Q, DEPTH and EVTFILL do not change the answer much
    assert r["sc_depth_mean"] == pytest.approx(r["dp_mean"], abs=1e-9)
    # the monotone kernel + increasing drift implies threshold-form stopping sets
    assert r["sell_threshold_viol"] == 0 and r["buy_threshold_viol"] == 0
    # 50 ms observation lag on a 100 ms grid sees the previous record: savings must fall
    assert r["sc_obslag_mean"] < r["dp_mean"]
