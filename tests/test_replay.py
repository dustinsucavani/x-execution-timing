import datetime as dt

import numpy as np
import pandas as pd
import pytest

from xexec import replay
from xexec.grid import DayGrid, Records, day_start_ms


def test_tau_from_table_and_savings():
    stop = np.array([[0, 1], [0, 1], [1, 1]], bool)  # stop in state 1 at any n; forced at N=2
    S = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0]])
    tau = replay.tau_from_table(stop, S)
    assert list(tau) == [2, 1, 0]
    Xf = np.array([[5, 6, 9], [5, 7, 4], [5, 1, 1]])
    assert list(replay.savings(Xf, tau)) == [4, 2, 0]
    assert list(replay.perfect_foresight(Xf)) == [4, 2, 0]


def test_forced_stop_at_deadline():
    M = np.zeros((3, 4), bool)
    assert list(replay.first_true(M)) == [3, 3, 3]


def test_adverse_rate():
    Xf = np.array([[0, 1, 2], [0, 0, 0], [0, 5, 5]])
    Xo = np.array([[0, 2, 2], [0, 0, 0], [0, 5, 5]])
    tau = np.array([1, 0, 2])
    r, n = replay.adverse_rate(Xf, Xo, tau)
    assert n == 2 and r == pytest.approx(0.5)


def test_depth_adjustment():
    Xf = np.array([[10.0, 10.0]])
    adj, short = replay.depth_adjusted(Xf, np.array([[5.0, 20.0]]), np.array([[10.0, 10.0]]))
    assert adj[0, 0] == pytest.approx(9.5) and adj[0, 1] == 10.0
    assert list(short[0]) == [True, False]


def test_random_tau_reproducible():
    a = replay.random_tau(100, 9, 42)
    b = replay.random_tau(100, 9, 42)
    assert np.array_equal(a, b) and a.min() >= 0 and a.max() <= 9


def _day(d, times_et, times_tt, bids, tick=1e-5):
    n = len(times_et)
    df = pd.DataFrame({"update_id": np.arange(1, n + 1), "best_bid_price": np.array(bids) * tick,
                       "best_bid_qty": np.full(n, 10.0), "best_ask_price": (np.array(bids) + 1) * tick,
                       "best_ask_qty": np.full(n, 10.0), "transaction_time": times_tt, "event_time": times_et})
    return DayGrid(Records.from_frame(df, tick)[0], d)


def test_hand_built_latency_fill():
    """Bid path known in closed form; check the fill at decision + L."""
    d = dt.date(2023, 6, 1)
    s = day_start_ms(d)
    t = s + np.arange(0, 86_400_000, 100)
    bids = 7000 + (np.arange(len(t)) % 7)  # deterministic sawtooth
    g = _day(d, t + 1, t, bids)  # published 1 ms after the engine
    L = 300
    f = g.fill(L)
    k = 1234
    # engine time g_k + 300 -> record index k + 3 (tt = g_{k+3})
    assert f.bid[k] == bids[k + 3]
    # observation at g_k sees record k-1 (event_time = g_k + 1 > g_k)
    assert g.obs.bid[k] == bids[k - 1]


def test_window_validity_gap_funding_crossed():
    d = dt.date(2023, 6, 1)
    s = day_start_ms(d)
    t = s + np.arange(0, 86_400_000, 100)
    keep = ~((t >= s + 3_600_000) & (t < s + 3_603_000))  # 3 s hole at 01:00:00
    t = t[keep]
    bids = np.full(len(t), 7000)
    g = _day(d, t, t, bids)
    k0, valid, info = g.window_valid(10_000, 100)
    assert info["n_windows"] == 8640
    # funding: half-open windows [t0, t0+10s) meeting [S-60s, S+60s]:
    # S=00:00 -> t0 in [0, 60s] (7); S=08:00/16:00 -> t0 in (S-70s, S+60s] (13 each);
    # next-day 00:00 -> t0 in (S-70s, S-10s] (6)
    assert info["excl_funding"] == 7 + 13 + 13 + 6
    # the 3 s hole invalidates the windows whose [t0-1s, t0+T+L] overlaps it
    t0 = g.g[k0]
    hole_lo, hole_hi = s + 3_599_900, s + 3_603_000
    hole = ((t0 - 1000) < hole_hi) & ((t0 + 10_100) > hole_lo)
    # out-of-coverage time also counts as a gap: first window starts 1 s before the first record,
    # last window's fill horizon runs past the last record
    edge = ((t0 - 1000) < t[0]) | ((t0 + 10_100) > t[-1])
    assert hole.sum() == 2 and edge.sum() == 2
    assert info["excl_gap"] == int((hole | edge).sum()) == 4
    assert not valid[hole].any()
    fund_or_gap = ~valid
    assert fund_or_gap.sum() == info["excl_funding"] + 2  # edge windows are also funding windows


def test_crossed_book_invalidates_window():
    d = dt.date(2023, 6, 1)
    s = day_start_ms(d)
    t = s + np.arange(0, 86_400_000, 100)
    n = len(t)
    df = pd.DataFrame({"update_id": np.arange(1, n + 1), "best_bid_price": np.full(n, 0.07),
                       "best_bid_qty": 10.0, "best_ask_price": np.full(n, 0.07001),
                       "best_ask_qty": 10.0, "transaction_time": t, "event_time": t})
    df.loc[50_000, "best_ask_price"] = 0.07  # locked book
    g = DayGrid(Records.from_frame(df, 1e-5)[0], d)
    _, valid, info = g.window_valid(10_000, 100)
    assert info["excl_crossed"] >= 1
    assert not valid[50_000 // 100]
