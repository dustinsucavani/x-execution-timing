import datetime as dt

import numpy as np
import pandas as pd

from xexec.asof import asof_index, bad_gap_intervals, overlaps_bad
from xexec.grid import DayGrid, Records, day_quality, day_start_ms


def brute_asof(times, uid, q):
    out = []
    for x in q:
        ok = np.nonzero(times <= x)[0]
        out.append(-1 if len(ok) == 0 else ok[np.argmax(uid[ok])])
    return np.array(out)


def test_asof_ties_resolved_by_update_id():
    times = np.array([10, 10, 10, 20])
    uid = np.array([5, 7, 6, 8])
    assert list(asof_index(times, uid, np.array([9, 10, 15, 20, 25]))) == [-1, 1, 1, 3, 3]


def test_asof_random_nonmonotone_vs_bruteforce():
    rng = np.random.default_rng(1)
    for _ in range(50):
        n = rng.integers(1, 40)
        times = rng.integers(0, 30, n)
        uid = rng.permutation(1000)[:n]
        q = rng.integers(-5, 35, 25)
        assert np.array_equal(asof_index(times, uid, q), brute_asof(times, uid, q))


def test_gap_overlap_vs_bruteforce():
    rng = np.random.default_rng(2)
    for _ in range(50):
        t = np.sort(rng.choice(np.arange(0, 20_000, 50), size=rng.integers(2, 60), replace=False))
        lo, hi = bad_gap_intervals(t, 2_000)
        a = rng.integers(-1_000, 21_000, 30)
        b = a + rng.integers(0, 5_000, 30)
        got = overlaps_bad(lo, hi, a, b)
        exp = [any((l < bb) and (h > aa) for l, h in zip(lo, hi)) for aa, bb in zip(a, b)]
        assert list(got) == exp


def _rec(rows, tick=1e-5):
    df = pd.DataFrame(rows, columns=["update_id", "best_bid_price", "best_bid_qty", "best_ask_price",
                                     "best_ask_qty", "transaction_time", "event_time"])
    return Records.from_frame(df, tick)[0]


def test_observation_vs_fill_clock_no_lookahead():
    d = dt.date(2023, 6, 1)
    s = day_start_ms(d)
    tick = 1e-5
    # record 2 happens in the engine at s+150 but is published at s+260
    rows = [
        (1, 7000 * tick, 10, 7001 * tick, 10, s + 0, s + 2),
        (2, 7001 * tick, 10, 7002 * tick, 10, s + 150, s + 260),
        (3, 7002 * tick, 10, 7003 * tick, 10, s + 400, s + 405),
    ]
    rec = _rec(rows)
    g = DayGrid(rec, d)
    # observation clock (event_time): at s+200 trader still sees record 1
    assert g.obs.bid[2] == 7000
    # at s+300 sees record 2
    assert g.obs.bid[3] == 7001
    # fill clock (transaction_time): order arriving at s+200 meets record 2
    f = g.fill(100)  # decision at g_k, arrival at g_k + 100
    assert f.bid[1] == 7001  # decision s+100 -> arrival s+200 -> record 2 (tt=150)
    assert f.bid[0] == 7000  # decision s+0  -> arrival s+100 -> record 1
    # EVTFILL clock would not see record 2 until s+260
    fe = g.fill(100, "event")
    assert fe.bid[1] == 7000 and fe.bid[2] == 7001
    # observation never uses a record whose event_time is after the grid time
    assert not g.obs.found[0] or rec.et[0] <= g.g[0]


def test_same_ms_tie_uses_largest_update_id():
    d = dt.date(2023, 6, 1)
    s = day_start_ms(d)
    tick = 1e-5
    rows = [
        (11, 7000 * tick, 10, 7001 * tick, 10, s + 50, s + 50),
        (13, 7002 * tick, 10, 7003 * tick, 10, s + 50, s + 50),
        (12, 7001 * tick, 10, 7002 * tick, 10, s + 50, s + 50),
    ]
    g = DayGrid(_rec(rows), d)
    assert g.obs.bid[1] == 7002


def test_imbalance_and_lag():
    d = dt.date(2023, 6, 1)
    s = day_start_ms(d)
    tick = 1e-5
    rows = [(1, 7000 * tick, 30, 7001 * tick, 10, s, s),
            (2, 7000 * tick, 10, 7001 * tick, 30, s + 170, s + 170)]
    g = DayGrid(_rec(rows), d)
    assert abs(g.imb[1] - 0.75) < 1e-12   # t = s+100
    assert abs(g.imb[2] - 0.25) < 1e-12   # t = s+200
    # OBSLAG: decision at s+200 sees state as of s+150 -> record 1
    assert abs(g.imb_lag()[2] - 0.75) < 1e-12


def test_day_quality_flags():
    d = dt.date(2023, 6, 1)
    s = day_start_ms(d)
    tick = 1e-5
    t = np.arange(s, s + 86_400_000, 1000)
    rows = [(i + 1, 7000 * tick, 10, 7001 * tick, 10, x, x) for i, x in enumerate(t)]
    assert not day_quality(_rec(rows), d)["bad_day"]
    t2 = np.concatenate([t[:1000], t[1100:]])  # 100 s gap
    rows2 = [(i + 1, 7000 * tick, 10, 7001 * tick, 10, x, x) for i, x in enumerate(t2)]
    q = day_quality(_rec(rows2), d)
    assert q["bad_day"] and q["max_gap_ms"] == 101_000
