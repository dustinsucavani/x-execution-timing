"""Tests of the modular replay (xreplay/). Synthetic data only."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from xexec import io as xio
from xexec.grid import DayGrid, Records, day_start_ms
from xexec.pipeline import evaluate_pair
from xexec.synthetic import default_kernel, simulate_day
from xreplay import evaluate, orderlog
from xreplay.book import DayBook
from xreplay.engine import observation_step, run_policy
from xreplay.execution import SCENARIOS, ExecutionSim
from xreplay.orders import make_batch
from xreplay.policies import DPPolicy, FitContext, Immediate, Policy, StaticThreshold, Threshold
from xreplay.runner import process_pair

TICK = 1e-5
COLS = ["update_id", "best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty",
        "transaction_time", "event_time"]


# ---------------------------------------------------------------- hand-checked example
HAND_DAY = dt.date(2023, 6, 1)
T0 = day_start_ms(HAND_DAY) + 3_600_000  # 01:00:00.000 UTC, far from funding times


def _hand_book(r4=(100, 101)):
    # (uid, bid, bid qty, ask, ask qty, transaction_time - t0, event_time - t0)
    R = [(1, 100, 30, 101, 10, -1500, -1497),   # I = 0.75
         (2, 100, 40, 101, 2, 180, 260),        # in the engine at +180, published at +260
         (3, 101, 5, 102, 20, 290, 295),        # bid up one tick; I = 0.20
         (4, r4[0], 25, r4[1], 5, 420, 425),    # back down
         (5, 100, 25, 101, 5, 1500, 1502)]
    df = pd.DataFrame([(u, b * TICK, bq, a * TICK, aq, T0 + tt, T0 + et) for u, b, bq, a, aq, tt, et in R],
                      columns=COLS)
    return DayBook(DayGrid(Records.from_frame(df, TICK)[0], HAND_DAY), "HAND", TICK)


def _hand_run(book, sample, side):
    """T = 1 s, L = 100 ms (N = 9); sell when I <= 0.30, buy when I >= 0.90."""
    batch = make_batch(book, 1_000, 100, sample)
    sel = batch.order_id == 3600
    batch = type(batch)(**{**batch.__dict__, "order_id": batch.order_id[sel], "k0": batch.k0[sel],
                           "t0_ms": batch.t0_ms[sel]})
    ex = ExecutionSim(book, 100, SCENARIOS["BASE"])
    out = {}
    for pol in (StaticThreshold(0.30, 0.90), Immediate()):
        tau = run_policy(pol, book, batch, side)
        out[pol.name] = ex.execute(batch, side, tau)
    return batch, out


def test_hand_example_sell_decision_arrival_and_price():
    book = _hand_book()
    batch, out = _hand_run(book, "S0", "sell")
    assert batch.N == 9 and batch.t0_ms[0] == T0
    f, imm = out["static_threshold"], out["immediate"]
    # +200 ms: record 2 is already in the engine (+180) but not yet published (+260): WAIT on record 1
    s2 = observation_step(book, batch, 2)
    assert s2.imb[0] == pytest.approx(0.75) and s2.last_event_ms[0] == T0 - 1497
    # +300 ms: record 3 (published +295) shows I = 0.20 -> SEND
    assert f.tau[0] == 3 and f.decision_ms[0] == T0 + 300 and f.arrival_ms[0] == T0 + 400
    # arrival +400: engine state is record 3 (record 4 enters at +420) -> sell at bid 101
    assert f.fill_uid[0] == 3 and f.fill_px[0] == 101 and f.fill_value[0] == 101
    # Immediate: decided at +0, arrives at +100, meets record 1 -> 100
    assert imm.tau[0] == 0 and imm.arrival_ms[0] == T0 + 100 and imm.fill_uid[0] == 1 and imm.fill_px[0] == 100
    assert f.fill_value[0] - imm.fill_value[0] == 1


def test_hand_example_buy_forced_at_deadline_on_arrival():
    book = _hand_book()
    batch, out = _hand_run(book, "S0", "buy")
    f, imm = out["static_threshold"], out["immediate"]
    # I >= 0.90 is never seen at a decision time (record 2 is superseded before +300)
    assert f.tau[0] == 9 and f.decision_ms[0] == T0 + 900
    assert f.arrival_ms[0] == T0 + 1_000  # arrival exactly at the deadline t0 + T
    assert f.fill_uid[0] == 4 and f.fill_px[0] == 101 and f.fill_value[0] == -101
    assert imm.fill_value[0] == -101


def test_hand_example_future_change_does_not_move_the_decision():
    base = _hand_run(_hand_book(), "S0", "sell")[1]["static_threshold"]
    moved = _hand_run(_hand_book(r4=(95, 96)), "S0", "sell")[1]["static_threshold"]
    assert (moved.tau[0], moved.arrival_ms[0], moved.fill_px[0]) == (base.tau[0], base.arrival_ms[0], base.fill_px[0])


def test_hand_example_crossed_future_book_drops_window_only_in_archived_sample():
    book = _hand_book(r4=(101, 101))  # crossed at +420, after the sell decision
    assert 3600 not in make_batch(book, 1_000, 100, "S0").order_id
    batch, out = _hand_run(book, "S1", "sell")
    assert len(batch) == 1 and out["static_threshold"].fill_px[0] == 101


# ---------------------------------------------------------------- synthetic days
def _book(d, P, mu, seed, perturb_after=None):
    df = simulate_day(d, P, mu, seed=seed, tick=TICK)
    if perturb_after is not None:  # change every record published after the cut-off
        rng = np.random.default_rng(99)
        late = df["event_time"] > perturb_after
        df.loc[late, "best_bid_qty"] = rng.uniform(1, 1e6, late.sum())
        df.loc[late, "best_ask_qty"] = rng.uniform(1, 1e6, late.sum())
        shift = rng.integers(-3, 4, late.sum()) * TICK
        df.loc[late, "best_bid_price"] += shift
        df.loc[late, "best_ask_price"] += shift
    df, _ = xio.clean(df)
    return DayBook(DayGrid(Records.from_frame(df, TICK)[0], d), "SYN", TICK)


@pytest.fixture(scope="module")
def syn():
    P = default_kernel(5, 0.9)
    mu = np.array([-0.15, -0.07, 0.0, 0.07, 0.15])
    return P, mu, _book(dt.date(2023, 6, 1), P, mu, 1), _book(dt.date(2023, 6, 2), P, mu, 2)


@pytest.fixture(scope="module")
def syn_pair_run(syn):
    _, _, est, rep = syn
    orders, log, summ = process_pair(est, rep, l_grid=(100, 200))
    daily = evaluate.two_side(evaluate.daily_from_log(log).assign(symbol="SYN", date=rep.date.isoformat()))
    return orders, log, summ, daily


def _mean(daily, config, policy, side="both"):
    d = daily[(daily.config == config) & (daily.policy == policy) & (daily.side == side) & (daily.group == "all")]
    assert len(d) == 1
    return float(d["saving"].iloc[0])


def test_matches_frozen_pipeline_h1_and_scenarios(syn, syn_pair_run):
    _, _, est, rep = syn
    _, _, summ, daily = syn_pair_run
    ref = evaluate_pair(est.grid, rep.grid, 10_000, 100, TICK, 100.0, "SYN", scenarios=True)
    c = "S0|L100|BASE"
    pairs = {"dp": "dp", "b1": "random", "b2": "threshold", "b3": "myopic", "ub": "oracle"}
    for k, pol in pairs.items():
        assert _mean(daily, c, pol) == pytest.approx(ref[f"{k}_mean"], abs=1e-12), k
        for side in ("sell", "buy"):
            assert _mean(daily, c, pol, side) == pytest.approx(ref[f"{side}_{k}_mean"], abs=1e-12), (k, side)
    for scn in ("DEPTH", "BUSY", "OBSLAG", "EVTFILL", "PESS"):
        assert _mean(daily, f"S0|L100|{scn}", "dp") == pytest.approx(ref[f"sc_{scn.lower()}_mean"], abs=1e-12), scn
    cell = summ["cells"]["100"]
    assert cell["n_S0"] == ref["n_windows_used"]
    assert 0.5 * (cell["sell_pred_mean"] + cell["buy_pred_mean"]) == pytest.approx(ref["pred_mean"], abs=1e-12)
    assert summ["busy_threshold_est_p90"] == ref["busy_threshold_est_p90"]


def test_matches_frozen_pipeline_other_latency(syn, syn_pair_run):
    _, _, est, rep = syn
    daily = syn_pair_run[3]
    ref = evaluate_pair(est.grid, rep.grid, 10_000, 200, TICK, 100.0, "SYN", scenarios=False)
    for k, pol in {"dp": "dp", "b2": "threshold", "ub": "oracle"}.items():
        assert _mean(daily, "S0|L200|BASE", pol) == pytest.approx(ref[f"{k}_mean"], abs=1e-12), k


def test_immediate_saving_is_zero_and_s0_within_s1(syn_pair_run):
    orders, log, _, daily = syn_pair_run
    assert (daily.loc[daily.policy == "immediate", "saving"] == 0).all()
    assert not (orders["in_S0_L100"] & ~orders["in_S1"]).any()
    assert orders["in_S1"].sum() >= orders["in_S0_L100"].sum()


def test_every_policy_respects_deadline_and_latency(syn_pair_run):
    log = syn_pair_run[1]
    lat = log["latency_ms"].astype(int)
    L = log["config"].str.extract(r"\|L(\d+)\|")[0].astype(int)
    assert ((lat == L) | ((lat == 2 * L) & log["config"].str.contains("BUSY|PESS"))).all()
    plain = lat == L
    assert (log.loc[plain, "arrival_ms"] <= log.loc[plain, "t0_ms"] + 10_000).all()
    assert (log["decision_ms"] == log["t0_ms"] + 100 * log["tau"].astype(int)).all()
    assert (log["arrival_ms"] == log["decision_ms"] + lat).all()


# ---------------------------------------------------------------- swapping a policy
class SellBelowHalf(Policy):
    """A policy written outside the library: only this class is new."""
    name = "outside_policy"

    def start(self, ctx):
        self.side = ctx.side

    def decide(self, step):
        return step.imb < 0.5 if self.side == "sell" else step.imb > 0.5


def test_swap_only_the_policy(syn):
    _, _, est, rep = syn
    batch = make_batch(rep, 10_000, 100, "S0")
    ex = ExecutionSim(rep, 100, SCENARIOS["BASE"])
    thr = Threshold()
    thr.fit(FitContext(est=est, side="sell", T_ms=10_000, L_ms=100, N=batch.N))
    runs = {}
    for pol in (thr, SellBelowHalf()):
        tau = run_policy(pol, rep, batch, "sell")
        imm = ex.execute(batch, "sell", run_policy(Immediate(), rep, batch, "sell"))
        runs[pol.name] = (tau, ex.execute(batch, "sell", tau), imm)
    (ta, fa, ia), (tb, fb, ib) = runs.values()
    assert np.array_equal(ia.fill_value, ib.fill_value)  # same orders, same reference
    assert not np.array_equal(ta, tb)
    # the execution of a given stopping step does not depend on which policy chose it
    same = ta == tb
    assert np.array_equal(fa.fill_value[same], fb.fill_value[same])
    assert np.array_equal(fa.fill_uid[same], fb.fill_uid[same])


# ---------------------------------------------------------------- no look-ahead
class Spy(Policy):
    name = "spy"

    def __init__(self, lag=0):
        self.lag, self.seen = lag, []

    def decide(self, step):
        self.seen.append(step)
        return np.zeros(len(step.t_ms), dtype=bool)


@pytest.mark.parametrize("lag", [0, 50])
def test_policy_sees_only_published_records(syn, lag):
    _, _, _, rep = syn
    batch = make_batch(rep, 10_000, 100, "S0")
    spy = Spy(lag)
    run_policy(spy, rep, batch, "sell", lag_ms=lag)
    assert len(spy.seen) == batch.N + 1
    for st in spy.seen:
        assert np.array_equal(st.t_ms, batch.t0_ms + 100 * st.n)
        assert (st.last_event_ms <= st.t_ms - lag).all()
        assert not any(np.shares_memory(a, b) for a in (st.imb, st.bid, st.bq)
                       for b in (rep.observed(lag).imb, rep.observed(lag).bid, rep.observed(lag).bq))


@pytest.mark.parametrize("pol_cls", [DPPolicy, Threshold])
def test_changing_records_after_a_cutoff_leaves_earlier_decisions(syn, pol_cls):
    P, mu, est, rep = syn
    cut = rep.start + 12 * 3_600_000 + 3_456
    rep2 = _book(rep.date, P, mu, 2, perturb_after=cut)
    for side in ("sell", "buy"):
        b1, b2 = make_batch(rep, 10_000, 100, "S0"), make_batch(rep2, 10_000, 100, "S0")
        common, i1, i2 = np.intersect1d(b1.order_id, b2.order_id, return_indices=True)
        pol = pol_cls()
        pol.fit(FitContext(est=est, side=side, T_ms=10_000, L_ms=100, N=b1.N))
        t1 = run_policy(pol, rep, b1, side)[i1]
        t2 = run_policy(pol, rep2, b2, side)[i2]
        dec1, dec2 = b1.t0_ms[i1] + 100 * t1, b2.t0_ms[i2] + 100 * t2
        early = dec1 <= cut
        assert early.sum() > 1000 and (~early).sum() > 1000
        assert np.array_equal(t1[early], t2[early])
        assert (dec2[~early] > cut).all()
        assert not np.array_equal(t1, t2)  # the perturbation did change later decisions


# ---------------------------------------------------------------- order log
def test_order_log_roundtrip(syn, syn_pair_run, tmp_path):
    rep = syn[3]
    log = syn_pair_run[1]
    p = tmp_path / "x.parquet"
    orderlog.write(log, p, rep.start, 10_000)
    back = orderlog.read(p)
    key = ["config", "policy", "side", "order_id"]
    a = log.sort_values(key, kind="stable").reset_index(drop=True)
    b = back.sort_values(key, kind="stable").reset_index(drop=True)
    exact = ["config", "policy", "side", "order_id", "t0_ms", "tau", "decision_ms", "latency_ms", "arrival_ms",
             "fill_px", "shortfall", "fill_value"]
    pd.testing.assert_frame_equal(a[exact], b[exact], check_dtype=False)
    rich = a["config"].isin(orderlog.RICH_CONFIGS)
    for c in ("imb_seen", "px_seen", "fill_qty", "fill_uid"):
        assert np.array_equal(a.loc[rich, c].to_numpy(float), b.loc[rich, c].to_numpy(float)), c
        assert b.loc[~rich, c].isna().all()
    sub = orderlog.read(p, configs=["S1|L100|BASE"])
    assert set(sub["config"]) == {"S1|L100|BASE"}
    # evaluation from the stored log equals evaluation from memory
    d1, d2 = evaluate.daily_from_log(log), evaluate.daily_from_log(back)
    m = d1.merge(d2, on=["config", "policy", "side", "group"])
    assert np.allclose(m["saving_x"], m["saving_y"], rtol=0, atol=1e-12)
