"""Tests for the pre-test corrections busy threshold, gap sensitivity and size curve."""
import datetime as dt

import numpy as np
import pytest

from xexec import io as xio
from xexec.grid import DayGrid, Records, day_start_ms
from xexec.pipeline import SIZE_GRID_USD, evaluate_pair
from xexec.synthetic import default_kernel, simulate_day

TICK = 1e-5


@pytest.fixture(scope="module")
def pair():
    P = default_kernel(5, 0.9)
    mu = np.array([-0.15, -0.07, 0.0, 0.07, 0.15])
    d1, d2 = dt.date(2023, 6, 1), dt.date(2023, 6, 2)
    e, _ = xio.clean(simulate_day(d1, P, mu, seed=11, tick=TICK))
    r, _ = xio.clean(simulate_day(d2, P, mu, seed=12, tick=TICK))
    # replay day: thin to every 2nd record (different update intensity from estimation day)
    r = r.iloc[::2].reset_index(drop=True)
    # and cut a 5 s hole at 03:00:00 (quiet book, not an outage)
    s = day_start_ms(d2) + 3 * 3_600_000
    r = r[~((r.event_time >= s) & (r.event_time < s + 5_000))].reset_index(drop=True)
    est = DayGrid(Records.from_frame(e, TICK)[0], d1)
    rep = DayGrid(Records.from_frame(r, TICK)[0], d2)
    out = evaluate_pair(est, rep, 10_000, 100, TICK, 100.0, "SYN", scenarios=True)
    return est, rep, out


def test_busy_threshold_comes_from_estimation_day(pair):
    est, rep, out = pair
    assert out["busy_threshold_est_p90"] == pytest.approx(np.quantile(est.update_count_1s(), 0.9))
    assert out["busy_threshold_rep_p90_v1"] == pytest.approx(np.quantile(rep.update_count_1s(), 0.9))
    assert out["busy_threshold_est_p90"] != out["busy_threshold_rep_p90_v1"]


def test_gap60_and_zero_imputation(pair):
    _, rep, out = pair
    # the 5 s hole removes some windows under the 2 s rule but not under the 60 s rule
    assert out["gap60_n_windows"] > out["n_windows_used"]
    _, _, info2 = rep.window_valid(10_000, 100)
    _, _, info60 = rep.window_valid(10_000, 100, max_gap_ms=60_000)
    assert info60["excl_gap"] < info2["excl_gap"]
    assert out["zeroimp_dp_mean"] == pytest.approx(out["dp_mean"] * out["n_windows_used"] / out["gap60_n_windows"])
    assert np.isfinite(out["gap60_dp_mean"])
    # frozen H1 path is untouched by the sensitivity: 2 s rule still governs n_windows_used
    assert out["n_windows_used"] == info2["n_valid"]


def test_size_curve_identification(pair):
    _, _, out = pair
    # Q = 100 USD: synthetic depth (>= 2e4 contracts at 0.07) always covers the order
    assert out["size100_share_identified"] == 1.0
    assert out["size100_dp_identified_mean"] == pytest.approx(out["dp_mean"])
    assert out["size100_dp_depthpenalty_mean"] == pytest.approx(out["dp_mean"])
    prev = 1.0
    for q in SIZE_GRID_USD:
        sid, sdp, sb0 = (out[f"size{q}_share_identified"], out[f"size{q}_share_full_dp"],
                         out[f"size{q}_share_full_b0"])
        assert sid <= min(sdp, sb0) + 1e-12
        assert sdp <= prev + 1e-12  # coverage falls with size
        prev = sdp
        assert 0.0 <= out[f"size{q}_unident_notional_dp"] <= 1.0
    # at 10,000 USD some orders are not covered by the displayed best quantity
    assert out["size10000_share_full_dp"] < 1.0
    assert out["size10000_unident_notional_dp"] > 0.0
