import math

import numpy as np
import pytest

from xexec import inference as inf


def test_nw_lag0_equals_iid_mle():
    x = np.random.default_rng(0).normal(size=50)
    se = inf.nw_se_mean(x, lag=0)
    assert se == pytest.approx(x.std(ddof=0) / math.sqrt(50))


def test_nw_close_to_long_run_se_for_ar1():
    rng = np.random.default_rng(1)
    phi, n, reps = 0.5, 400, 400
    means, ses = [], []
    for _ in range(reps):
        e = rng.normal(size=n + 50)
        x = np.zeros(n + 50)
        for t in range(1, n + 50):
            x[t] = phi * x[t - 1] + e[t]
        x = x[50:]
        means.append(x.mean())
        ses.append(inf.nw_se_mean(x, lag=12))
    true_sd = np.std(means)
    # Bartlett NW is biased down in finite samples; require within 20%
    assert np.mean(ses) == pytest.approx(true_sd, rel=0.2)


def test_hac_test_detects_positive_mean():
    x = np.random.default_rng(2).normal(0.1, 0.05, 120)
    r = inf.hac_test(x)
    assert r["p_one_sided"] < 1e-6 and r["n_days"] == 120 and r["lag"] == 4


def test_bootstrap_ci_contains_mean():
    x = np.random.default_rng(3).normal(1.0, 1.0, 100)
    lo, hi = inf.block_bootstrap_ci(x, draws=2000)
    assert lo < x.mean() < hi


def test_holm():
    adj = inf.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)


def test_h1_label():
    assert inf.h1_label(0.05, 0.01) == "SUPPORTED"
    assert inf.h1_label(0.015, 0.001) == "NOT SUPPORTED"
    assert inf.h1_label(0.05, 0.06) == "NOT SUPPORTED"


def test_robust_h1_flags_nonrobust_result():
    rng = np.random.default_rng(5)
    # strongly persistent series with modest mean: frozen short-lag HAC passes, long-lag may not
    n = 117
    e = rng.normal(0, 1, n + 200)
    x = np.zeros(n + 200)
    for t in range(1, n + 200):
        x[t] = 0.97 * x[t - 1] + e[t]
    D = 0.03 + 0.01 * x[200:] / x[200:].std()
    r = inf.robust_h1(D)
    assert r["label"] in ("SUPPORTED", "NOT SUPPORTED")
    assert r["hac_lag20"]["lag"] == 20 and r["block_bootstrap20"]["block"] == 20
    if r["label"] == "SUPPORTED" and not (r["hac20_pass"] and r["bootstrap20_pass"]):
        assert r["statement"] == "Supported by the fixed rule, but not robust to long-lag inference"


def test_robust_h1_clean_case():
    D = np.random.default_rng(6).normal(0.17, 0.03, 117)
    r = inf.robust_h1(D)
    assert r["label"] == "SUPPORTED" and r["hac20_pass"] and r["bootstrap20_pass"]


def test_pv1_pv2():
    rng = np.random.default_rng(7)
    dp = rng.normal(0.17, 0.03, 117)
    assert inf.pv1(dp)["holds"]
    assert not inf.pv1(rng.normal(0.01, 0.03, 117))["holds"]
    assert inf.pv2(0.95 * dp, dp)["holds"]
    assert not inf.pv2(0.80 * dp, dp)["holds"]
    b = inf.pv2(0.95 * dp, dp)["bootstrap20"]
    assert b["ratio"] == pytest.approx(0.95)


def test_block_bootstrap_too_short():
    assert not inf.block_bootstrap_mean(np.ones(10))["ok"]
