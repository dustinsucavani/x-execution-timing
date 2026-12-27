"""Day-clustered inference.

Window savings are first averaged within each day; inference is on the daily
series with a Newey-West (Bartlett) HAC standard error. A moving-block bootstrap
of the daily mean is a robustness check. Holm adjusts per-contract p-values.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def nw_lag(n: int) -> int:
    return int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def nw_se_mean(x: np.ndarray, lag: int | None = None) -> float:
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 2:
        return float("nan")
    lag = nw_lag(n) if lag is None else lag
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1.0)
        s += 2.0 * w * (e[k:] @ e[:-k]) / n
    return math.sqrt(max(s, 0.0) / n)


def hac_test(x: np.ndarray, lag: int | None = None) -> dict:
    """One-sided test of mean > 0 using t(n-1) reference."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    m = float(x.mean()) if n else float("nan")
    se = nw_se_mean(x, lag)
    t = m / se if se and se > 0 else float("nan")
    p = float(stats.t.sf(t, df=n - 1)) if np.isfinite(t) else float("nan")
    naive = float(x.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    return {"n_days": n, "mean": m, "se_hac": se, "se_iid_days": naive, "t": t, "p_one_sided": p,
            "lag": nw_lag(n) if lag is None else lag}


def block_bootstrap_ci(x: np.ndarray, block: int = 5, draws: int = 10_000, seed: int = 20231204,
                       level: float = 0.95) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < block:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(draws, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(draws, -1)[:, :n]
    means = x[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def holm(pvals: dict) -> dict:
    items = sorted(((p, k) for k, p in pvals.items() if np.isfinite(p)))
    m = len(items)
    out = {k: float("nan") for k in pvals}
    running = 0.0
    for r, (p, k) in enumerate(items):
        adj = min(1.0, (m - r) * p)
        running = max(running, adj)
        out[k] = running
    return out


def h1_label(mean: float, p: float, floor: float = 0.02, alpha: float = 0.05) -> str:
    """Final-test success criterion."""
    return "SUPPORTED" if (np.isfinite(mean) and np.isfinite(p) and mean >= floor and p < alpha) else "NOT SUPPORTED"


# ---------------------------------------------------------------------------
# Added before the final test.
# ---------------------------------------------------------------------------
ROBUST_LAG = 20
ROBUST_BLOCK = 20


def _block_draw_index(n: int, block: int, draws: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(draws, nb))
    return (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(draws, -1)[:, :n]


def block_bootstrap_mean(x: np.ndarray, block: int = ROBUST_BLOCK, draws: int = 10_000,
                         seed: int = 20231204) -> dict:
    """Moving-block bootstrap of the mean: 95% CI, one-sided 5% lower bound, share of draws <= 0.
    With n of order 100 and block 20 there are only ~5-6 blocks per draw; results can be unstable."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < block + 1:
        return {"n": n, "block": block, "ok": False}
    m = x[_block_draw_index(n, block, draws, seed)].mean(axis=1)
    return {"n": n, "block": block, "draws": draws, "ok": True, "mean": float(x.mean()),
            "ci95": [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))],
            "lower5": float(np.quantile(m, 0.05)), "share_draws_le_0": float(np.mean(m <= 0)),
            "boot_sd": float(m.std(ddof=1))}


def block_bootstrap_ratio(num: np.ndarray, den: np.ndarray, block: int = ROBUST_BLOCK, draws: int = 10_000,
                          seed: int = 20231204) -> dict:
    """Ratio of means sum(num)/sum(den) over days, moving-block bootstrap by day."""
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    ok = np.isfinite(num) & np.isfinite(den)
    num, den = num[ok], den[ok]
    n = len(num)
    if n < block + 1:
        return {"n": n, "block": block, "ok": False}
    idx = _block_draw_index(n, block, draws, seed)
    r = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    return {"n": n, "block": block, "draws": draws, "ok": True, "ratio": float(num.mean() / den.mean()),
            "ci95": [float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))]}


def robust_h1(D: np.ndarray, floor: float = 0.02, alpha: float = 0.05) -> dict:
    """Frozen label plus HAC(20) and block-bootstrap(20) reported side by side.
    Robust 'pass' = mean >= floor and (HAC20 one-sided p < alpha) / (bootstrap 5% lower bound > 0)."""
    frozen = hac_test(D)
    h20 = hac_test(D, lag=ROBUST_LAG)
    bb = block_bootstrap_mean(D)
    label = h1_label(frozen["mean"], frozen["p_one_sided"], floor, alpha)
    hac20_pass = bool(frozen["mean"] >= floor and h20["p_one_sided"] < alpha)
    boot_pass = bool(bb.get("ok") and frozen["mean"] >= floor and bb["lower5"] > 0)
    if label == "SUPPORTED" and not (hac20_pass and boot_pass):
        statement = "Supported by the fixed rule, but not robust to long-lag inference"
    elif label == "SUPPORTED":
        statement = "Supported by the fixed rule and by long-lag inference (HAC(20) and block-20 bootstrap)"
    else:
        statement = "Not supported by the fixed rule"
    return {"frozen_hac": frozen, "hac_lag20": h20, "block_bootstrap20": bb, "label": label,
            "hac20_pass": hac20_pass, "bootstrap20_pass": boot_pass, "statement": statement}


def pv1(D_pess: np.ndarray, floor: float = 0.02, alpha: float = 0.05) -> dict:
    """PV1 (post-validation, not pre-registered): pooled PESS mean >= 0.02 and HAC(20) p < 0.05."""
    h = hac_test(D_pess, lag=ROBUST_LAG)
    return {"hac_lag20": h, "bootstrap20": block_bootstrap_mean(D_pess),
            "holds": bool(h["mean"] >= floor and h["p_one_sided"] < alpha)}


def pv2(D_b2: np.ndarray, D_dp: np.ndarray, threshold: float = 0.90) -> dict:
    """PV2 (post-validation, not pre-registered): pooled B2/DP >= 0.90 judged by the lower end of
    the block-20 day bootstrap 95% CI of the ratio of means."""
    b = block_bootstrap_ratio(D_b2, D_dp)
    return {"bootstrap20": b, "holds": bool(b.get("ok") and b["ci95"][0] >= threshold)}
