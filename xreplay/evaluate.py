"""Cost evaluation from the order log only.

saving(order, policy, config) = fill_value(policy) - fill_value(Immediate), same order,
same configuration (sample, latency, fill scenario). Daily means per contract and side;
the two-side value is the mean of the sell and buy daily means (both sides have the
same orders). Pooled daily value = equal-weight mean over contracts. Inference over days:
HAC(20) and a block-20 bootstrap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from xexec.inference import ROBUST_LAG, block_bootstrap_mean, hac_test

KEY = ["config", "side", "order_id"]


def with_savings(log: pd.DataFrame) -> pd.DataFrame:
    imm = log.loc[log["policy"] == "immediate", KEY + ["fill_value"]].rename(columns={"fill_value": "imm_value"})
    out = log.merge(imm, on=KEY, how="left", validate="many_to_one")
    if out["imm_value"].isna().any():
        raise ValueError("an order has no Immediate row in its configuration")
    out["saving"] = out["fill_value"] - out["imm_value"]
    return out


def daily_from_log(log: pd.DataFrame) -> pd.DataFrame:
    """Daily aggregates for one contract-day log. group 'all' = every order of the
    configuration; for S1 configurations also 'S1_not_S0' = orders the archived rule drops."""
    s = with_savings(log)
    s0_ids = set(s.loc[s["config"] == "S0|L100|BASE", "order_id"].unique())
    parts = [s.assign(group="all")]
    s1 = s[s["config"].str.startswith("S1|")]
    if len(s1):
        parts.append(s1[~s1["order_id"].isin(s0_ids)].assign(group="S1_not_S0"))
    s = pd.concat(parts, ignore_index=True)
    g = s.groupby(["config", "policy", "side", "group"], observed=True)
    out = g.agg(n=("saving", "size"), saving=("saving", "mean"), tau=("tau", "mean"),
                share_wait=("tau", lambda x: float(np.mean(x > 0))),
                share_better=("saving", lambda x: float(np.mean(x > 0))),
                share_worse=("saving", lambda x: float(np.mean(x < 0)))).reset_index()
    return out


def two_side(daily: pd.DataFrame) -> pd.DataFrame:
    """Adds side == 'both' rows: mean of the sell and buy daily means (same orders)."""
    idx = ["symbol", "date", "config", "policy", "group"]
    w = daily.pivot_table(index=idx, columns="side", values="saving", observed=True).reset_index()
    w = w.dropna(subset=["sell", "buy"])
    both = w[idx].copy()
    both["side"] = "both"
    both["saving"] = 0.5 * (w["sell"] + w["buy"])
    n = daily[daily["side"] == "sell"].set_index(idx)["n"]
    both["n"] = n.reindex(pd.MultiIndex.from_frame(w[idx])).to_numpy()
    return pd.concat([daily, both], ignore_index=True)


def pooled_series(daily: pd.DataFrame, config: str, policy: str, side: str, group: str = "all",
                  value: str = "saving", contracts=None) -> pd.Series:
    d = daily[(daily["config"] == config) & (daily["policy"] == policy) & (daily["side"] == side)
              & (daily["group"] == group)]
    if contracts is not None:
        d = d[d["symbol"].isin(contracts)]
    return d.groupby("date")[value].mean().sort_index()


def stats(x) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return {"n_days": int(len(x)), "mean": float(np.mean(x)) if len(x) else float("nan")}
    h = hac_test(x, lag=ROBUST_LAG)
    b = block_bootstrap_mean(x)
    return {"n_days": int(len(x)), "mean": h["mean"], "se_hac20": h["se_hac"], "t_hac20": h["t"],
            "boot20_ci95": b.get("ci95"), "share_days_positive": float(np.mean(x > 0)),
            "min_day": float(np.min(x)), "max_day": float(np.max(x))}
