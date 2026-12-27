"""Summarise a period from outputs/<period><tag>/*.jsonl.

Inference and sensitivities fixed before the final test:
  H1 label by the frozen HAC, with HAC(20) and block-bootstrap(20)
  reported side by side; GAP60 and zero-imputation sensitivities;
  post-validation secondary hypotheses PV1 / PV2; order-size curve with the
  unidentified part reported. Contract-months whose inferred tick changes are
  excluded from pooling.
"""
import argparse
import collections
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xexec.inference import (block_bootstrap_ci, block_bootstrap_mean, hac_test, holm, pv1, pv2,  # noqa: E402
                             robust_h1, ROBUST_LAG)
from xexec.pipeline import SIZE_GRID_USD  # noqa: E402

MAIN = ("ADAUSDT", "XRPUSDT", "DOGEUSDT")
CONTROL = "BTCUSDT"
H1 = (10_000, 100)
# NOTE (post-test maintenance, 2026-11-11): these are SCREENING-period relative ticks. Using them
# for later periods overstates bp values once prices move; the corrected conversion with each
# replay day's own price is scripts/post_test_bp_conversion.py. Kept unchanged so that the
# committed summaries can be reproduced exactly.
REL_TICK_BP_SCREEN = {"ADAUSDT": 3.458, "XRPUSDT": 2.065, "DOGEUSDT": 1.384, "BTCUSDT": 0.0372}
METRICS = ("dp", "pred", "b1", "b2", "b3", "ub", "sc_depth", "sc_evtfill", "sc_obslag", "sc_busy", "sc_pess",
           "gap60_dp", "zeroimp_dp")


def load(tagdir):
    cells = collections.defaultdict(dict)
    days, pairs = collections.defaultdict(dict), collections.defaultdict(list)
    for sym in MAIN + (CONTROL,):
        p = ROOT / "outputs" / tagdir / f"{sym}.jsonl"
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r["kind"] == "cell" and not r.get("empty"):
                cells[(sym, r["T_ms"], r["L_ms"])][r["replay_date"]] = r
            elif r["kind"] == "day":
                days[sym][r["date"]] = r
            elif r["kind"] == "pair_done":
                pairs[sym].append(r)
    return cells, days, pairs


def tick_excluded_months(days_sym):
    ticks = collections.defaultdict(set)
    for r in days_sym.values():
        if "tick_inferred" in r:
            ticks[r["date"][:7]].add(r["tick_inferred"])
    return {m for m, v in ticks.items() if len(v) > 1}, {m: sorted(v) for m, v in sorted(ticks.items())}


def pooled(cells, excl, key_fn, syms=MAIN, cell=H1):
    per_day = collections.defaultdict(list)
    for sym in syms:
        for d, r in cells.get((sym, *cell), {}).items():
            if d[:7] in excl.get(sym, set()):
                continue
            v = key_fn(r)
            if v is not None and np.isfinite(v):
                per_day[d].append(v)
    dates = sorted(per_day)
    return dates, np.array([np.mean(per_day[d]) for d in dates]), per_day


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", required=True, choices=["dev", "val", "test"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    tagdir = f"{a.period}{a.tag}"
    cells, days, pairs = load(tagdir)
    out = {"period": a.period, "tag": a.tag, "quality": {}, "per_contract": {}, "pooled_h1": {},
           "latency_curve": {}, "size_curve": {}, "gap_sensitivity": {}, "h2_descriptive": {}}

    excl = {}
    for sym in days:
        ex, tbm = tick_excluded_months(days[sym])
        excl[sym] = ex
        ds = days[sym]
        h1 = cells.get((sym, *H1), {})
        win = np.array([[r["win_n_windows"], r["win_n_valid"], r["win_excl_gap"], r["win_excl_crossed"]]
                        for r in h1.values()]) if h1 else np.zeros((0, 4))
        out["quality"][sym] = {
            "pair_status": dict(collections.Counter(r["status"] for r in pairs[sym])),
            "bad_days": sorted(d for d, r in ds.items() if r.get("status") != "ok"),
            "n_days_loaded": len(ds), "tick_by_month": tbm, "tick_excluded_months": sorted(ex),
            "max_tt_inversions": max((r.get("tt_inversions", 0) for r in ds.values()), default=0),
            "max_et_inversions": max((r.get("et_inversions", 0) for r in ds.values()), default=0),
            "total_exact_dups": int(sum(r.get("n_exact_dup_dropped", 0) for r in ds.values())),
            "total_off_grid": int(sum(r.get("n_off_grid", 0) for r in ds.values())),
            "h1_share_windows_valid": float(win[:, 1].sum() / win[:, 0].sum()) if len(win) else None,
            "h1_share_windows_excl_gap2s": float(win[:, 2].sum() / win[:, 0].sum()) if len(win) else None,
            "h1_share_windows_excl_crossed": float(win[:, 3].sum() / win[:, 0].sum()) if len(win) else None,
        }

    # ---- per contract (H1 cell) --------------------------------------------
    pvals = {}
    for sym in MAIN + (CONTROL,):
        rows_d = {d: r for d, r in cells.get((sym, *H1), {}).items() if d[:7] not in excl.get(sym, set())}
        if not rows_d:
            continue
        dates = sorted(rows_d)
        rows = [rows_d[d] for d in dates]
        res = {"n_days": len(dates)}
        for m in METRICS:
            x = np.array([r.get(f"{m}_mean", np.nan) for r in rows], dtype=float)
            if np.isfinite(x).any():
                res[m] = hac_test(x)
                res[m]["hac_lag20"] = hac_test(x, lag=ROBUST_LAG)
        dp_ = np.array([r["dp_mean"] for r in rows])
        for b in ("b2", "b3"):
            res[f"dp_minus_{b}"] = hac_test(dp_ - np.array([r[f"{b}_mean"] for r in rows]))
        res["b2_over_dp"] = float(np.mean([r["b2_mean"] for r in rows]) / dp_.mean())
        for k in ("adverse_rate", "depth_short_rate", "frac_stop0", "threshold_viol"):
            res[k] = {s: float(np.nanmean([r[f"{s}_{k}"] for r in rows])) for s in ("sell", "buy")}
        res["share_days_dp_positive"] = float(np.mean(dp_ > 0))
        res["min_day_dp"] = float(dp_.min())
        res["n_states_min"] = int(min(r["n_states"] for r in rows))
        out["per_contract"][sym] = res
        if sym in MAIN:
            pvals[sym] = res["dp"]["p_one_sided"]
            out.setdefault("holm_main_lag20_inputs", {})[sym] = res["dp"]["hac_lag20"]["p_one_sided"]
    out["holm_main_frozen"] = holm(pvals)
    if "holm_main_lag20_inputs" in out:
        out["holm_main_lag20"] = holm(out.pop("holm_main_lag20_inputs"))

    # ---- pooled H1 ------------------------------------------------------------
    for m in METRICS:
        dates, D, per_day = pooled(cells, excl, lambda r, m=m: r.get(f"{m}_mean"))
        if len(D):
            t = hac_test(D)
            t["hac_lag20"] = hac_test(D, lag=ROBUST_LAG)
            t["block_bootstrap5_frozen"] = block_bootstrap_ci(D)
            t["block_bootstrap20"] = block_bootstrap_mean(D)
            t["n_contracts_per_day_min"] = int(min(len(per_day[d]) for d in dates))
            out["pooled_h1"][m] = t
    _, D_dp, _ = pooled(cells, excl, lambda r: r["dp_mean"])
    _, D_b2, _ = pooled(cells, excl, lambda r: r["b2_mean"])
    _, D_b3, _ = pooled(cells, excl, lambda r: r["b3_mean"])
    _, D_pess, _ = pooled(cells, excl, lambda r: r.get("sc_pess_mean"))
    out["pooled_h1"]["dp_minus_b2"] = hac_test(D_dp - D_b2)
    out["pooled_h1"]["dp_minus_b3"] = hac_test(D_dp - D_b3)
    out["H1"] = robust_h1(D_dp)
    out["PV1_post_validation"] = pv1(D_pess)
    out["PV2_post_validation"] = pv2(D_b2, D_dp)
    out["PV2_post_validation"]["daily_ratio_min"] = float(np.min(D_b2 / D_dp))

    # ---- gap sensitivity -----------------------------------------------------
    for sym in MAIN:
        rows = [r for d, r in cells.get((sym, *H1), {}).items() if d[:7] not in excl.get(sym, set())]
        if rows and "gap60_dp_mean" in rows[0]:
            out["gap_sensitivity"][sym] = {
                "frozen_2s_mean": float(np.mean([r["dp_mean"] for r in rows])),
                "gap60_mean": float(np.mean([r["gap60_dp_mean"] for r in rows])),
                "zero_imputation_mean": float(np.mean([r["zeroimp_dp_mean"] for r in rows])),
                "windows_2s": int(sum(r["n_windows_used"] for r in rows)),
                "windows_gap60": int(sum(r["gap60_n_windows"] for r in rows)),
            }

    # ---- size curve ------------------------------------------------------------
    keys = ("share_full_dp", "share_full_b0", "share_identified", "unident_notional_dp", "unident_notional_b0",
            "dp_identified_mean", "dp_all_mean_same_windows", "dp_depthpenalty_mean")
    for sym in MAIN + (CONTROL,):
        rows = [r for d, r in cells.get((sym, *H1), {}).items() if d[:7] not in excl.get(sym, set())]
        if rows and f"size{SIZE_GRID_USD[0]}_share_full_dp" in rows[0]:
            out["size_curve"][sym] = {str(q): {k: float(np.nanmean([r[f"size{q}_{k}"] for r in rows])) for k in keys}
                                      for q in SIZE_GRID_USD}

    # ---- latency curves (descriptive) ---------------------------------------------
    for (sym, T, L) in sorted(cells):
        rows = [r for d, r in cells[(sym, T, L)].items() if d[:7] not in excl.get(sym, set())]
        x = np.array([r["dp_mean"] for r in rows])
        t = hac_test(x)
        out["latency_curve"].setdefault(sym, []).append(
            {"T_ms": T, "L_ms": L, "dp_mean": t["mean"], "se_hac": t["se_hac"],
             "se_hac20": hac_test(x, lag=ROBUST_LAG)["se_hac"], "n_days": t["n_days"],
             "b2_mean": float(np.mean([r["b2_mean"] for r in rows])),
             "pred_mean": float(np.mean([r["pred_mean"] for r in rows])),
             "ub_mean": float(np.mean([r["ub_mean"] for r in rows]))})

    # ---- H2 descriptive (bp and share of UB) ------------------------------------------
    for sym, res in out["per_contract"].items():
        out["h2_descriptive"][sym] = {"rel_tick_bp_screening": REL_TICK_BP_SCREEN[sym],
                                      "dp_ticks": res["dp"]["mean"],
                                      "dp_bp_approx": res["dp"]["mean"] * REL_TICK_BP_SCREEN[sym],
                                      "dp_share_of_ub": res["dp"]["mean"] / res["ub"]["mean"]}

    if a.period == "val":
        means = {s: out["per_contract"][s]["dp"]["mean"] for s in MAIN if s in out["per_contract"]}
        out["stopping_rule"] = {"h1_cell_means": means, "triggered": bool(means) and all(v < 0.02 for v in means.values())}

    path = ROOT / "outputs" / f"{tagdir}_summary.json"
    path.write_text(json.dumps(out, indent=2, default=float, ensure_ascii=False))

    print(f"== {tagdir}: H1 cell T=10s L=100ms ==")
    for sym, res in out["per_contract"].items():
        r = res["dp"]
        print(f"{sym:9s} n={res['n_days']} dp {r['mean']:.4f} se {r['se_hac']:.4f}/lag20 {r['hac_lag20']['se_hac']:.4f} "
              f"b2/dp {res['b2_over_dp']:.3f} pess {res.get('sc_pess', {}).get('mean', float('nan')):.4f} "
              f"posdays {res['share_days_dp_positive']:.2f}")
    h = out["H1"]
    print("H1:", h["label"], "|", h["statement"], "| mean", round(h["frozen_hac"]["mean"], 4),
          "p_frozen", f"{h['frozen_hac']['p_one_sided']:.2g}", "p_lag20", f"{h['hac_lag20']['p_one_sided']:.2g}",
          "boot20", h["block_bootstrap20"].get("ci95"), "lower5", h["block_bootstrap20"].get("lower5"))
    print("PV1:", out["PV1_post_validation"]["holds"], round(out["PV1_post_validation"]["hac_lag20"]["mean"], 4),
          f"p20={out['PV1_post_validation']['hac_lag20']['p_one_sided']:.2g}")
    print("PV2:", out["PV2_post_validation"]["holds"], out["PV2_post_validation"]["bootstrap20"])
    print("gap:", out["gap_sensitivity"])
    for sym, sc in out["size_curve"].items():
        print("size", sym, {q: (round(v["share_identified"], 3), round(v["unident_notional_dp"], 4),
                                round(v["dp_identified_mean"], 4), round(v["dp_depthpenalty_mean"], 4)) for q, v in sc.items()})
    if "stopping_rule" in out:
        print("stopping rule:", out["stopping_rule"])


if __name__ == "__main__":
    main()
