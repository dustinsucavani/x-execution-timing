"""Day-by-day check of the exploratory replay against the archived final-test outputs
. Tolerance 1e-9 tick (bp factor: 1e-9 relative).

usage: python -B scripts/xr_check_archive.py [--out outputs/exploratory]
"""
import argparse
import collections
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAIN = ("ADAUSDT", "XRPUSDT", "DOGEUSDT")
TOL = 1e-9
H1_FIELDS = {"dp": "dp", "b1": "random", "b2": "threshold", "b3": "myopic", "ub": "oracle"}
SCEN = ("DEPTH", "BUSY", "OBSLAG", "EVTFILL", "PESS")
L_GRID = (10, 50, 100, 200, 500, 1000)


def load_jsonl(p):
    return [json.loads(x) for x in pathlib.Path(p).read_text().splitlines()] if pathlib.Path(p).exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "exploratory"))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    bp = {(r["symbol"], r["date"]): r["rel_tick_bp"]
          for r in json.loads((ROOT / "outputs/post_test_correction/bp_conversion_test.json").read_text())["days"]}
    res = {"tolerance_ticks": TOL, "per_symbol": {}, "mismatches": []}
    for sym in MAIN:
        arch = {}
        arch_status = {}
        for r in load_jsonl(ROOT / "outputs" / "test" / f"{sym}.jsonl"):
            if r["kind"] == "cell" and r["T_ms"] == 10_000 and not r.get("empty"):
                arch[(r["replay_date"], r["L_ms"])] = r
            elif r["kind"] == "pair_done":
                arch_status[r["replay_date"]] = r["status"]
        days = {r["replay_date"]: r for r in load_jsonl(out / "days" / f"{sym}.jsonl") if r.get("kind") == "pair_done"}
        new = collections.defaultdict(dict)
        for r in load_jsonl(out / "daily" / f"{sym}.jsonl"):
            if r["group"] == "all":
                new[r["date"]][(r["config"], r["policy"], r["side"])] = r["saving"]
        n_cmp, max_abs = 0, collections.defaultdict(float)

        def cmp(date, field, mine, ref, tol=TOL):
            nonlocal n_cmp
            n_cmp += 1
            d = abs(mine - ref) if ref is not None and mine is not None else float("inf")
            max_abs[field] = max(max_abs[field], d)
            if not d <= tol:
                res["mismatches"].append({"symbol": sym, "date": date, "field": field, "new": mine, "archive": ref})

        status_match = all(days.get(d, {}).get("status") == s for d, s in arch_status.items() if d in days)
        for date, pdone in sorted(days.items()):
            if pdone["status"] != "ok":
                continue
            nd = new[date]
            both = lambda c, p: 0.5 * (nd[(c, p, "sell")] + nd[(c, p, "buy")])  # noqa: E731
            for L in L_GRID:
                ref = arch.get((date, L))
                if ref is None:
                    res["mismatches"].append({"symbol": sym, "date": date, "field": f"missing_archive_L{L}"})
                    continue
                c = f"S0|L{L}|BASE"
                cell = pdone["cells"][str(L)]
                cmp(date, f"L{L}_n_windows", cell["n_S0"], ref["n_windows_used"], 0)
                cmp(date, f"L{L}_pred", 0.5 * (cell["sell_pred_mean"] + cell["buy_pred_mean"]), ref["pred_mean"])
                cmp(date, f"L{L}_n_states", cell["n_states"], ref["n_states"], 0)
                for k in ("dp", "b2", "ub"):
                    cmp(date, f"L{L}_{k}", both(c, H1_FIELDS[k]), ref[f"{k}_mean"])
                if L == 100:
                    for k, pol in H1_FIELDS.items():
                        for s in ("sell", "buy"):
                            cmp(date, f"L100_{s}_{k}", nd[(c, pol, s)], ref[f"{s}_{k}_mean"])
                    cmp(date, "L100_b1", both(c, "random"), ref["b1_mean"])
                    cmp(date, "L100_b3", both(c, "myopic"), ref["b3_mean"])
                    for s in ("sell", "buy"):
                        cmp(date, f"L100_{s}_theta", cell[f"{s}_theta"], ref[f"{s}_b2_theta"], 0)
                    for scn in SCEN:
                        cmp(date, f"L100_sc_{scn.lower()}", both(f"S0|L100|{scn}", "dp"), ref[f"sc_{scn.lower()}_mean"])
                    cmp(date, "busy_threshold", pdone["busy_threshold_est_p90"], ref["busy_threshold_est_p90"], 0)
            b = bp.get((sym, date))
            if b is not None:
                cmp(date, "rel_tick_bp", pdone["rel_tick_bp"], b, 1e-9 * b)
        res["per_symbol"][sym] = {
            "replay_days_ok": sum(1 for r in days.values() if r["status"] == "ok"),
            "replay_days_total": len(days),
            "skipped": sorted(d for d, r in days.items() if r["status"] != "ok"),
            "archive_ok_days": sum(1 for s in arch_status.values() if s == "ok"),
            "status_matches_archive_on_common_days": status_match,
            "n_comparisons": n_cmp, "max_abs_diff": dict(max_abs)}
    res["n_mismatches"] = len(res["mismatches"])
    (out / "archive_check.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "mismatches"}, indent=1, default=float))
    for m in res["mismatches"][:20]:
        print("MISMATCH", m)


if __name__ == "__main__":
    main()
