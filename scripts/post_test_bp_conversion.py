"""POST-TEST CORRECTION (unit conversion only; added 2026-11-11 after the final test).

The final-test report converted tick savings to basis points with the relative tick of
the screening period (`REL_TICK_BP_SCREEN` in summarize.py). Prices rose during the test
period, so that conversion overstated the bp values. This script redoes the conversion
with each replay day's own reference price.

What it does:
  - For every replay day already present in outputs/<period>/<SYM>.jsonl, it reads that
    day's raw bookTicker file and computes the reference relative tick
        rel_tick_bp(day) = 1e4 * mean over the 100 ms event_time grid of 1 / mid_ticks,
    using only grid points with an uncrossed book.
  - It multiplies the stored daily tick values (dp, b2, ub, sc_pess) by rel_tick_bp(day).

What it does NOT do: it re-estimates nothing, replays nothing, tests nothing, and does not
read or modify the stored day-level results except to multiply them by a price factor.
The original tick results and summaries are left untouched.

Usage:
  XEXEC_DATA_DIR=/path/to/x_binance python -I -B scripts/post_test_bp_conversion.py --periods dev val test
"""
import argparse
import collections
import datetime as dt
import json
import multiprocessing as mp
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xexec.grid import DayGrid, Records  # noqa: E402
from xexec.io import read_day  # noqa: E402

DATA = pathlib.Path(os.environ.get("XEXEC_DATA_DIR", ROOT / "data")) / "bookTicker"
MAIN = ("ADAUSDT", "XRPUSDT", "DOGEUSDT")
CONTROL = "BTCUSDT"
H1 = (10_000, 100)
FIELDS = ("dp", "b2", "ub", "sc_pess")
OUT = ROOT / "outputs" / "post_test_correction"


def rel_tick_bp(job):
    sym, date, tick = job
    df, _ = read_day(DATA / sym / f"{sym}-bookTicker-{date}.zip")
    rec, _ = Records.from_frame(df, tick)
    g = DayGrid(rec, dt.date.fromisoformat(date))
    ok = ~g.obs.crossed
    mid = 0.5 * (g.obs.bid[ok] + g.obs.ask[ok]).astype(np.float64)
    return sym, date, {"rel_tick_bp": float(1e4 * np.mean(1.0 / mid)),
                       "mean_mid_price": float(np.mean(mid) * tick), "tick": tick, "n_grid": int(ok.sum())}


def load_period(period):
    cells, ticks = {}, {}
    for sym in MAIN + (CONTROL,):
        p = ROOT / "outputs" / period / f"{sym}.jsonl"
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r["kind"] == "day" and "tick_inferred" in r:
                ticks[(sym, r["date"])] = r["tick_inferred"]
            elif r["kind"] == "cell" and not r.get("empty") and (r["T_ms"], r["L_ms"]) == H1:
                cells[(sym, r["replay_date"])] = r
    return cells, ticks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--periods", nargs="+", default=["test"], choices=["dev", "val", "test"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for period in a.periods:
        cells, ticks = load_period(period)
        jobs = sorted((s, d, ticks[(s, d)]) for (s, d) in cells)
        with mp.Pool(a.workers) as pool:
            ref = {(s, d): v for s, d, v in pool.imap_unordered(rel_tick_bp, jobs, chunksize=2)}
        days = []
        for (s, d), r in sorted(cells.items()):
            f = ref[(s, d)]["rel_tick_bp"]
            row = {"symbol": s, "date": d, **ref[(s, d)]}
            for m in FIELDS:
                row[f"{m}_ticks"] = r[f"{m}_mean"]
                row[f"{m}_bp"] = r[f"{m}_mean"] * f
            days.append(row)
        by = collections.defaultdict(list)
        for row in days:
            by[row["symbol"]].append(row)
        summ = {}
        for s, rows in by.items():
            summ[s] = {"n_days": len(rows),
                       "rel_tick_bp_mean": float(np.mean([r["rel_tick_bp"] for r in rows])),
                       "rel_tick_bp_min": float(np.min([r["rel_tick_bp"] for r in rows])),
                       "rel_tick_bp_max": float(np.max([r["rel_tick_bp"] for r in rows])),
                       **{f"{m}_ticks_mean": float(np.mean([r[f"{m}_ticks"] for r in rows])) for m in FIELDS},
                       **{f"{m}_bp_mean": float(np.mean([r[f"{m}_bp"] for r in rows])) for m in FIELDS}}
            summ[s]["dp_share_of_ub"] = summ[s]["dp_ticks_mean"] / summ[s]["ub_ticks_mean"]
        pooled_day = collections.defaultdict(list)
        for row in days:
            if row["symbol"] in MAIN:
                pooled_day[row["date"]].append(row)
        pdays = sorted(pooled_day)
        summ["POOLED_MAIN"] = {"n_days": len(pdays),
                               **{f"{m}_bp_mean": float(np.mean([np.mean([r[f"{m}_bp"] for r in pooled_day[d]])
                                                                 for d in pdays])) for m in FIELDS},
                               **{f"{m}_ticks_mean": float(np.mean([np.mean([r[f"{m}_ticks"] for r in pooled_day[d]])
                                                                    for d in pdays])) for m in FIELDS}}
        summ["POOLED_MAIN"]["dp_share_of_ub"] = summ["POOLED_MAIN"]["dp_ticks_mean"] / summ["POOLED_MAIN"]["ub_ticks_mean"]
        out = {"label": "POST-TEST CORRECTION: unit conversion only; tick results unchanged",
               "period": period, "method": "rel_tick_bp(day) = 1e4 * mean_grid(1/mid_ticks), 100 ms event_time grid",
               "summary": summ, "days": days}
        (OUT / f"bp_conversion_{period}.json").write_text(json.dumps(out, indent=1))
        print(period, json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in summ.items()}, indent=1))


if __name__ == "__main__":
    main()
