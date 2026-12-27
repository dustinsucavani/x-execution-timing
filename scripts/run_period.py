"""Run estimate-on-k / replay-on-k+1 over a period for one contract.

usage: run_period.py --symbol DOGEUSDT --period dev|val [--cells h1|all]

Writes outputs/<period>/<symbol>.jsonl: one row per (replay date, T, L) plus one
`day` row per loaded day (quality, tick report). Only the H1 cell runs the fill
scenarios. Replay dates are restricted to the requested period;
the estimation day may be the last day of the previous period (rolling design).
"""
import argparse
import datetime as dt
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Post-test maintenance (2026-11-11): data root from XEXEC_DATA_DIR, default <project>/data.
# During the study the data lived at <monorepo>/data/x_binance; results are unaffected.
DATA_ROOT = pathlib.Path(os.environ.get("XEXEC_DATA_DIR", ROOT / "data"))
sys.path.insert(0, str(ROOT))

from xexec import isolation as iso  # noqa: E402
from xexec.screening import Q_USDT, load_grid, ref_ticks  # noqa: E402
from xexec.pipeline import evaluate_pair  # noqa: E402

DATA = DATA_ROOT / "bookTicker"
H1 = (10_000, 100)
T_GRID = (10_000, 60_000)
L_GRID = (10, 50, 100, 200, 500, 1000)


def period_days(period):
    if period == "dev":
        return iso.days(iso.DEV_START, iso.DEV_END)
    if period == "val":
        return iso.days(iso.VAL_START, iso.VAL_END)
    if period == "test":
        # reading these files still requires isolation.MAX_ALLOWED_DATE to be raised
        return iso.days(iso.FINAL_TEST_START, iso.FINAL_TEST_END)
    raise SystemExit(f"unknown period {period}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--period", required=True)
    ap.add_argument("--cells", default="all")
    ap.add_argument("--max-days", type=int, default=0)
    ap.add_argument("--replay-every", type=int, default=1,
                    help="BTCUSDT control: replay only every k-th day counted from --replay-anchor")
    ap.add_argument("--replay-anchor", default="2023-05-20")
    ap.add_argument("--out-tag", default="", help="output directory = outputs/<period><out-tag>")
    a = ap.parse_args()
    refs = ref_ticks(DATA_ROOT / "exchangeinfo" / "exchangeInfo_2026-11-10.json")
    replay_days = period_days(a.period)
    if a.replay_every > 1:
        anchor = dt.date.fromisoformat(a.replay_anchor)
        replay_days = [d for d in replay_days if (d - anchor).days % a.replay_every == 0]
    if a.max_days:
        replay_days = replay_days[: a.max_days]
    cells = [H1] if a.cells == "h1" else [(T, L) for T in T_GRID for L in L_GRID]
    out_dir = ROOT / "outputs" / f"{a.period}{a.out_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{a.symbol}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            r = json.loads(line)
            if r.get("kind") == "pair_done":
                done.add(r["replay_date"])
    cache = {}

    def get(d):
        if d in cache:
            return cache[d]
        p = DATA / a.symbol / f"{a.symbol}-bookTicker-{d.isoformat()}.zip"
        if not p.exists():
            cache[d] = (None, {"date": d.isoformat(), "status": "missing"})
        else:
            try:
                g, info = load_grid(p, refs[a.symbol])
                info["status"] = "bad_day" if info["bad_day"] else "ok"
                cache[d] = (g, info)
            except iso.IsolationError:
                raise  # never swallow an isolation violation as a "bad day"
            except Exception as e:  # noqa: BLE001 - recorded
                cache[d] = (None, {"date": d.isoformat(), "status": "error", "error": repr(e)})
        with open(out_path, "a") as f:
            f.write(json.dumps({"kind": "day", "symbol": a.symbol, **cache[d][1]}, default=str) + "\n")
        return cache[d]

    for rd in replay_days:
        if rd.isoformat() in done:
            continue
        ed = rd - dt.timedelta(days=1)
        if ed < iso.DEV_START:
            continue
        t0 = time.time()
        ge, ie = get(ed)
        gr, ir = get(rd)
        for k in list(cache):
            if k < ed:
                del cache[k]
        rows = []
        status = "ok"
        if ge is None or gr is None or ie["status"] != "ok" or ir["status"] != "ok":
            status = "skipped_bad_or_missing"
        elif ie["tick_inferred"] != ir["tick_inferred"]:
            status = "skipped_tick_change"
        else:
            tick = ir["tick_inferred"]
            for T, L in cells:
                r = evaluate_pair(ge, gr, T, L, tick, Q_USDT, a.symbol, scenarios=(T, L) == H1)
                rows.append({"kind": "cell", "symbol": a.symbol, "period": a.period,
                             "replay_date": rd.isoformat(), "est_date": ed.isoformat(), **r})
        with open(out_path, "a") as f:
            for r in rows:
                f.write(json.dumps(r, default=float) + "\n")
            f.write(json.dumps({"kind": "pair_done", "replay_date": rd.isoformat(), "status": status,
                                "secs": round(time.time() - t0, 1)}) + "\n")
        h1 = next((r for r in rows if (r["T_ms"], r["L_ms"]) == H1), None)
        print(a.symbol, rd, status, f"{time.time() - t0:.1f}s",
              "" if h1 is None else f"dp={h1.get('dp_mean', float('nan')):.4f} pred={h1.get('pred_mean', float('nan')):.4f}",
              flush=True)


if __name__ == "__main__":
    main()
