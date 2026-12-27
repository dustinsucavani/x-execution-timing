"""Two single-order case replays chosen by a random draw fixed before the run.

Pool: DP orders at T = 10 s, L = 100 ms, BASE, sample S0, sorted by (contract, date, side,
order id). Saving case: sent after waiting (n > 0) and saving > 0. Costlier case: n > 0 and
saving < 0. One draw from each with numpy.random.default_rng(20261222), saving case first.

Each case is replayed again from the raw files (re-downloaded, verified, deleted at the
end): the book records around the window, what the DP policy saw at each step and why it
waited or sent, the arrival, the record hit and the cost. The replay must reproduce the
order-log row exactly.

Writes <name>.md, <name>.json and <name>_records.csv (full replay with raw book records: local only,
gitignored) and <name>_summary.md (no raw records: committed).

usage: XEXEC_DATA_DIR=... python -B scripts/xr_case.py --tmp-dir DIR [--out outputs/exploratory]
       python -B scripts/xr_case.py --render-only     (rewrite the .md files from the local JSON and CSV)
"""
import argparse
import datetime as dt
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xexec.download import download_day  # noqa: E402
from xexec.screening import ref_ticks  # noqa: E402
from xreplay import evaluate, orderlog  # noqa: E402
from xreplay.book import DayBook  # noqa: E402
from xreplay.engine import run_policy  # noqa: E402
from xreplay.execution import SCENARIOS, ExecutionSim  # noqa: E402
from xreplay.orders import OrderBatch, make_batch  # noqa: E402
from xreplay.policies import DPPolicy, FitContext, Immediate, Policy, Threshold  # noqa: E402

DATA_ROOT = pathlib.Path(os.environ.get("XEXEC_DATA_DIR", ROOT / "data"))
MAIN = ("ADAUSDT", "XRPUSDT", "DOGEUSDT")
SEED = 20261222
T_MS, L_MS = 10_000, 100
CFG = "S0|L100|BASE"


def build_pool(out):
    parts = []
    for sym in sorted(MAIN):
        for f in sorted((out / "order_log" / sym).glob("*.parquet")):
            df = orderlog.read(f, configs=[CFG])
            df = df[df["policy"].isin(["dp", "immediate"])]
            s = evaluate.with_savings(df)
            s = s[s["policy"] == "dp"].assign(symbol=sym, date=f.stem)
            parts.append(s[["symbol", "date", "side", "order_id", "tau", "saving", "fill_px", "fill_uid"]])
    pool = pd.concat(parts, ignore_index=True).sort_values(["symbol", "date", "side", "order_id"], kind="stable")
    return pool.reset_index(drop=True)


class Trace(Policy):
    """Wraps the DP policy and records, for the single order, what it saw and why it acted."""

    def __init__(self, inner: DPPolicy):
        self.inner, self.name, self.steps, self.done = inner, inner.name, [], False

    def start(self, ctx):
        self.inner.start(ctx)

    def decide(self, step):
        send = self.inner.decide(step)
        if not self.done:
            ex = self.inner.explain(step.n, float(step.imb[0]))
            self.steps.append({"n": step.n, "t_ms": int(step.t_ms[0]), "obs_event_ms": int(step.last_event_ms[0]),
                               "bid": int(step.bid[0]), "bq": float(step.bq[0]), "ask": int(step.ask[0]),
                               "aq": float(step.aq[0]), "imb": float(step.imb[0]), **ex,
                               "action": "SEND" if (send[0] or step.n == step.N) else "WAIT"})
            self.done = bool(send[0]) or step.n == step.N
        return send


def fetch(sym, d, tmp, refs):
    st = download_day(sym, d, tmp)
    if st["status"] not in ("ok", "ok_cached"):
        raise SystemExit(f"download failed: {st}")
    zp = tmp / sym / f"{sym}-bookTicker-{d.isoformat()}.zip"
    try:
        book = DayBook.load(zp, sym, refs[sym])
    finally:
        for f in (zp, zp.with_name(zp.name + ".CHECKSUM")):
            if f.exists():
                f.unlink()
    return book, st["sha256"]


def hhmmss(ms):
    return dt.datetime.fromtimestamp(ms / 1000, tz=dt.timezone.utc).strftime("%H:%M:%S.%f")[:-3]


def replay_case(name, row, tmp, refs, pool_size, draw_index, out):
    sym, side, oid = row["symbol"], row["side"], int(row["order_id"])
    rd = dt.date.fromisoformat(row["date"])
    est, sha_e = fetch(sym, rd - dt.timedelta(days=1), tmp, refs)
    rep, sha_r = fetch(sym, rd, tmp, refs)
    full = make_batch(rep, T_MS, L_MS, "S0")
    sel = full.order_id == oid
    batch = OrderBatch(**{**full.__dict__, "order_id": full.order_id[sel], "k0": full.k0[sel], "t0_ms": full.t0_ms[sel]})
    ctx = FitContext(est=est, side=side, T_ms=T_MS, L_ms=L_MS, N=batch.N)
    dpp, thr = DPPolicy(), Threshold()
    dpp.fit(ctx)
    thr.fit(ctx)
    ex = ExecutionSim(rep, L_MS, SCENARIOS["BASE"])
    tr = Trace(dpp)
    f_dp = ex.execute(batch, side, run_policy(tr, rep, batch, side))
    f_im = ex.execute(batch, side, run_policy(Immediate(), rep, batch, side))
    f_th = ex.execute(batch, side, run_policy(thr, rep, batch, side))
    X = ex.value_matrix(batch, side)[0]
    assert int(f_dp.tau[0]) == int(row["tau"]) and int(f_dp.fill_px[0]) == int(row["fill_px"]), "log mismatch"
    assert int(f_dp.fill_uid[0]) == int(row["fill_uid"]), "log mismatch (record)"
    assert abs((f_dp.fill_value[0] - f_im.fill_value[0]) - row["saving"]) < 1e-12, "log mismatch (saving)"

    t0, tick = int(batch.t0_ms[0]), rep.tick
    r = rep.rec
    m = ((r.et >= t0 - 1000) & (r.et <= t0 + T_MS + L_MS)) | ((r.tt >= t0 - 1000) & (r.tt <= t0 + T_MS + L_MS))
    prev = np.nonzero(r.et < t0 - 1000)[0]
    if len(prev):
        m[prev[np.argmax(r.uid[prev])]] = True  # the record a trader sees at t0 - 1 s
    recs = pd.DataFrame({"update_id": r.uid[m], "transaction_ms_rel": r.tt[m] - t0, "event_ms_rel": r.et[m] - t0,
                         "bid": r.bid[m] * tick, "bid_qty": r.bq[m], "ask": r.ask[m] * tick, "ask_qty": r.aq[m]})
    recs = recs.sort_values("update_id").reset_index(drop=True)
    recs["note"] = ""
    hit = recs["update_id"] == int(f_dp.fill_uid[0])
    recs.loc[hit, "note"] = "hit by the DP order at arrival"
    recs.loc[recs["update_id"] == int(f_im.fill_uid[0]), "note"] += "; hit by Immediate" if hit.any() else "hit by Immediate"

    o = rep.observed(0)
    mid0 = 0.5 * (o.bid[batch.k0[0]] + o.ask[batch.k0[0]])  # ticks
    sgn = 1 if side == "sell" else -1

    def cost_bp(px):  # cost against the mid seen at t0; positive = worse than mid
        return float(sgn * (mid0 - px) / mid0 * 1e4)

    saving_t = float(f_dp.fill_value[0] - f_im.fill_value[0])
    res = {"case": name, "evidence": "EXPLORATORY (final-test data already used)", "selection": {
        "rule": "random draw fixed before the run (docs/methods.md)", "seed": SEED, "pool_size": int(pool_size), "draw_index": int(draw_index)},
        "contract": sym, "replay_date": rd.isoformat(), "estimation_date": (rd - dt.timedelta(days=1)).isoformat(),
        "raw_sha256": {"estimation_day": sha_e, "replay_day": sha_r},
        "side": side, "order_id": oid, "q_usdt": 100.0, "tick": tick,
        "t0_utc": hhmmss(t0), "deadline_utc": hhmmss(t0 + T_MS), "latency_ms": L_MS, "N": batch.N,
        "mid_t0": float(mid0 * tick), "rel_tick_bp_at_t0": float(1e4 / mid0),
        "dp_states": int(len(dpp.edges) + 1), "dp_decile_edges": [float(x) for x in dpp.edges],
        "dp": {"tau": int(f_dp.tau[0]), "decision_utc": hhmmss(int(f_dp.decision_ms[0])),
               "arrival_utc": hhmmss(int(f_dp.arrival_ms[0])), "fill_price": float(f_dp.fill_px[0] * tick),
               "fill_record": int(f_dp.fill_uid[0]), "fill_qty_displayed": float(f_dp.fill_qty[0]),
               "order_qty_contracts": float(100.0 / (0.5 * (o.bid[batch.k0[0] + f_dp.tau[0]] + o.ask[batch.k0[0] + f_dp.tau[0]]) * tick)),
               "cost_vs_mid_t0_bp": cost_bp(f_dp.fill_px[0])},
        "immediate": {"arrival_utc": hhmmss(int(f_im.arrival_ms[0])), "fill_price": float(f_im.fill_px[0] * tick),
                      "fill_record": int(f_im.fill_uid[0]), "cost_vs_mid_t0_bp": cost_bp(f_im.fill_px[0])},
        "threshold_same_order": {"theta": thr.theta, "tau": int(f_th.tau[0]), "fill_price": float(f_th.fill_px[0] * tick),
                                 "saving_ticks": float(f_th.fill_value[0] - f_im.fill_value[0])},
        "perfect_foresight": {"best_step": int(np.argmax(X)), "saving_ticks": float(X.max() - X[0])},
        "saving_vs_immediate_ticks": saving_t, "saving_vs_immediate_bp": float(saving_t * 1e4 / mid0),
        "saving_vs_immediate_usdt": float(saving_t / mid0 * 100.0),
        "steps": tr.steps}
    cdir = out / "cases"
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    recs.to_csv(cdir / f"{name}_records.csv", index=False)
    write_md(res, recs, cdir)
    return res


def write_md(res, recs, cdir):
    (cdir / f"{res['case']}.md").write_text(render(res, recs))
    (cdir / f"{res['case']}_summary.md").write_text(summary(res))


def reason(c):
    """Why the DP policy sent when it did, in the policy's own terms (expected costs, not a price forecast)."""
    s = c["steps"][-1]
    if s["n"] == c["N"]:
        return "this was the last allowed step, so the order was sent without comparing it with further waiting."
    return ("given the book state at that time, DP estimated that sending at once would cost less than the expected "
            f"cost of continuing to wait ({-s['send_value']:.4f} vs {-s['continue_value']:.4f} tick, "
            "relative to the price then displayed).")


def summary(c):
    """Case summary without the raw book records and the step-by-step book."""
    head = render(c, None).split("\n## ")[0].rstrip()
    return head + ("\n\nThe step-by-step book and the raw book records are not included in the repository; "
                   "`scripts/xr_case.py` regenerates them.\n")


def render(c, recs):
    tick = c["tick"]
    sd = "sell (hits the bid)" if c["side"] == "sell" else "buy (lifts the ask)"
    L = [f"# Case replay: {c['case'].replace('_', ' ')}", "",
         f"**{c['evidence']}.** Selected by a random draw fixed before the run (seed {c['selection']['seed']}, "
         f"draw {c['selection']['draw_index']} of {c['selection']['pool_size']:,} eligible orders).", "",
         f"- **Order:** {c['contract']}, {c['replay_date']}, {sd}, 100 USDT, window {c['t0_utc']} – {c['deadline_utc']} UTC "
         f"(order id {c['order_id']}). Must arrive by the deadline. Assumed latency {c['latency_ms']} ms.",
         f"- **Policy:** Stoikov–Waeber DP estimated on {c['estimation_date']} ({c['dp_states']} imbalance states). "
         "At each 100 ms step it compares the expected value of sending now with the expected value of waiting.",
         f"- **Book at start:** mid {c['mid_t0']:.6g}; one tick = {c['rel_tick_bp_at_t0']:.2f} bp.",
         f"- **DP:** sent at step {c['dp']['tau']} ({c['dp']['decision_utc']}), arrived {c['dp']['arrival_utc']}, "
         f"filled at {c['dp']['fill_price']:.6g} (record {c['dp']['fill_record']}, displayed quantity "
         f"{c['dp']['fill_qty_displayed']:,.0f} vs order {c['dp']['order_qty_contracts']:,.0f} contracts). "
         f"Cost vs mid at start: {c['dp']['cost_vs_mid_t0_bp']:.2f} bp.",
         f"- **Why it was sent then:** {reason(c)}",
         f"- **Immediate:** arrived {c['immediate']['arrival_utc']}, filled at {c['immediate']['fill_price']:.6g} "
         f"(record {c['immediate']['fill_record']}). Cost vs mid at start: {c['immediate']['cost_vs_mid_t0_bp']:.2f} bp.",
         f"- **Result:** DP saving vs Immediate = **{c['saving_vs_immediate_ticks']:+.0f} tick = "
         f"{c['saving_vs_immediate_bp']:+.2f} bp = {c['saving_vs_immediate_usdt']:+.4f} USDT** on this order.",
         f"- **Same order, other rules:** Threshold (θ = {c['threshold_same_order']['theta']:.3f}) sent at step "
         f"{c['threshold_same_order']['tau']}, saving {c['threshold_same_order']['saving_ticks']:+.0f} tick; perfect "
         f"foresight would send at step {c['perfect_foresight']['best_step']}, saving "
         f"{c['perfect_foresight']['saving_ticks']:+.0f} tick.", "",
         "## What the policy saw and decided", "",
         "Values are in ticks of the side's price (sell: bid; buy: −ask). *Send now* = expected fill value "
         "after the latency minus the value seen now; *wait* = expected value of waiting one step and acting "
         "optimally afterwards. The policy sends when send now ≥ wait.", "",
         "| Step | Decision time (UTC) | Record seen, published at | Bid × qty | Ask × qty | Imbalance | State | Send now | Wait | Action |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    t0 = None
    for s in c["steps"]:
        t0 = t0 or s["t_ms"]
        wait = "—" if s["continue_value"] != s["continue_value"] else f"{s['continue_value']:+.4f}"
        L.append(f"| {s['n']} | {hhmmss(s['t_ms'])} | {s['obs_event_ms'] - t0:+d} ms | {s['bid'] * tick:.6g} × {s['bq']:,.0f} | "
                 f"{s['ask'] * tick:.6g} × {s['aq']:,.0f} | {s['imb']:.3f} | {s['state']} | {s['send_value']:+.4f} | {wait} | "
                 f"**{s['action']}** |" if s["action"] == "SEND" else
                 f"| {s['n']} | {hhmmss(s['t_ms'])} | {s['obs_event_ms'] - t0:+d} ms | {s['bid'] * tick:.6g} × {s['bq']:,.0f} | "
                 f"{s['ask'] * tick:.6g} × {s['aq']:,.0f} | {s['imb']:.3f} | {s['state']} | {s['send_value']:+.4f} | {wait} | WAIT |")
    L += ["", "## Every book record from t0 − 1 s to the deadline + latency", "",
          "Times in ms relative to t0. *Engine* = transaction_time (when the book changed); *published* = event_time "
          "(when a trader could see it). Fills use the engine clock; decisions use the published clock.", "",
          "| update_id | Engine | Published | Bid | Bid qty | Ask | Ask qty | Note |", "|---|---|---|---|---|---|---|---|"]
    for r in recs.itertuples() if recs is not None else ():
        L.append(f"| {r.update_id} | {r.transaction_ms_rel:+d} | {r.event_ms_rel:+d} | {r.bid:.6g} | {r.bid_qty:,.0f} | "
                 f"{r.ask:.6g} | {r.ask_qty:,.0f} | {r.note.strip('; ')} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "exploratory"))
    ap.add_argument("--tmp-dir")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--exchangeinfo", default=str(DATA_ROOT / "exchangeinfo" / "exchangeInfo_2026-11-10.json"))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    if a.render_only:
        for name in ("saving_case", "costlier_case"):
            res = json.loads((out / "cases" / f"{name}.json").read_text())
            write_md(res, pd.read_csv(out / "cases" / f"{name}_records.csv", keep_default_na=False), out / "cases")
        return
    if not a.tmp_dir:
        ap.error("--tmp-dir is required")
    tmp = pathlib.Path(a.tmp_dir)
    tmp.mkdir(parents=True, exist_ok=True)
    refs = ref_ticks(a.exchangeinfo)
    pool = build_pool(out)
    save = pool[(pool["tau"] > 0) & (pool["saving"] > 0)].reset_index(drop=True)
    cost = pool[(pool["tau"] > 0) & (pool["saving"] < 0)].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    i, j = int(rng.integers(len(save))), int(rng.integers(len(cost)))
    summary = {"pool_dp_orders": int(len(pool)), "eligible_saving": int(len(save)), "eligible_costlier": int(len(cost)),
               "draws": {"saving_case": i, "costlier_case": j}}
    for name, df, k in (("saving_case", save, i), ("costlier_case", cost, j)):
        c = replay_case(name, df.iloc[k], tmp, refs, len(df), k, out)
        summary[name] = {kk: c[kk] for kk in ("contract", "replay_date", "side", "order_id", "saving_vs_immediate_ticks",
                                              "saving_vs_immediate_bp")}
    (out / "cases" / "selection.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
