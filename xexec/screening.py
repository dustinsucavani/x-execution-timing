"""Contract screening metrics."""
from __future__ import annotations

import json
import pathlib

import numpy as np

from .grid import DayGrid, Records, day_quality
from .io import read_day
from .ticks import tick_report

Q_USDT = 100.0
CANDIDATES = ("DOGEUSDT", "XRPUSDT", "ADAUSDT", "TRXUSDT", "XLMUSDT", "1000SHIBUSDT")
CONTROL = "BTCUSDT"


def ref_ticks(exinfo_path) -> dict:
    d = json.loads(pathlib.Path(exinfo_path).read_text())
    out = {}
    for s in d["symbols"]:
        for f in s["filters"]:
            if f["filterType"] == "PRICE_FILTER":
                out[s["symbol"]] = float(f["tickSize"])
    return out


def load_grid(path, ref_tick):
    df, rinfo = read_day(path)
    tr = tick_report(df["best_bid_price"].to_numpy(), df["best_ask_price"].to_numpy(), ref_tick)
    rec, off = Records.from_frame(df, tr["tick_inferred"])
    from .isolation import date_from_filename
    d = date_from_filename(pathlib.Path(path).name)
    g = DayGrid(rec, d)
    return g, {**rinfo, **tr, **day_quality(rec, d), "date": d.isoformat()}


def day_metrics(g: DayGrid, tick: float) -> dict:
    ok = g.obs.found
    spread = (g.obs.ask - g.obs.bid)[ok]
    mid = g.mid_price(tick)[ok]
    bid_px = g.obs.bid[ok] * tick
    ask_px = g.obs.ask[ok] * tick
    notional = np.minimum(g.obs.bq[ok] * bid_px, g.obs.aq[ok] * ask_px)
    return {
        "share_spread_1tick": float(np.mean(spread == 1)),
        "share_crossed": float(np.mean(spread <= 0)),
        "rel_tick_bp_median": float(np.median(tick / mid) * 1e4),
        "mid_median": float(np.median(mid)),
        "best_notional_min_side_p5": float(np.quantile(notional, 0.05)),
        "best_notional_min_side_median": float(np.median(notional)),
        "updates_per_s": float(len(g.rec.uid) / 86_400),
    }


def evaluate_candidate(day_rows: list[dict], pooled_p5: float) -> dict:
    ticks = {r["tick_inferred"] for r in day_rows}
    c1 = float(np.median([r["share_spread_1tick"] for r in day_rows]))
    c2 = float(np.median([r["rel_tick_bp_median"] for r in day_rows]))
    return {
        "c1_spread_1tick_median": c1, "c1_pass": c1 >= 0.95,
        "c2_rel_tick_bp": c2, "c2_pass": c2 >= 0.5,
        "c3_p5_notional_pooled": pooled_p5, "c3_pass": pooled_p5 >= 10 * Q_USDT,
        "c4_ticks_seen": sorted(ticks), "c4_pass": len(ticks) == 1,
        "off_grid_records_total": int(sum(r["n_off_grid"] for r in day_rows)),
        "tick_matches_current_rule": all(r["matches_ref"] for r in day_rows),
    }
