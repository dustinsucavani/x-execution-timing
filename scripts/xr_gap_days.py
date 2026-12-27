"""Replay the four archive-gap days on the ex-ante sample S1.

usage: XEXEC_DATA_DIR=... python -B scripts/xr_gap_days.py --symbol ADAUSDT --tmp-dir DIR
Raw files are verified by download_day and deleted right after parsing."""
import argparse
import datetime as dt
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from xexec.screening import ref_ticks  # noqa: E402
from xreplay import evaluate  # noqa: E402
from xreplay.runner import process_pair  # noqa: E402
from xr_case import fetch  # noqa: E402

DATA_ROOT = pathlib.Path(os.environ.get("XEXEC_DATA_DIR", ROOT / "data"))
GAP_DAYS = ("2023-12-07", "2024-01-03", "2024-02-28", "2024-03-08")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--tmp-dir", required=True)
    a = ap.parse_args()
    refs = ref_ticks(DATA_ROOT / "exchangeinfo" / "exchangeInfo_2026-11-10.json")
    out = ROOT / "outputs" / "exploratory" / "gap_days"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for day in GAP_DAYS:
        d = dt.date.fromisoformat(day)
        est, _ = fetch(a.symbol, d - dt.timedelta(days=1), pathlib.Path(a.tmp_dir), refs)
        rep, _ = fetch(a.symbol, d, pathlib.Path(a.tmp_dir), refs)
        assert not est.info["bad_day"] and rep.info["bad_day"] and est.tick == rep.tick
        _, log, summ = process_pair(est, rep, l_grid=(100,), scenarios=False)
        for r in evaluate.daily_from_log(log).to_dict("records"):
            rows.append({"symbol": a.symbol, "date": day, "rel_tick_bp": summ["rel_tick_bp"],
                         "max_gap_ms": rep.info["max_gap_ms"], **r})
        print(a.symbol, day, "done", flush=True)
    (out / f"{a.symbol}.json").write_text(json.dumps(rows, indent=0, default=float))
