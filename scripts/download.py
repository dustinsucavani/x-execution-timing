"""CLI: download bookTicker days (date cap enforced in xexec.download / xexec.isolation).

usage: download.py --symbols A,B --dates 2023-05-20,2023-06-15
       download.py --symbols A --start 2023-05-18 --end 2023-12-03 [--every 7]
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

from xexec.download import download_day  # noqa: E402
from xexec.isolation import days  # noqa: E402

DATA = DATA_ROOT / "bookTicker"
LOG = ROOT / "outputs" / "download_log.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", required=True)
    ap.add_argument("--dates")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args()
    if a.dates:
        ds = [dt.date.fromisoformat(x) for x in a.dates.split(",")]
    else:
        ds = days(a.start, a.end)[:: a.every]
    with open(LOG, "a") as log:
        for sym in a.symbols.split(","):
            for d in ds:
                r = download_day(sym, d, DATA)
                r["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                log.write(json.dumps(r) + "\n")
                log.flush()
                print(sym, d, r["status"], flush=True)


if __name__ == "__main__":
    main()
