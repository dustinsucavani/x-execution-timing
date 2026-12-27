"""Exploratory replay over a date range for one contract, streaming raw files one day at a time.

Each raw day file is downloaded into --tmp-dir, verified against Binance's .CHECKSUM and
against the SHA-256 recorded in the 2026-11-11 deletion manifest, parsed, and deleted at
once (only files this run downloaded are deleted). At most one raw file per process is on
disk at any time. Outputs (under --out, default outputs/exploratory):
  order_log/<SYM>/<date>.parquet   order log of the replay day
  orders/<SYM>/<date>.parquet      every window with its sample membership
  daily/<SYM>.jsonl                daily aggregates computed from the order log
  days/<SYM>.jsonl                 day loads (status, checksums, disk use) and pair summaries

usage: XEXEC_DATA_DIR=... python -B scripts/xr_run.py --symbol DOGEUSDT --start 2023-12-04 --end 2024-03-30
"""
import argparse
import gc
import datetime as dt
import json
import os
import pathlib
import shutil
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xexec import isolation as iso  # noqa: E402
from xexec.download import download_day  # noqa: E402
from xexec.screening import ref_ticks  # noqa: E402
from xreplay import evaluate, orderlog  # noqa: E402
from xreplay.book import DayBook  # noqa: E402
from xreplay.runner import process_pair  # noqa: E402

DATA_ROOT = pathlib.Path(os.environ.get("XEXEC_DATA_DIR", ROOT / "data"))


def load_manifest(path):
    out = {}
    if path and pathlib.Path(path).exists():
        for line in pathlib.Path(path).read_text().splitlines()[1:]:
            sym, d, nbytes, sha = line.split("\t")[:4]
            out[(sym, d)] = (int(nbytes), sha)
    return out


def dir_bytes(p):
    return sum(f.stat().st_size for f in pathlib.Path(p).rglob("*") if f.is_file())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--manifest", default=str(DATA_ROOT / "bookTicker_DELETED_20261111_manifest.tsv"))
    ap.add_argument("--exchangeinfo", default=str(DATA_ROOT / "exchangeinfo" / "exchangeInfo_2026-11-10.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "exploratory"))
    a = ap.parse_args()
    sym = a.symbol
    out = pathlib.Path(a.out)
    tmp = pathlib.Path(a.tmp_dir) / sym
    tmp.mkdir(parents=True, exist_ok=True)
    refs = ref_ticks(a.exchangeinfo)
    manifest = load_manifest(a.manifest)
    days_path = out / "days" / f"{sym}.jsonl"
    daily_path = out / "daily" / f"{sym}.jsonl"
    for p in (days_path, daily_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if days_path.exists():
        for line in days_path.read_text().splitlines():
            r = json.loads(line)
            if r.get("kind") == "pair_done":
                done.add(r["replay_date"])

    def emit(path, rec):
        with open(path, "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")

    def load(d):
        rec = {"kind": "day", "symbol": sym, "date": d.isoformat()}
        ck = tmp / f"{sym}-bookTicker-{d.isoformat()}.zip.CHECKSUM"
        zp = tmp / f"{sym}-bookTicker-{d.isoformat()}.zip"
        ck_existed, zp_existed = ck.exists(), zp.exists()
        st = download_day(sym, d, tmp.parent)
        rec["download"] = st
        book = None
        try:
            if st["status"] in ("ok", "ok_cached"):
                m = manifest.get((sym, d.isoformat()))
                rec["manifest_sha256_match"] = None if m is None else (m[1] == st["sha256"])
                rec["bytes"] = zp.stat().st_size
                rec["peak_tmp_bytes"] = dir_bytes(tmp.parent)
                book = DayBook.load(zp, sym, refs[sym])
                rec.update({k: v for k, v in book.info.items() if not isinstance(v, (list, dict))})
                rec["status"] = "bad_day" if book.info["bad_day"] else "ok"
            else:
                rec["status"] = "missing"
        except iso.IsolationError:
            raise
        except Exception as e:  # noqa: BLE001 - recorded
            rec["status"], rec["error"] = "error", repr(e)
            book = None
        finally:
            for f, existed in ((zp, zp_existed), (ck, ck_existed)):
                if not existed and f.exists():
                    f.unlink()
            rec["free_disk_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 2)
        emit(days_path, rec)
        return book, rec

    start, end = iso.as_date(a.start), iso.as_date(a.end)
    est = None
    for rd in iso.days(start, end):
        if rd.isoformat() in done:
            est = None
            continue
        t_start = time.time()
        ed = rd - dt.timedelta(days=1)
        if est is None or est[1]["date"] != ed.isoformat():
            est = load(ed)
        rep = load(rd)
        (be, ie), (br, ir) = est, rep
        status = "ok"
        if be is None or br is None or ie["status"] != "ok" or ir["status"] != "ok":
            status = "skipped_bad_or_missing"
        elif be.tick != br.tick:
            status = "skipped_tick_change"
        summ = {}
        if status == "ok":
            orders, log, summ = process_pair(be, br)
            lp = out / "order_log" / sym / f"{rd.isoformat()}.parquet"
            orderlog.write(log, lp, br.start, 10_000)
            op = out / "orders" / sym / f"{rd.isoformat()}.parquet"
            op.parent.mkdir(parents=True, exist_ok=True)
            orders.to_parquet(op, index=False, compression="zstd")
            daily = evaluate.daily_from_log(orderlog.read(lp))  # from the log on disk
            for r in daily.to_dict("records"):
                emit(daily_path, {"symbol": sym, "date": rd.isoformat(), **r})
            summ["log_bytes"] = lp.stat().st_size
            summ["log_rows"] = int(len(log))
        emit(days_path, {"kind": "pair_done", "symbol": sym, "replay_date": rd.isoformat(), "est_date": ed.isoformat(),
                         "status": status, "secs": round(time.time() - t_start, 1), **summ})
        if br is not None:
            br._arr.clear()  # replay-day lookups are not needed when it becomes the estimation day
        est = rep
        del be, br, rep
        gc.collect()
        print(sym, rd, status, f"{time.time() - t_start:.1f}s", summ.get("log_bytes", ""), flush=True)


if __name__ == "__main__":
    main()
