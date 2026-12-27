"""Date-capped downloader for Binance Vision USD-M bookTicker daily files.

Every requested date passes through isolation.assert_allowed before any network
call. Files are verified against the published SHA-256 .CHECKSUM and are never
overwritten once verified.
"""
from __future__ import annotations

import hashlib
import pathlib
import urllib.request

from .isolation import assert_allowed

BASE_URL = "https://data.binance.vision/data/futures/um/daily/bookTicker"
USER_AGENT = "research-downloader/1.0"


def file_name(symbol: str, d) -> str:
    d = assert_allowed(d)
    return f"{symbol}-bookTicker-{d.isoformat()}.zip"


def url_for(symbol: str, d) -> str:
    return f"{BASE_URL}/{symbol}/{file_name(symbol, d)}"


def _get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_day(symbol: str, d, root: pathlib.Path, fetch=_get) -> dict:
    """Download one day (cap enforced first). Returns a status record."""
    d = assert_allowed(d)
    dest_dir = pathlib.Path(root) / symbol
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = file_name(symbol, d)
    dest = dest_dir / name
    ck_path = dest_dir / (name + ".CHECKSUM")
    url = url_for(symbol, d)
    if not ck_path.exists():
        try:
            ck_path.write_bytes(fetch(url + ".CHECKSUM"))
        except Exception as e:  # noqa: BLE001 - recorded, not raised
            return {"symbol": symbol, "date": d.isoformat(), "status": "missing_checksum", "error": repr(e)}
    expected = ck_path.read_text().split()[0].strip().lower()
    if dest.exists() and sha256_file(dest) == expected:
        return {"symbol": symbol, "date": d.isoformat(), "status": "ok_cached", "sha256": expected}
    try:
        data = fetch(url)
    except Exception as e:  # noqa: BLE001
        return {"symbol": symbol, "date": d.isoformat(), "status": "missing_file", "error": repr(e)}
    got = hashlib.sha256(data).hexdigest()
    if got != expected:
        return {"symbol": symbol, "date": d.isoformat(), "status": "checksum_mismatch", "got": got, "expected": expected}
    tmp = dest.with_suffix(".zip.part")
    tmp.write_bytes(data)
    tmp.rename(dest)
    return {"symbol": symbol, "date": d.isoformat(), "status": "ok", "sha256": got, "bytes": len(data)}
