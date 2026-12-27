import datetime as dt
import io
import zipfile

import pytest

from xexec import download, io as xio, isolation as iso

# Post-test maintenance (2026-11-11). During development and validation the cap was
# VAL_END; the one-time final test lifted it to FINAL_TEST_END.
# The seal-mechanism tests below now pin the pre-unseal cap with the `sealed` fixture so
# that they keep testing the mechanism instead of failing after the unseal. The frozen
# code in xexec/isolation.py is unchanged.


@pytest.fixture
def sealed(monkeypatch):
    monkeypatch.setattr(iso, "MAX_ALLOWED_DATE", iso.VAL_END)


def test_current_cap_is_final_test_end():
    assert iso.MAX_ALLOWED_DATE == iso.FINAL_TEST_END
    assert iso.assert_allowed("2024-03-30") == dt.date(2024, 3, 30)
    with pytest.raises(iso.IsolationError):
        iso.assert_allowed("2024-03-31")


def test_cap_boundaries(sealed):
    assert iso.assert_allowed("2023-12-03") == dt.date(2023, 12, 3)
    for bad in ("2023-12-04", "2024-01-15", "2024-03-30", "2025-01-01"):
        with pytest.raises(iso.IsolationError):
            iso.assert_allowed(bad)


def test_split_assignment():
    assert iso.split_of("2023-05-17") == "excluded"
    assert iso.split_of("2023-05-18") == "dev"
    assert iso.split_of("2023-09-14") == "dev"
    assert iso.split_of("2023-09-15") == "val"
    assert iso.split_of("2023-12-03") == "val"
    assert iso.split_of("2023-12-04") == "test"
    assert iso.split_of("2024-03-30") == "test"
    assert iso.split_of("2024-03-31") == "excluded"
    assert iso.VAL_END < iso.FINAL_TEST_START


def test_downloader_refuses_before_any_network_call(tmp_path, sealed):
    calls = []

    def fake_fetch(url):
        calls.append(url)
        return b""

    with pytest.raises(iso.IsolationError):
        download.download_day("DOGEUSDT", "2023-12-04", tmp_path, fetch=fake_fetch)
    with pytest.raises(iso.IsolationError):
        download.url_for("DOGEUSDT", "2024-02-01")
    assert calls == []
    assert not any(tmp_path.rglob("*.zip"))


def test_downloader_checksum(tmp_path):
    payload = b"hello"
    import hashlib
    good = hashlib.sha256(payload).hexdigest()

    def fetch_ok(url):
        return (good + "  x.zip\n").encode() if url.endswith(".CHECKSUM") else payload

    r = download.download_day("DOGEUSDT", "2023-06-01", tmp_path, fetch=fetch_ok)
    assert r["status"] == "ok"
    r2 = download.download_day("DOGEUSDT", "2023-06-01", tmp_path, fetch=fetch_ok)
    assert r2["status"] == "ok_cached"

    def fetch_bad(url):
        return (good + "  x.zip\n").encode() if url.endswith(".CHECKSUM") else b"tampered"

    r3 = download.download_day("XRPUSDT", "2023-06-01", tmp_path, fetch=fetch_bad)
    assert r3["status"] == "checksum_mismatch"
    assert not (tmp_path / "XRPUSDT" / "XRPUSDT-bookTicker-2023-06-01.zip").exists()


def _zip_bytes(name, text):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, text)
    return buf.getvalue()


CSV = ("update_id,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty,transaction_time,event_time\n"
       "2,0.07,10,0.07001,5,1000,1003\n1,0.07,11,0.07001,5,999,1001\n2,0.07,10,0.07001,5,1000,1003\n")


def test_reader_refuses_final_test_file(tmp_path, sealed):
    p = tmp_path / "DOGEUSDT-bookTicker-2023-12-04.zip"
    p.write_bytes(_zip_bytes("DOGEUSDT-bookTicker-2023-12-04.csv", CSV))
    with pytest.raises(iso.IsolationError):
        xio.read_day(p)
    # renamed outer file but test-dated inner csv is also refused
    q = tmp_path / "DOGEUSDT-bookTicker-2023-11-01.zip"
    q.write_bytes(_zip_bytes("DOGEUSDT-bookTicker-2024-01-01.csv", CSV))
    with pytest.raises(iso.IsolationError):
        xio.read_day(q)
    with pytest.raises(iso.IsolationError):
        iso.assert_file_allowed("no_date_here.zip")


def test_reader_dedup_and_sort(tmp_path):
    p = tmp_path / "DOGEUSDT-bookTicker-2023-06-01.zip"
    p.write_bytes(_zip_bytes("DOGEUSDT-bookTicker-2023-06-01.csv", CSV))
    df, info = xio.read_day(p)
    assert info["n_exact_dup_dropped"] == 1
    assert list(df["update_id"]) == [1, 2]


def test_reader_conflicting_duplicate(tmp_path):
    bad = CSV + "2,0.07,99,0.07001,5,1000,1003\n"
    p = tmp_path / "DOGEUSDT-bookTicker-2023-06-01.zip"
    p.write_bytes(_zip_bytes("DOGEUSDT-bookTicker-2023-06-01.csv", bad))
    with pytest.raises(xio.DataError):
        xio.read_day(p)
