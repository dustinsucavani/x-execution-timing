"""Reading one bookTicker day file.

Isolation guard first, then parse. Exact duplicate rows are dropped; rows that
share an update_id but differ in content raise. Monotonicity of the two clocks
is measured and returned, not assumed.
"""
from __future__ import annotations

import io
import pathlib
import zipfile

import numpy as np
import pandas as pd

from .isolation import assert_file_allowed

COLUMNS = [
    "update_id", "best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty",
    "transaction_time", "event_time",
]


class DataError(RuntimeError):
    pass


def _parse_csv_bytes(raw: bytes) -> pd.DataFrame:
    first = raw[: raw.find(b"\n")].decode("ascii", "replace")
    has_header = not first.split(",")[0].strip().isdigit()
    df = pd.read_csv(
        io.BytesIO(raw), header=0 if has_header else None, names=None if has_header else COLUMNS,
        dtype={"update_id": np.int64, "best_bid_price": np.float64, "best_bid_qty": np.float64,
               "best_ask_price": np.float64, "best_ask_qty": np.float64,
               "transaction_time": np.int64, "event_time": np.int64},
    )
    if list(df.columns) != COLUMNS:
        raise DataError(f"unexpected columns {list(df.columns)}")
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop exact duplicates, reject conflicting duplicates, sort by update_id."""
    n0 = len(df)
    df = df.drop_duplicates()
    n_exact_dup = n0 - len(df)
    if df["update_id"].duplicated().any():
        raise DataError("rows share an update_id but differ in content")
    df = df.sort_values("update_id", kind="stable").reset_index(drop=True)
    tt = df["transaction_time"].to_numpy()
    et = df["event_time"].to_numpy()
    info = {
        "n_rows": int(len(df)),
        "n_exact_dup_dropped": int(n_exact_dup),
        "tt_inversions": int(np.sum(np.diff(tt) < 0)),
        "et_inversions": int(np.sum(np.diff(et) < 0)),
        "et_minus_tt_neg": int(np.sum(et < tt)),
    }
    return df, info


def read_day(path) -> tuple[pd.DataFrame, dict]:
    path = pathlib.Path(path)
    assert_file_allowed(path.name)
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise DataError(f"expected one csv in {path.name}, got {names}")
        assert_file_allowed(names[0])
        raw = z.read(names[0])
    return clean(_parse_csv_bytes(raw))
