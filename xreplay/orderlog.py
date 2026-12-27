"""Order log: one row per (configuration, policy, side, order).

Configuration = sample | latency | fill scenario, e.g. "S0|L100|BASE".

Columns (as returned by `read`):
  order_id, t0_ms                     the order (window index; t0 in UTC ms)
  tau, decision_ms                    step and time at which the policy sent the order
  latency_ms, arrival_ms              latency drawn by the execution model; arrival time
  imb_seen, px_seen                   imbalance and same-side best price the policy saw   (*)
  fill_px, fill_qty, fill_uid         the record hit at arrival: price, quantity, update_id  (fill_qty, fill_uid *)
  shortfall                           DEPTH: fraction filled one tick worse
  fill_value                          X = bid (sell) or -ask (buy), minus shortfall, ticks
(*) stored for the two main configurations only (RICH_CONFIGS); empty elsewhere.
Times and fill_value are not stored; they are derived exactly from the stored columns.
Savings are not stored: evaluate computes them against the Immediate row.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .execution import Fills
from .orders import OrderBatch

RICH_CONFIGS = ("S0|L100|BASE", "S1|L100|BASE")
KEY_COLS = ["config", "policy", "side", "order_id", "tau", "latency_ms", "fill_px", "shortfall"]
RICH_COLS = ["imb_seen", "px_seen", "fill_qty", "fill_uid"]
LOG_COLUMNS = ["config", "policy", "side", "order_id", "t0_ms", "tau", "decision_ms", "latency_ms", "arrival_ms",
               "imb_seen", "px_seen", "fill_px", "fill_qty", "fill_uid", "shortfall", "fill_value"]


def config_name(sample: str, L_ms: int, scenario: str) -> str:
    return f"{sample}|L{int(L_ms)}|{scenario}"


def rows(config: str, policy: str, side: str, batch: OrderBatch, fills: Fills,
         imb_seen: np.ndarray, px_seen: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({
        "config": config, "policy": policy, "side": side,
        "order_id": batch.order_id.astype(np.int32), "t0_ms": batch.t0_ms,
        "tau": fills.tau.astype(np.int16), "decision_ms": fills.decision_ms,
        "latency_ms": fills.latency_ms.astype(np.int16), "arrival_ms": fills.arrival_ms,
        "imb_seen": imb_seen.astype(np.float32), "px_seen": px_seen.astype(np.int32),
        "fill_px": fills.fill_px.astype(np.int32), "fill_qty": fills.fill_qty.astype(np.float32),
        "fill_uid": fills.fill_uid.astype(np.int64), "shortfall": fills.shortfall.astype(np.float64),
        "fill_value": fills.fill_value.astype(np.float64),
    })


def _derive(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    df["t0_ms"] = meta["day_start_ms"] + df["order_id"].astype(np.int64) * meta["T_ms"]
    df["decision_ms"] = df["t0_ms"] + df["tau"].astype(np.int64) * meta["delta_ms"]
    df["arrival_ms"] = df["decision_ms"] + df["latency_ms"].astype(np.int64)
    sign = np.where(df["side"].astype(str) == "sell", 1.0, -1.0)
    df["fill_value"] = sign * df["fill_px"].astype(np.float64) - df["shortfall"]
    return df


def write(df: pd.DataFrame, path, day_start_ms: int, T_ms: int, delta_ms: int = 100) -> None:
    """Checks that the derived columns reproduce the in-memory ones, then writes."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"day_start_ms": int(day_start_ms), "T_ms": int(T_ms), "delta_ms": int(delta_ms)}
    chk = _derive(df[KEY_COLS].copy(), meta)
    for c in ("t0_ms", "decision_ms", "arrival_ms", "fill_value"):
        if not np.array_equal(chk[c].to_numpy(), df[c].to_numpy()):
            raise AssertionError(f"derived column {c} does not reproduce the log")
    out = df[KEY_COLS + RICH_COLS].sort_values(["config", "policy", "side", "order_id"], kind="stable").copy()
    rich = out["config"].isin(RICH_CONFIGS)
    for c in RICH_COLS:
        out[c] = out[c].where(rich)
    for c in ("config", "policy", "side"):
        out[c] = out[c].astype("category")
    out = out.astype({"px_seen": "Int32", "fill_uid": "Int64"})
    table = pa.Table.from_pandas(out, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), b"xreplay": json.dumps(meta).encode()})
    tmp = path.with_suffix(".parquet.part")
    pq.write_table(table, tmp, compression="zstd", compression_level=9,
                   use_dictionary=["config", "policy", "side", "tau", "latency_ms", "shortfall"],
                   column_encoding={"order_id": "DELTA_BINARY_PACKED", "fill_px": "DELTA_BINARY_PACKED",
                                    "fill_uid": "DELTA_BINARY_PACKED"})
    tmp.rename(path)


def read(path, configs=None) -> pd.DataFrame:
    path = pathlib.Path(path)
    meta = json.loads(pq.read_schema(path).metadata[b"xreplay"])
    filters = [("config", "in", list(configs))] if configs else None
    df = pq.read_table(path, filters=filters).to_pandas()
    for c in ("config", "policy", "side"):
        df[c] = df[c].astype(str)
    return _derive(df, meta)[LOG_COLUMNS]
