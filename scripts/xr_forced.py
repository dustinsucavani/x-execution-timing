"""DP orders sent at the last step vs earlier, from the order logs."""
import json
import pathlib
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "exploratory"


def one(f):
    t = pq.read_table(f, columns=["policy", "side", "order_id", "tau", "fill_px"],
                      filters=[("config", "=", "S0|L100|BASE"), ("policy", "in", ["dp", "immediate"])]).to_pandas()
    t["policy"], t["side"] = t["policy"].astype(str), t["side"].astype(str)
    i = t[t.policy == "immediate"].set_index(["side", "order_id"])["fill_px"]
    d = t[t.policy == "dp"].set_index(["side", "order_id"])
    s = (d["fill_px"] - i.reindex(d.index)) * np.where(d.index.get_level_values(0) == "sell", 1, -1)
    g = np.select([d["tau"] == 0, d["tau"] == 99], ["immediate", "last_step"], "earlier_signal")
    r = pd.DataFrame({"g": g, "s": s.to_numpy()}).groupby("g")["s"].agg(["size", "sum"])
    return {"symbol": f.parent.name, "date": f.stem, **{f"{k}_{c}": float(r.loc[k, c]) for k in r.index for c in r}}


if __name__ == "__main__":
    with Pool(4) as p:
        x = pd.DataFrame(p.map(one, sorted((OUT / "order_log").glob("*/*.parquet")))).fillna(0)
    n = {k: x[f"{k}_size"].sum() for k in ("immediate", "earlier_signal", "last_step")}
    tot, s = sum(n.values()), {k: x[f"{k}_sum"].sum() for k in n}
    res = {k: {"orders": int(n[k]), "share": n[k] / tot, "mean_saving_tick": s[k] / n[k],
               "share_of_total_saving": s[k] / sum(s.values())} for k in n}
    (OUT / "forced_sends.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
