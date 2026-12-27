"""Effect of adding the four archive-gap days to the ex-ante sample S1."""
import json
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import xr_tables as X  # noqa: E402
from xreplay.evaluate import pooled_series, stats, two_side  # noqa: E402

OUT = ROOT / "outputs" / "exploratory"
CFG = "S1|L100|BASE"
g = pd.concat([pd.DataFrame(json.loads((OUT / "gap_days" / f"{s}.json").read_text())) for s in X.MAIN])
bp = g.groupby(["symbol", "date"])["rel_tick_bp"].first()
gg = two_side(g.drop(columns="rel_tick_bp"))
gg["saving_bp"] = gg["saving"] * bp.reindex(pd.MultiIndex.from_frame(gg[["symbol", "date"]])).to_numpy()
d, _, _ = X.load(OUT)
res = {}
for v in ("saving", "saving_bp"):
    for p in X.POL:
        a, b = (pooled_series(z, CFG, p, "both", value=v) for z in (d, gg))
        c = pd.concat([a, b]).sort_index()
        res[f"{p}|{v}"] = {"s1_110": stats(a), "gap_days": b.to_dict(), "s1_114": stats(c)}
        print(v, p, "110:", round(a.mean(), 4), "gap:", b.round(3).to_dict(), "114:", round(c.mean(), 4),
              [round(x, 3) for x in stats(c)["boot20_ci95"]])
h = gg[(gg.config == CFG) & (gg.group == "S1_not_S0") & (gg.side == "both") & gg.policy.isin(X.POL)]
res["dropped_windows_on_gap_days"] = {p: {"n": int(x.n.sum()), "mean_tick": float((x.saving * x.n).sum() / x.n.sum())}
                                      for p, x in h.groupby("policy")}
print(res["dropped_windows_on_gap_days"])
(OUT / "gap_days_summary.json").write_text(json.dumps(res, indent=1))
