"""Screening on the 5 fixed development days. Criterion 5
(coverage) is evaluated later on the full development download."""
import json
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Post-test maintenance (2026-11-11): data root from XEXEC_DATA_DIR, default <project>/data.
# During the study the data lived at <monorepo>/data/x_binance; results are unaffected.
DATA_ROOT = pathlib.Path(os.environ.get("XEXEC_DATA_DIR", ROOT / "data"))
sys.path.insert(0, str(ROOT))

from xexec.isolation import split_of  # noqa: E402
from xexec.screening import CANDIDATES, CONTROL, day_metrics, evaluate_candidate, load_grid, ref_ticks  # noqa: E402

DATA = DATA_ROOT / "bookTicker"
DAYS = ["2023-05-20", "2023-06-15", "2023-07-15", "2023-08-15", "2023-09-14"]


def main():
    refs = ref_ticks(DATA_ROOT / "exchangeinfo" / "exchangeInfo_2026-11-10.json")
    out = {"days": DAYS, "contracts": {}}
    for sym in CANDIDATES + (CONTROL,):
        rows, notionals = [], []
        for d in DAYS:
            assert split_of(d) == "dev"
            g, info = load_grid(DATA / sym / f"{sym}-bookTicker-{d}.zip", refs[sym])
            m = day_metrics(g, info["tick_inferred"])
            ok = g.obs.found
            t = info["tick_inferred"]
            notionals.append(np.minimum(g.obs.bq[ok] * g.obs.bid[ok] * t, g.obs.aq[ok] * g.obs.ask[ok] * t))
            rows.append({**info, **m})
            print(sym, d, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}, flush=True)
        p5 = float(np.quantile(np.concatenate(notionals), 0.05))
        ev = evaluate_candidate(rows, p5)
        ev["pass_1to4"] = all(ev[k] for k in ("c1_pass", "c2_pass", "c3_pass", "c4_pass"))
        out["contracts"][sym] = {"days": rows, "criteria": ev, "ref_tick_2026": refs[sym]}
    passed = [s for s in CANDIDATES if out["contracts"][s]["criteria"]["pass_1to4"]]
    ranked = sorted(passed, key=lambda s: -out["contracts"][s]["criteria"]["c2_rel_tick_bp"])
    out["passed_1to4"] = passed
    out["ranked_by_rel_tick"] = ranked
    out["provisional_main"] = ranked[:4]
    out["reserve"] = ranked[4:]
    (ROOT / "outputs" / "screening.json").write_text(json.dumps(out, indent=2, default=str))
    print("passed:", passed)
    print("ranked:", ranked)
    for s in CANDIDATES + (CONTROL,):
        print(s, out["contracts"][s]["criteria"])


if __name__ == "__main__":
    main()
