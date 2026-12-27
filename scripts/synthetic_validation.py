"""Synthetic validation of the full estimate-on-k / replay-on-k+1 pipeline.

Cases (each over several replay days, known truth):
  null      : mu = 0 (martingale)           -> DP savings ~ 0 (optional stopping); the
              model's own predicted value is > 0 (optimising over estimation noise)
  signal    : monotone drift, uniform pi    -> realised ~ predicted ~ true optimal value
  signal_L3 : same, latency 300 ms          -> same, with GL = sum P^m mu
  lumped    : non-uniform pi (deciles mix hidden states) -> documents the lumping gap
  exact_*   : bin edges fixed at hidden-state boundaries, so the binned chain is exactly
              Markov; isolates estimation + DP + replay correctness from decile lumping
Output: outputs/synthetic_validation.json
"""
import datetime as dt
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xexec import io as xio  # noqa: E402
from xexec.grid import DayGrid, Records  # noqa: E402
from xexec.inference import hac_test  # noqa: E402
from xexec.pipeline import evaluate_pair  # noqa: E402
from xexec.synthetic import default_kernel, simulate_day, stationary, true_chain_value  # noqa: E402

TICK = 1e-5
N_DAYS = 6


def lumped_kernel(K=5, stay=0.9):
    P = np.zeros((K, K))
    for i in range(K):
        nb = [j for j in (i - 1, i + 1) if 0 <= j < K]
        for j in nb:
            P[i, j] = (1 - stay) / len(nb)
        P[i, i] = stay
    return P


def run_case(name, P, mu, L_ms, seed0, edges=None, n_days=N_DAYS):
    grids = []
    for k in range(n_days + 1):
        d = dt.date(2023, 6, 1) + dt.timedelta(days=k)
        df, _ = xio.clean(simulate_day(d, P, mu, seed=seed0 + k, tick=TICK))
        grids.append(DayGrid(Records.from_frame(df, TICK)[0], d))
    rows = [evaluate_pair(grids[k], grids[k + 1], 10_000, L_ms, TICK, 100.0, "SYN", scenarios=False,
                          edges_override=edges)
            for k in range(n_days)]
    N = rows[0]["N"]
    L_steps = L_ms // 100
    truth = 0.5 * (true_chain_value(P, mu, N, "sell", L_steps) + true_chain_value(P, mu, N, "buy", L_steps))
    dp_days = np.array([r["dp_mean"] for r in rows])
    return {
        "case": name, "edges": "fixed (hidden-state aligned)" if edges is not None else "estimation-day deciles",
        "L_ms": L_ms, "N": N, "stationary": stationary(P).round(4).tolist(), "mu": list(mu),
        "true_optimal_savings": truth,
        "dp_realised_daily": dp_days.round(4).tolist(),
        "dp_realised_mean": float(dp_days.mean()), "dp_test": hac_test(dp_days, lag=0),
        "pred_mean": float(np.mean([r["pred_mean"] for r in rows])),
        "ub_mean": float(np.mean([r["ub_mean"] for r in rows])),
        "b1_mean": float(np.mean([r["b1_mean"] for r in rows])),
        "b2_mean": float(np.mean([r["b2_mean"] for r in rows])),
        "b3_mean": float(np.mean([r["b3_mean"] for r in rows])),
        "threshold_violations": int(sum(r["sell_threshold_viol"] + r["buy_threshold_viol"] for r in rows)),
        "n_states": [r["n_states"] for r in rows],
    }


def main():
    mu = np.array([-0.15, -0.07, 0.0, 0.07, 0.15])
    aligned = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])  # hidden h occupies ((h+0.1)/5, (h+0.9)/5)
    out = [
        run_case("exact_signal", default_kernel(5, 0.9), mu, 100, 200, edges=aligned),
        run_case("exact_signal_L300", default_kernel(5, 0.9), mu, 300, 300, edges=aligned),
        run_case("exact_null", default_kernel(5, 0.9), np.zeros(5), 100, 100, edges=aligned),
        run_case("null", default_kernel(5, 0.9), np.zeros(5), 100, 100),
        run_case("null_30days", default_kernel(5, 0.9), np.zeros(5), 100, 5000, n_days=30),
        run_case("signal", default_kernel(5, 0.9), mu, 100, 200),
        run_case("signal_L300", default_kernel(5, 0.9), mu, 300, 300),
        run_case("lumped", lumped_kernel(5, 0.9), mu, 100, 400),
    ]
    path = ROOT / "outputs" / "synthetic_validation.json"
    path.write_text(json.dumps(out, indent=2))
    for c in out:
        print(f"{c['case']:18s} L={c['L_ms']:4d} truth={c['true_optimal_savings']:.4f} "
              f"realised={c['dp_realised_mean']:.4f} (se {c['dp_test']['se_iid_days']:.4f}) "
              f"pred={c['pred_mean']:.4f} ub={c['ub_mean']:.3f} b1={c['b1_mean']:.4f} "
              f"b2={c['b2_mean']:.4f} b3={c['b3_mean']:.4f} thrviol={c['threshold_violations']}")


if __name__ == "__main__":
    main()
