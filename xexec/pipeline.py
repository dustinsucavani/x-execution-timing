"""Estimate on day k, replay on day k+1.

`evaluate_pair` returns one record of daily statistics per (T, L) cell and per
scenario. No window-level data are persisted.
"""
from __future__ import annotations

import zlib

import numpy as np

from . import dp, replay
from .grid import DayGrid

SIDES = ("sell", "buy")
B2_PROBS = np.arange(1, 11) * 0.05  # 0.05..0.50
SIZE_GRID_USD = (100, 1_000, 10_000)  # descriptive
GAP60_MS = 60_000  # sensitivity only


def side_values(book, side: str) -> np.ndarray:
    return book.bid.astype(np.int64) if side == "sell" else -book.ask.astype(np.int64)


def opp_qty(book, side: str) -> np.ndarray:
    return book.bq if side == "sell" else book.aq


def _seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


def _b2_tau(I: np.ndarray, theta: float, side: str) -> np.ndarray:
    M = I <= theta if side == "sell" else I >= theta
    return replay.first_true(M)


def _b2_choose(I_est: np.ndarray, Xf_est: np.ndarray, I_pool: np.ndarray, side: str) -> float:
    if side == "sell":
        cands = np.quantile(I_pool, B2_PROBS)
    else:
        cands = np.quantile(I_pool, 1.0 - B2_PROBS)
    best, best_v = cands[0], -np.inf
    for th in cands:
        v = replay.savings(Xf_est, _b2_tau(I_est, th, side)).mean()
        if v > best_v + 1e-15:
            best, best_v = th, v
    return float(best)


def evaluate_pair(est: DayGrid, rep: DayGrid, T_ms: int, L_ms: int, tick: float, q_usdt: float,
                  symbol: str, scenarios: bool, edges_override: np.ndarray | None = None) -> dict:
    """edges_override is for synthetic validation only (known state boundaries);
    real-data runs always use estimation-day deciles."""
    N = est.n_decisions(T_ms, L_ms)
    mask_e = est.point_mask(T_ms, L_ms)
    edges = dp.decile_edges(est.imb[mask_e]) if edges_override is None else np.asarray(edges_override)
    S_est = dp.discretise(est.imb, edges)
    S_rep = dp.discretise(rep.imb, edges)
    n_states = len(edges) + 1

    k0e, vale, _ = est.window_valid(T_ms, L_ms)
    k0e = k0e[vale]
    k0, val, winfo = rep.window_valid(T_ms, L_ms)
    k0 = k0[val]
    out = {"T_ms": T_ms, "L_ms": L_ms, "N": N, "n_states": n_states, **{f"win_{k}": v for k, v in winfo.items()}}
    if len(k0) == 0 or len(k0e) == 0:
        out["empty"] = True
        return out

    Sm = replay.window_matrix(S_rep, k0, N)
    Im = replay.window_matrix(rep.imb, k0, N)
    fill = rep.fill(L_ms)
    side_sav = {}
    r60 = {}
    k0_60 = np.zeros(0, dtype=np.int64)
    if scenarios:
        busy_thr = float(np.quantile(est.update_count_1s(), 0.9))
        out["busy_threshold_est_p90"] = busy_thr
        out["busy_threshold_rep_p90_v1"] = float(np.quantile(rep.update_count_1s(), 0.9))
        k0_all60, val60, info60 = rep.window_valid(T_ms, L_ms, max_gap_ms=GAP60_MS)
        k0_60 = k0_all60[val60]
        out["gap60_n_windows"] = int(len(k0_60))
    for side in SIDES:
        x_obs_e = side_values(est.obs, side)
        x_fill_e = side_values(est.fill(L_ms), side)
        chain = dp.estimate_chain(S_est, x_obs_e, x_fill_e, mask_e, n_states)
        V, stop = dp.solve(chain, N)
        mstop = dp.myopic_stop(chain, N)

        Xf = replay.window_matrix(side_values(fill, side), k0, N)
        Xo = replay.window_matrix(side_values(rep.obs, side), k0, N)
        tau = replay.tau_from_table(stop, Sm)
        sav = replay.savings(Xf, tau)
        r = {}
        r["dp"] = sav
        r["b1"] = replay.savings(Xf, replay.random_tau(len(k0), N, _seed(symbol, rep.date, T_ms, L_ms, side)))
        Ie = replay.window_matrix(est.imb, k0e, N)
        Xfe = replay.window_matrix(x_fill_e, k0e, N)
        theta = _b2_choose(Ie, Xfe, est.imb[mask_e], side)
        r["b2"] = replay.savings(Xf, _b2_tau(Im, theta, side))
        r["b3"] = replay.savings(Xf, replay.tau_from_table(mstop, Sm))
        r["ub"] = replay.perfect_foresight(Xf)
        s0 = Sm[:, 0]
        r["pred"] = V[0, s0] - chain.GL[s0]
        adv, n_late = replay.adverse_rate(Xf, Xo, tau)
        out[f"{side}_adverse_rate"] = adv
        out[f"{side}_n_late"] = n_late
        out[f"{side}_frac_stop0"] = float((tau == 0).mean())
        out[f"{side}_mean_tau"] = float(tau.mean())
        out[f"{side}_b2_theta"] = theta
        out[f"{side}_threshold_viol"] = int(sum(not dp.threshold_form(stop[n], side) for n in range(N + 1)))
        out[f"{side}_GL_range"] = float(chain.GL.max() - chain.GL.min())
        # depth (reported in all cells; DEPTH scenario only adjusts prices)
        mid = rep.mid_price(tick)
        qc = replay.window_matrix(q_usdt / np.where(mid > 0, mid, np.nan), k0, N)
        oq = replay.window_matrix(opp_qty(fill, side), k0, N)
        short_at_tau = replay.take(oq, tau) < replay.take(qc, tau)
        out[f"{side}_depth_short_rate"] = float(short_at_tau.mean())
        if scenarios:
            Xd, _ = replay.depth_adjusted(Xf, oq, qc)
            r["sc_depth"] = replay.savings(Xd, tau)
            # EVTFILL
            Xe = replay.window_matrix(side_values(rep.fill(L_ms, "event"), side), k0, N)
            r["sc_evtfill"] = replay.savings(Xe, tau)
            # OBSLAG: policy fed lagged state
            S_lag = replay.window_matrix(dp.discretise(rep.imb_lag(), edges), k0, N)
            tau_lag = replay.tau_from_table(stop, S_lag)
            r["sc_obslag"] = replay.savings(Xf, tau_lag)
            # BUSY: latency doubled when the trailing 1 s update count >= the ESTIMATION-day
            # p90 (an earlier version used the replay-day p90, which is not ex-ante definable)
            cnt = rep.update_count_1s()
            busy = replay.window_matrix(cnt >= busy_thr, k0, N)
            Xf2 = replay.window_matrix(side_values(rep.fill(2 * L_ms), side), k0, N)
            Xbusy = np.where(busy, Xf2, Xf)
            r["sc_busy"] = replay.take(Xbusy, tau) - Xbusy[:, 0]
            # PESS: lagged state + busy latency + depth
            oq2 = replay.window_matrix(opp_qty(rep.fill(2 * L_ms), side), k0, N)
            oq_b = np.where(busy, oq2, oq)
            Xp, _ = replay.depth_adjusted(Xbusy, oq_b, qc)
            r["sc_pess"] = replay.take(Xp, tau_lag) - Xp[:, 0]
            # Reference for PESS / BUSY uses the same perturbed immediate fill (column 0)

            # ---- order-size curve. Top-of-book depth only; whatever exceeds the
            # displayed best quantity is NOT identified by bookTicker and is reported as such.
            for q_usd in SIZE_GRID_USD:
                qq = replay.window_matrix(q_usd / np.where(mid > 0, mid, np.nan), k0, N)
                oq_t, q_t = replay.take(oq, tau), replay.take(qq, tau)
                full_dp = oq_t >= q_t
                full_b0 = oq[:, 0] >= qq[:, 0]
                ident = full_dp & full_b0
                pre = f"{side}_size{q_usd}"
                out[f"{pre}_share_full_dp"] = float(full_dp.mean())
                out[f"{pre}_share_full_b0"] = float(full_b0.mean())
                out[f"{pre}_share_identified"] = float(ident.mean())
                out[f"{pre}_unident_notional_dp"] = float(np.clip(1 - oq_t / q_t, 0, 1).mean())
                out[f"{pre}_unident_notional_b0"] = float(np.clip(1 - oq[:, 0] / qq[:, 0], 0, 1).mean())
                out[f"{pre}_dp_identified_mean"] = float(sav[ident].mean()) if ident.any() else float("nan")
                out[f"{pre}_dp_all_mean_same_windows"] = float(sav.mean())
                Xq, _ = replay.depth_adjusted(Xf, oq, qq)
                out[f"{pre}_dp_depthpenalty_mean"] = float(replay.savings(Xq, tau).mean())

            # ---- gap sensitivity (not part of the H1 label)
            if len(k0_60):
                Sm60 = replay.window_matrix(S_rep, k0_60, N)
                Xf60 = replay.window_matrix(side_values(fill, side), k0_60, N)
                r60[side] = replay.savings(Xf60, replay.tau_from_table(stop, Sm60))
        side_sav[side] = r

    for key in side_sav["sell"]:
        both = 0.5 * (side_sav["sell"][key] + side_sav["buy"][key])
        out[f"{key}_mean"] = float(np.mean(both))
        out[f"sell_{key}_mean"] = float(np.mean(side_sav["sell"][key]))
        out[f"buy_{key}_mean"] = float(np.mean(side_sav["buy"][key]))
    out["n_windows_used"] = int(len(k0))
    if scenarios:
        if r60:
            out["gap60_dp_mean"] = float(np.mean(0.5 * (r60["sell"] + r60["buy"])))
        # zero-imputation sensitivity: windows valid under GAP60 but excluded by the frozen
        # 2 s rule get savings 0 (an imputation, not a guaranteed lower bound)
        n60 = out.get("gap60_n_windows", 0)
        if n60:
            out["zeroimp_dp_mean"] = out["dp_mean"] * len(k0) / n60
        for q_usd in SIZE_GRID_USD:
            for k in ("share_full_dp", "share_full_b0", "share_identified", "unident_notional_dp",
                      "unident_notional_b0", "dp_identified_mean", "dp_all_mean_same_windows",
                      "dp_depthpenalty_mean"):
                out[f"size{q_usd}_{k}"] = 0.5 * (out[f"sell_size{q_usd}_{k}"] + out[f"buy_size{q_usd}_{k}"])
    out["dp_window_sd"] = float(np.std(0.5 * (side_sav["sell"]["dp"] + side_sav["buy"]["dp"]), ddof=1))
    return out
