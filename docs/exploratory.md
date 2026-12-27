# Exploratory replay: results

**Evidence level: exploratory.** The final-test days (2023-12-04 to 2024-03-30, 110 replay days, ADA/XRP/DOGE) were already used, and these comparisons were designed after those results were seen. The one-time H1 test in [`report.md`](report.md) remains the only confirmatory evidence. Rules: [`methods.md`](methods.md). Full tables: [`tables.md`](../outputs/exploratory/tables.md).

## Archive check

18,810 day-level values (6,270 per contract) were compared with the archived final-test outputs: no mismatch, largest difference 4e-15 tick. All 357 raw files matched the checksums recorded for the original run.

## Main table (T = 10 s, assumed L = 100 ms, 100 USDT, archived windows)

Paired saving relative to Immediate on the same orders; brackets are block-20 bootstrap 95% intervals over 110 days.

| Policy | Both sides, tick | Both sides, bp | Sell, tick | Buy, tick |
|---|---|---|---|---|
| Immediate | 0 | 0 | 0 | 0 |
| Fixed wait 5 s | 0.000 [-0.001, 0.000] | 0.000 [0.000, 0.000] | 0.002 [-0.004, 0.016] | -0.002 [-0.017, 0.004] |
| Threshold | 0.305 [0.254, 0.339] | 0.421 [0.392, 0.440] | 0.298 [0.245, 0.334] | 0.313 [0.262, 0.344] |
| DP | 0.316 [0.266, 0.346] | 0.439 [0.412, 0.455] | 0.307 [0.257, 0.339] | 0.325 [0.274, 0.354] |

- DP − Threshold: 0.011 tick [0.006, 0.014], 0.018 bp. Not clear on DOGE alone: 0.008 [-0.006, 0.017].
- **Post-hoc diagnostic:** DP's own waiting times, shuffled across the day's orders, save -0.001 tick [-0.002, 0.001]. The saving comes from which orders wait, not from waiting.

## Sensitivity

- **Windows dropped after the fact.** Using only information available at t0 adds 785 windows (0.03%); the DP saving changes by less than 0.0001 tick. Adding the four archive-gap days as well (114 days) gives 0.317 tick [0.267, 0.348]. Orders that fill inside a gap are priced at the last known book, which is an assumption.
- **Latency.** DP saves 0.414 tick at 10 ms, 0.316 at 100 ms, 0.176 at 500 ms and 0.117 at 1 s. DP − Threshold is no longer distinguishable from zero at 500 ms and above.
- **Fills.** All adverse scenarios combined (PESS): DP 0.268, Threshold 0.258 tick.

## How the DP policy saves

| DP order sent | Share of orders | Mean saving, tick | Share of total saving |
|---|---|---|---|
| At once (n = 0) | 12% | 0 | 0% |
| At a later step, before the last | 70% | 0.24 | 54% |
| At the last step | 18% | 0.81 | 46% |

Before the last step, the policy sends when, given the current book state, it estimates that sending at once costs no more than continuing to wait. Orders that reach the last step are those where this condition was never met earlier. This split is an outcome of the policy, so it is a description, not a causal effect.

## Cases (drawn by the preset rule, not replaced)

- [Saving case](../outputs/exploratory/cases/saving_case_summary.md): ADAUSDT buy, 2023-12-23, +2 ticks (+3.30 bp). Sent at the last step.
- [Costlier case](../outputs/exploratory/cases/costlier_case_summary.md): DOGEUSDT buy, 2024-01-12, -1 tick (-1.26 bp). Sent after 300 ms: given the book state at that time, DP estimated that sending at once would cost less than the expected cost of continuing to wait.

Of 5,674,750 DP orders, 31% did better than Immediate, 21% did worse and the rest were equal.

## Reproduce

Commands: [`REPRODUCE.md`](../REPRODUCE.md), section 6.
