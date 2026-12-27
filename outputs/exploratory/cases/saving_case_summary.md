# Case replay: saving case

**EXPLORATORY (final-test data already used).** Selected by a random draw fixed before the run (seed 20261222, draw 106781 of 1,765,985 eligible orders).

- **Order:** ADAUSDT, 2023-12-23, buy (lifts the ask), 100 USDT, window 06:24:50.000 – 06:25:00.000 UTC (order id 2309). Must arrive by the deadline. Assumed latency 100 ms.
- **Policy:** Stoikov–Waeber DP estimated on 2023-12-22 (10 imbalance states). At each 100 ms step it compares the expected value of sending now with the expected value of waiting.
- **Book at start:** mid 0.60625; one tick = 1.65 bp.
- **DP:** sent at step 99 (06:24:59.900), arrived 06:25:00.000, filled at 0.6061 (record 3702534276714, displayed quantity 26,479 vs order 165 contracts). Cost vs mid at start: -2.47 bp.
- **Why it was sent then:** this was the last allowed step, so the order was sent without comparing it with further waiting.
- **Immediate:** arrived 06:24:50.100, filled at 0.6063 (record 3702533936164). Cost vs mid at start: 0.82 bp.
- **Result:** DP saving vs Immediate = **+2 tick = +3.30 bp = +0.0330 USDT** on this order.
- **Same order, other rules:** Threshold (θ = 0.828) sent at step 99, saving +2 tick; perfect foresight would send at step 54, saving +2 tick.

The step-by-step book and the raw book records are not included in the repository; `scripts/xr_case.py` regenerates them.
