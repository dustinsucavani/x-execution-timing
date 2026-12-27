# Case replay: costlier case

**EXPLORATORY (final-test data already used).** Selected by a random draw fixed before the run (seed 20261222, draw 592477 of 1,205,328 eligible orders).

- **Order:** DOGEUSDT, 2024-01-12, buy (lifts the ask), 100 USDT, window 17:22:20.000 – 17:22:30.000 UTC (order id 6254). Must arrive by the deadline. Assumed latency 100 ms.
- **Policy:** Stoikov–Waeber DP estimated on 2024-01-11 (10 imbalance states). At each 100 ms step it compares the expected value of sending now with the expected value of waiting.
- **Book at start:** mid 0.079655; one tick = 1.26 bp.
- **DP:** sent at step 3 (17:22:20.300), arrived 17:22:20.400, filled at 0.07968 (record 3819864671638, displayed quantity 10,156 vs order 1,255 contracts). Cost vs mid at start: 3.14 bp.
- **Why it was sent then:** given the book state at that time, DP estimated that sending at once would cost less than the expected cost of continuing to wait (0.1445 vs 0.1586 tick, relative to the price then displayed).
- **Immediate:** arrived 17:22:20.100, filled at 0.07967 (record 3819864573321). Cost vs mid at start: 1.88 bp.
- **Result:** DP saving vs Immediate = **-1 tick = -1.26 bp = -0.0126 USDT** on this order.
- **Same order, other rules:** Threshold (θ = 0.803) sent at step 3, saving -1 tick; perfect foresight would send at step 0, saving +0 tick.

The step-by-step book and the raw book records are not included in the repository; `scripts/xr_case.py` regenerates them.
