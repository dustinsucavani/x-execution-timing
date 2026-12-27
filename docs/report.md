# Latency-aware execution timing on Binance perpetuals: a replication of Stoikov & Waeber (2016)

**Research report.** Design and rules: [`methods.md`](methods.md). Later exploratory work: [`exploratory.md`](exploratory.md).

## Summary

- **What was done.** We replicated the latency-aware order-timing model of Stoikov and Waeber (2016) on Binance USD-M perpetual top-of-book data. The original study used 10 days of 5-year US Treasury data and reported no standard errors. This replication used:
  - 3 main contracts and about 300 replay days;
  - day-clustered inference;
  - a development / validation / final-test split, with the final test run once after the code was frozen.
- **H1.** The primary hypothesis was **supported**.
  - Setting: a 100 USDT marketable order, T = 10 s, assumed latency 100 ms.
  - The policy timed by top-of-book imbalance saved **0.32 tick** relative to immediate submission (HAC(20) t = 12.4; block-bootstrap 95% CI [0.27, 0.35]).
  - That is about **0.44 bp at test-period prices**.
  - The saving was positive on all 110 replayed days.
- **The DP solution added little.** A one-parameter threshold, fitted directly on the previous day, captured 96.5% of the DP saving at the H1 cell. At T = 60 s the DP policy had no reliable advantage, and the sign of the difference changed with contract and period.
- **The result applies to small orders only.** It is a replay estimate under a stated fill model. It is not a trading profit: taker fees are 4–5 bp.

**Contribution.** This is an empirical replication and evaluation. It contains **no new theory**, and it makes no claim that the DP policy is optimal.

The contribution is:
1. explicit definitions of the estimand and of the fill assumptions;
2. a set of baselines (random placebo, previous-day threshold, myopic rule, perfect-foresight bound), one of which changed the conclusion;
3. a clean out-of-sample protocol with robust inference;
4. a latency-decay curve and an explicit statement of which order sizes the data can identify.

## 1. Question, model and estimand

**Question.** A trader must sell (or buy) one small order within T seconds. The order is marketable, and it fills L ms after the decision at the opposite best quote. Can top-of-book imbalance I = B/(A+B), observed when the decision is made, be used to choose the submission time so that the fill is better than submitting at once?

**Model.** The model is that of Stoikov and Waeber, unchanged; see `methods.md`.
- The state is the imbalance decile, on a 100 ms grid.
- The price-change and transition kernels are estimated on day k.
- The Bellman recursion with latency L gives a stopping rule, which is replayed on day k + 1.

**Clocks.**
- The decision is observed on `event_time`.
- The fill is the opposite best quote on `transaction_time` at t + L.
- **L is an assumed latency.** `event_time` is not the time a trader would receive the data.

**Estimand.**
- Per window, the saving is X^fill(τ + L) − X^fill(t0 + L), with X = bid for a sell and X = −ask for a buy; the window value averages the two sides.
- The window savings are averaged within each day, and then across contracts.
- The windows are aligned, non-overlapping [t0, t0 + T) windows. Windows are excluded if they lie within ±60 s of a funding time, contain a gap of more than 2 s on either clock, or have a crossed book.

## 2. Data and split

| | |
|---|---|
| Source | Binance Vision USD-M `bookTicker` daily files (CC BY-NC-SA 4.0), checksums verified |
| Main contracts | ADAUSDT, XRPUSDT, DOGEUSDT, selected by a fixed screening rule on development data. All three are large-tick contracts |
| Control | BTCUSDT on weekly replay days (11–17 per period) |
| Development | 2023-05-18 to 2023-09-14 (117 replay days) |
| Validation | 2023-09-15 to 2023-12-03 (77 replay days) |
| Final test | 2023-12-04 to 2024-03-30 (110 of 118 days replayed), sealed in code until the single run |

**Excluded days.** Four archive gap days (2023-12-07, 2024-01-03, 2024-02-28, 2024-03-08) affect all main contracts, and each is excluded together with the following day. These were exchange- or archive-level interruptions of 2.7–11.6 minutes. **The results do not cover them**, although such periods may be the hardest for execution.

## 3. Evidence level 1 — H1 (fixed in advance, one-time out-of-sample test)

**What H1 states and how it is judged.**
- **H1:** at T = 10 s and L = 100 ms, under BASE fills, the pooled daily DP saving is greater than zero.
- **Success criterion, frozen before the test:** a mean of at least 0.02 tick and a frozen-HAC one-sided p < 0.05.

**Disclosure.** H1 was formulated **after** a 9-day development pilot . It was fixed before the validation and final-test data were downloaded, but not before the pilot.

**Pooled H1 result.**

| | Final test (n = 110 days) |
|---|---|
| Pooled mean DP saving | **0.316 tick** |
| Frozen HAC (lag 4): se, t | 0.015, t = 21.0 |
| HAC(20): se, t | 0.026, t = 12.4 |
| Block-20 bootstrap, 95% CI | [0.266, 0.346] |
| Block-20 bootstrap, one-sided 5% lower bound | 0.270 |
| Label (frozen rule) | **SUPPORTED** |
| Long-lag inference | Also supported under HAC(20) and the block-20 bootstrap |

**By contract.** All per-contract results remain significant after the Holm adjustment.

| | ADA | XRP | DOGE |
|---|---|---|---|
| DP saving (tick) | 0.304 | 0.239 | 0.406 |
| HAC(20) t | 15.7 | 12.0 | 9.7 |
| Days with DP > 0 | 110/110 | 110/110 | 110/110 |

p-values are reported only as "< 0.001". With 110 autocorrelated daily observations, values such as 1e-40 carry no meaning.

**Placebo.** The random stopping time B1 saved 0.0003 tick, which is not significantly different from zero.

## 4. Evidence level 2 — PV1 and PV2 (proposed after seeing validation results; not fixed in advance)

**When and why they were set.**
- Both were formulated after the validation results had been seen.
- Their holding in the test period shows only that **the validation pattern persisted**. They are weaker evidence than H1.

**Results.**

| | Rule | Validation value when proposed | Final test | Holds |
|---|---|---|---|---|
| PV1 | Under PESS (all adverse fill scenarios combined): pooled mean ≥ 0.02 tick and HAC(20) p < 0.05 | 0.157 | 0.268 tick (HAC(20) t = 17.4; bootstrap CI [0.238, 0.283]) | Yes |
| PV2 | Lower end of the block-20 bootstrap 95% CI of B2/DP ≥ 0.90 | 0.956 | 0.965, CI [0.949, 0.982] | Yes |

**What PV1 does and does not cover.**
- PESS covers part of the fill risk: depth, busy periods, observation lag and the event-time clock.
- **It is not a lower bound on real-world savings.**

## 5. Evidence level 3 — descriptive results (not tested as hypotheses)

### 5.1 Unit correction: savings in bp at each period's own prices (post-test correction)

**Why the correction was needed.** The first version of the results converted ticks to bp with the screening-period relative tick. ADA and DOGE prices roughly doubled by the test period, so that conversion overstated the test-period bp values.

**Method.**
- Each replay day's saving is multiplied by that day's relative tick: 1e4 × mean(1/mid) on the 100 ms grid, with mid in ticks.
- File: `outputs/post_test_correction/bp_conversion_*.json`.

**Pooled main contracts, H1 cell.**

| | Development | Validation | Final test |
|---|---|---|---|
| DP saving, tick | 0.175 | 0.176 | 0.316 |
| **DP saving, bp** | **0.35** | **0.35** | **0.44** |
| B2 saving, bp | 0.34 | 0.33 | 0.42 |
| PESS saving, bp | 0.33 | 0.31 | 0.38 |
| Perfect-foresight bound UB, bp | 1.22 | 1.29 | 2.24 |
| DP as a share of UB | 0.27 | 0.25 | 0.16 |

**Final test, by contract.**

| | ADA | XRP | DOGE | BTC (control, 16 days) |
|---|---|---|---|---|
| Mean relative tick, bp (range) | 1.73 (1.30–2.47) | 1.72 (1.44–2.00) | 1.03 (0.47–1.28) | 0.021 |
| DP saving, bp | **0.52** | **0.41** | **0.39** | 0.28 |
| DP as a share of UB | 0.20 | 0.27 | 0.12 | 0.36 |

The validation bp column uses the `val/` outputs; DP, B2 and UB in those outputs are identical to `val_v2/`.

**Reading.**
- In ticks the saving rose by about 80% from validation to test. **In bp it rose by about 26%** (ADA +25%, XRP +19%, DOGE +36%).
- Much of the rise in ticks came from the relative tick shrinking as prices rose.
- The share of the available (perfect-foresight) saving that the signal captured **fell**, from 0.25 to 0.16.
- The larger saving in ticks is therefore mostly a unit effect.

### 5.2 DP against the one-parameter threshold B2

**H1 cell (T = 10 s, L = 100 ms), pooled.**

| | Development | Validation | Final test |
|---|---|---|---|
| DP − B2, tick | 0.008 | 0.008 | 0.011 |
| B2/DP | 0.955 | 0.956 | 0.965 |
| Days with DP > B2 | 98% | 99% | 93% |

**T = 60 s.** The table gives the range of B2/DP over L = 10 ms to 1 s. Values above 1 mean the threshold beat the DP policy.

| | Development | Validation | Final test |
|---|---|---|---|
| ADA | 0.97–0.98 | 0.95–1.02 | 1.02–1.14 |
| XRP | 0.99–1.01 | 0.94–0.99 | 0.99–1.04 |
| DOGE | 0.98–1.00 | 0.97–1.04 | 1.01–1.15 |
| BTC (control) | 1.09–1.12 | 1.08–1.09 | 1.08–1.12 |

**Reading.**
- The imbalance **signal** has value. The DP **solver** adds little on top of a threshold fitted directly to the replay objective on the previous day: about 0.01 tick, or 0.01–0.02 bp, at the H1 cell.
- At T = 60 s, the sign of DP − B2 on the main contracts changes with contract and period: ADA favoured DP in development and the threshold in test. On the BTC control the threshold was better in all three periods.
- This comparison was not fixed in advance, and the BTC control has only 11–17 days per period.

### 5.3 Latency decay (final test, T = 10 s, DP saving in ticks)

| L (ms) | 10 | 50 | 100 | 200 | 500 | 1000 |
|---|---|---|---|---|---|---|
| ADA | 0.390 | 0.345 | 0.304 | 0.247 | 0.166 | 0.106 |
| XRP | 0.286 | 0.261 | 0.239 | 0.207 | 0.159 | 0.117 |
| DOGE | 0.565 | 0.480 | 0.406 | 0.317 | 0.202 | 0.130 |

- At L = 1 s the saving retains 23–41% of its L = 10 ms value. In validation it retained 39–46%.
- B2/DP stays between 0.95 and 0.98 for L ≤ 200 ms.

### 5.4 Order size: what bookTicker can and cannot identify

**What cannot be identified.** bookTicker shows only the best level. The part of an order beyond the displayed best quantity cannot be priced.

**Unidentified share of notional, DP policy (immediate order in brackets).**

| Q (USDT) | ADA | XRP | DOGE |
|---|---|---|---|
| 100 | 0.7% (0.1%) | 0.1% (0.0%) | 2.9% (0.8%) |
| 1,000 | 5.6% (1.1%) | 0.6% (0.1%) | 12.0% (3.7%) |
| 10,000 | 44.3% (20.8%) | 7.0% (2.2%) | 49.0% (28.5%) |

**Reading.**
- The DP policy systematically fires when the opposite best queue is thin, so its unidentified share is 2–6 times that of the immediate order.
- The results are identified at 100 USDT. They are partly unidentified at 1,000 USDT for ADA and DOGE, and **cannot be claimed at 10,000 USDT**.

### 5.5 Other descriptive results

- **Scenarios** (pooled final test, tick):

  | DEPTH | BUSY | OBSLAG | EVTFILL | PESS |
  |---|---|---|---|---|
  | 0.307 | 0.305 | 0.283 | 0.321 | 0.268 |

- **Adverse rate.** This is the share of DP decisions whose fill moved against the trader within the latency. It was 7–15% in the final test. In validation it was 4% for ADA and 7% for DOGE.
- **Gap rule.** The 2 s rule removed fewer than 0.15% of test windows. The GAP60 and zero-imputation sensitivities differ from the frozen rule by less than 0.001 tick. These are sensitivities, not bounds.
- **Model-predicted values.** The predicted saving is 1.45 times the replayed saving. This is a model output, not evidence.
- **H2 (relative tick).** There is no monotone pattern across contracts, and no directional claim is made.

## 6. Post-hoc explanations (no direct evidence; not tested)

The following are interpretations consistent with the data. No test was designed to exclude alternatives.

- **Why DP does not beat the threshold.** One explanation is that the decile state is not Markov. The DP extrapolates a one-step transition matrix over tens to hundreds of steps, while B2 needs no model to be correct. The T = 60 s pattern is **consistent with** this misspecification explanation.
- **Why test-period savings are larger in ticks.** Most of the increase is explained by the unit change (§5.1). Higher volatility may account for the rest. No activity analysis was run, and none is planned.

## 7. Limits on extrapolation

| Extrapolation | Why it is not supported |
|---|---|
| To real fills | L is a fixed assumed latency. Real latency is random and probably longer exactly when quotes change fast, which is when the policy fires. The replay ignores own impact and competition from others using the same signal. PESS covers only part of these risks |
| To larger orders | Identified only for small orders filled within the best level (§5.4) |
| To trading profit | A saving of about 0.4 bp is far below the 4–5 bp taker fee. The result matters only to a trader who must trade anyway and may choose the moment within about 10 s |
| To disrupted markets | Archive gap days and the days after them are excluded (§2) |
| To other contracts and periods | The three contracts were screened on development data and are large-tick. Their relative tick roughly halved during the sample. The archive used ends 2024-03-30, and every period has now been used |

## 8. Relation to Stoikov and Waeber (2016)

| Part | Status in this study |
|---|---|
| Mathematics | **Replicated, not extended.** The state, the Bellman equation and the treatment of latency come from the original paper. Additions here are clarifications: an explicit estimand and fill definition, and the conditions under which timing is irrelevant. No new theorem |
| Algorithm | An independent implementation of the latency-aware DP and of the two-clock replay. Our own design is the set of baselines; B2 changed the conclusion |
| Empirics | **The main contribution.** A much larger sample with standard errors, robust to long-lag inference; an untouched one-time test; the latency-decay curve; evidence that the DP has no reliable increment over a threshold; explicit identification limits by order size |
| Engineering | Code-level blocking of the test data, unit tests on synthetic data, and results labelled by strength of evidence |

**One-sentence summary.** On Binance perpetual top-of-book data, a large-sample replication of the Stoikov–Waeber latency-aware timing model finds that the imbalance signal is robust in a one-time out-of-sample test (about 0.3 tick or 0.4 bp, t ≈ 12). The DP solution, however, has no reliable increment over a one-parameter threshold, and the result is identifiable only for small orders.

**Not claimed:**
- an extension of the model;
- optimality of the DP policy;
- tradable returns;
- cost reductions for real orders.

## 9. What was not done

- **H3 (incremental signals) was not run.** It would need an unused sample, and none remains.
- **No analysis of market activity** was added after the test.
- All three periods are used. Any further analysis on them would be exploratory.

## References

- Stoikov, S. and Waeber, R. (2016). Reducing transaction costs with low-latency trading algorithms. *Quantitative Finance*, 16(9), 1445–1451. https://doi.org/10.1080/14697688.2016.1151926
- Binance Vision, USD-M futures `bookTicker` daily data, https://data.binance.vision (CC BY-NC-SA 4.0).
