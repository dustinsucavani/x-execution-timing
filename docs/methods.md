# Methods

## Question

A trader must buy or sell one small order within *T* seconds, using one order that fills immediately at the opposite best price. The trader chooses only when to send it. The order fills *L* milliseconds later. Can the balance of quantity at the best bid and ask help choose a better moment than sending at once?

The model is the optimal-stopping model of Stoikov and Waeber (2016), unchanged.

## Data and split

| Item | Rule |
|---|---|
| Source | Binance USD-M futures `bookTicker` daily files: best bid, best ask, their quantities and two timestamps |
| Main contracts | ADAUSDT, XRPUSDT, DOGEUSDT, chosen by a screening rule on development data |
| Control | BTCUSDT on one replay day per week, descriptive only |
| Development | 2023-05-18 to 2023-09-14 |
| Validation | 2023-09-15 to 2023-12-03 |
| Final test | 2023-12-04 to 2024-03-30, blocked in code until the single final run |

**Screening.** Six candidates were checked on five development days. A contract needed a one-tick spread at least 95% of the time, a tick worth at least 0.5 bp, enough displayed quantity, a constant tick and few bad days. Three passed.

**Bad days.** A day is dropped if its file is missing or damaged, or if quotes stop for more than 60 seconds. The following day is dropped too, because its policy would be fitted on a bad day. This left 110 of 118 test days.

## Replay

- **Two clocks.** A decision at time *t* sees only quotes published by *t* (`event_time`). The fill uses the best opposite price in the matching engine at *t* + *L* (`transaction_time`).
- **Latency is assumed, not measured.** It stands for the whole delay from the market event to the fill.
- **Windows.** Orders start every *T* seconds and do not overlap. Decisions are possible every 100 ms. A window is excluded if it is near a funding time, contains a quote gap above 2 seconds or has a crossed book.
- **Fit, then replay.** Every policy is fitted on one day and replayed on the next.

**Saving.** The fill price of the policy compared with the fill price of an immediate order, in ticks, averaged over a buy and a sell. Daily means are averaged across contracts.

## Policies

| Policy | Rule |
|---|---|
| Immediate (B0) | Send at once. The reference |
| Random time (B1) | Send at a random step. A placebo |
| Threshold (B2) | Send when imbalance crosses one level, chosen on the previous day |
| Myopic (B3) | Look one step ahead only |
| Dynamic programming (DP) | Send when the estimated value of sending is at least the value of waiting. The state is the imbalance decile |
| Perfect foresight (UB) | The best moment in hindsight. A bound, not a policy |

## Fill scenarios

| Scenario | Change from the base case |
|---|---|
| BASE | Full fill at the opposite best price |
| DEPTH | Any part above the displayed quantity fills one tick worse |
| BUSY | Latency doubles when quotes are updating fast |
| OBSLAG | The trader sees the book 50 ms late |
| EVTFILL | Fills use the published clock |
| PESS | DEPTH, BUSY and OBSLAG together |

## Primary test

**H1:** with *T* = 10 s, *L* = 100 ms, a 100 USDT order and BASE fills, the average daily saving of DP is above zero.

**Success rule:** a mean of at least 0.02 tick and a one-sided p below 0.05, with Newey–West standard errors on daily means.

H1, the success rule, the policies and the data split were fixed on 2026-11-10, before the main data were downloaded. H1 itself came from a 9-day pilot on DOGEUSDT inside the development period, so only the later data can confirm it. The final test was run once.

## Changes made along the way

**Before the final test**

- **Tick size** is inferred from the most common spread, not the smallest. A few off-grid BTC quotes broke the first rule. The main contracts were not affected.
- **BUSY threshold** now comes from the fitting day. The first version used the replay day, which is not known in advance. This affects BUSY and PESS only.
- **Longer-memory standard errors** were added: a 20-lag Newey–West and a 20-day block bootstrap. Daily savings are strongly autocorrelated, and the fixed rule's short lag understates the standard error by about half. The success rule did not change.
- **Gap sensitivity and an order-size curve** were added.
- **Two secondary hypotheses** were added after the validation results were seen: that the saving survives PESS fills, and that the threshold keeps at least 90% of the DP saving. They are weaker evidence than H1.

**After the final test**

- **Basis points were corrected.** The first conversion used the price level of the screening period, although ADA and DOGE prices later roughly doubled. It overstated the test-period values, by about two times for ADA. All bp values here use each day's own price. H1 is defined in ticks and did not change.
- **An exploratory replay** was added on the same test days. See [`exploratory.md`](exploratory.md).

## Exploratory replay

It repeats the test on the same days with a modular engine that keeps a log of every order.

- **Sample check.** The main sample uses the window rule above, which needs information from after the order starts. A second sample uses only what is known at the start.
- **Case studies.** Two single orders were drawn at random, one with a saving and one with a loss. The draw rule and seed were fixed before the run, and the cases were not replaced.
- **Added after the first results:** a replay of the four days with archive gaps, and the split of orders by the step at which they were sent.
