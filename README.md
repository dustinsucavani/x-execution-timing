<div align="center">

# Latency-Aware Execution Timing

### Can the order book tell you when to send a small order?

<p>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-1f6fd1.svg"></a>
  <a href="LICENSE-DATA.md"><img alt="Data license: CC BY-NC-SA 4.0" src="https://img.shields.io/badge/Data_license-CC_BY--NC--SA_4.0-5d6875.svg"></a>
  <a href="requirements.txt"><img alt="Python: 3.11" src="https://img.shields.io/badge/Python-3.11-5d6875.svg"></a>
  <a href="tests"><img alt="Tests: 70" src="https://img.shields.io/badge/Tests-70-5d6875.svg"></a>
  <a href="docs/report.md"><img alt="Report: full" src="https://img.shields.io/badge/Report-full-1f6fd1.svg"></a>
</p>

[Highlights](#highlights) · [Results](#results) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Methods](#study-design-in-brief)

</div>

A trader must buy or sell within the next 10 seconds and can choose only the moment. This project replays 110 days of Binance futures quotes to test whether the order book helps, assuming every order arrives 100 ms after the decision.

It is an empirical replication of the optimal-stopping model of Stoikov and Waeber (2016), with new baselines, robust inference and a test sample that was used once. It contains no new theory.

<div align="center">
  <img src="figures/results.png" alt="Daily saving from order-book timing on 110 test days, and the average saving of each rule" width="95%">
  <br>
  <em>A tick is the smallest price step. Gaps are excluded days: the archive has missing quotes on that day or the day before.</em>
</div>

## Highlights

1. **The signal works.** Timing orders with order-book imbalance (the balance of quantity at the best bid and ask) saved **0.32 tick per order, about 0.44 bp**, versus sending immediately. The 95% interval is 0.27 to 0.35 tick, and the average saving was positive on all 110 days.
2. **The simple rule is almost as good.** A one-parameter threshold captured 96.5% of the saving from dynamic programming (DP), and beat DP in several 60-second settings.
3. **Speed matters.** The saving falls from 0.41 tick at 10 ms latency to 0.12 tick at 1 s.
4. **It is not a trading profit.** The saving is far below the 4–5 bp taker fee. It matters only to someone who has to trade anyway, and the evidence covers small orders (100 USDT) only.

Finding 1 is the primary hypothesis. It was formed after a 9-day development pilot, fixed before the rest of the data were downloaded, and tested once on later data. The other comparisons are secondary or exploratory; the [full report](docs/report.md) and the [exploratory results](docs/exploratory.md) label each one.

## Results

**Average saving per order versus sending at once.** 110 test days, ADA, XRP and DOGE, 10-second limit, 100 ms latency.

| Rule | Saving, ticks (95% interval) | Saving, bp (95% interval) |
|---|---:|---:|
| Send at once | 0 | 0 |
| Wait 5 seconds | 0.000 (−0.001 to 0.000) | 0.000 (0.000 to 0.000) |
| Imbalance threshold | 0.305 (0.254 to 0.339) | 0.421 (0.392 to 0.440) |
| Dynamic programming | 0.316 (0.266 to 0.346) | 0.439 (0.412 to 0.455) |

<div align="center">
  <img src="figures/latency.png" alt="Saving per order by assumed latency, on average and for each contract" width="95%">
  <br>
  <em>The advantage shrinks as orders take longer to arrive.</em>
</div>

## How it works

<div align="center">
  <img src="figures/how_it_works.png" alt="Schematic: fit the rule on one day, replay orders on the next, compare with sending immediately" width="95%">
  <br>
  <em>Each rule is fitted on one day and replayed on the next.</em>
</div>

- **No look-ahead.** Each policy is fitted on one day and replayed on the next. It sees only quotes published by the decision time.
- **Two clocks.** Decisions use the time a quote was published; fills use the time the matching engine changed the book.
- **Replaceable policies.** A new rule needs one `decide` method in [`xreplay/policies.py`](xreplay/policies.py). The fill model and the evaluation stay the same.

## Quick start

The tests, tables and figures need no market data. Use Python 3.11.

```bash
git clone https://github.com/dustinsucavani/x-execution-timing.git
cd x-execution-timing
pip install -r requirements.txt
python -I -B -m pytest -o addopts="" -p no:cacheprovider tests
python -I -B scripts/xr_tables.py
python -I -B scripts/make_figures.py
```

[`REPRODUCE.md`](REPRODUCE.md) covers the full replay from raw data.

## Repository layout

| Path | Contents |
|---|---|
| [`docs/methods.md`](docs/methods.md) | Design, rules fixed before the test, and every later change |
| [`docs/report.md`](docs/report.md) | Full research report, organized by strength of evidence |
| [`docs/exploratory.md`](docs/exploratory.md) | Later same-order comparison of the policies |
| [`xexec/`](xexec/) | Core library: download, clocks, dynamic programming, replay, inference, synthetic data |
| [`xreplay/`](xreplay/) | Modular replay: book, orders, policies, execution, order log, evaluation |
| [`scripts/`](scripts/) | Entry points, listed in [`REPRODUCE.md`](REPRODUCE.md) |
| [`tests/`](tests/) | 70 tests on synthetic data |
| [`outputs/`](outputs/) | Daily aggregates and summaries behind every table and figure |

## Study design in brief

| | |
|---|---|
| Model | Stoikov–Waeber optimal stopping on imbalance deciles, with latency L: the decision at t is filled at t + L |
| Clocks | Observation on `event_time`; fills on `transaction_time` at t + L. L is an **assumed** order latency, not a measured one |
| Estimation | The policy is estimated on day k and replayed on day k + 1 |
| Baselines | B0 immediate order; B1 random stopping time (placebo); B2 one-parameter threshold fitted on day k; B3 myopic rule; UB perfect foresight |
| Fill scenarios | BASE, DEPTH, BUSY, OBSLAG, EVTFILL and PESS (all combined) |
| Split | Development 2023-05-18 to 09-14; validation 09-15 to 12-03; final test 12-04 to 2024-03-30, sealed in code until the single run |
| Inference | Daily means; frozen Newey–West HAC, with HAC(20) and a block-20 bootstrap reported alongside; Holm across contracts |

## Data and licenses

| What | License |
|---|---|
| Code (`xexec/`, `xreplay/`, `scripts/`, `tests/`) | **MIT**, see [`LICENSE`](LICENSE) |
| Derived outputs (`outputs/`) | **CC BY-NC-SA 4.0**, derived from Binance Vision data. Non-commercial use only, with attribution and share-alike; see [`LICENSE-DATA.md`](LICENSE-DATA.md) |
| Raw market data | **Not included; no license granted.** Download from [Binance Vision](https://data.binance.vision) with `scripts/download.py` under the source's own terms (CC BY-NC-SA 4.0). Checksums are verified on download |

## Citation of the replicated paper

Stoikov, S. and Waeber, R. (2016). Reducing transaction costs with low-latency trading algorithms. *Quantitative Finance*, 16(9), 1445–1451. https://doi.org/10.1080/14697688.2016.1151926
