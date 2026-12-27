# Reproducing the study

Every result in `outputs/` was produced by the commands below. The final test has already been run once. Re-running it reproduces the stored numbers; it is not a new test.

## 1. Environment

- Python 3.11. The study used numpy 2.4.6, pandas 3.1.1, scipy 1.17.1 and pytest 9.2.0 on macOS.
- Install: `pip install -r requirements.txt`.
- Run every command from the repository root, with `python -I -B`: `-I` keeps the interpreter isolated from the current directory, which matters because the scripts read downloaded files.

## 2. Unit tests (no market data needed)

```
python -I -B -m pytest -o addopts="" -p no:cacheprovider tests
```

Expected: 70 passed (56 for the study, 14 for the exploratory replay).
- The tests use synthetic data only.
- `tests/test_isolation.py` checks the seal mechanism with the pre-unseal cap pinned by a fixture, and checks that the current cap is 2024-03-30.

## 3. Data

- Raw data are not distributed. By default they go to `data/` under the repository root, which is gitignored. To use another location, set `XEXEC_DATA_DIR`.
- About 51 GB is needed for the full study.

```
export XEXEC_DATA_DIR=$PWD/data          # optional; this is the default
# main contracts: every day 2023-05-18 .. 2024-03-30 (318 days each)
python -I -B scripts/download.py --symbols ADAUSDT,XRPUSDT,DOGEUSDT --start 2023-05-18 --end 2024-03-30
# screening candidates (5 development days) and the BTCUSDT control (95 days):
# the exact dates are in outputs/download_log.jsonl; pass them with --dates
```

- `xexec/isolation.py` refuses any date after 2024-03-30, the end of the archive used.
- Every file's SHA-256 is checked against the `.CHECKSUM` published by Binance Vision.

**Exchange-rules snapshot.**
- Screening and the tick check read a current `exchangeInfo` snapshot from `$XEXEC_DATA_DIR/exchangeinfo/exchangeInfo_2026-11-10.json`. The study fetched it from the public endpoint `https://fapi.binance.com/fapi/v1/exchangeInfo` on 2026-11-10.
- The snapshot is used only as a reference: historical ticks are inferred from the data. It is not redistributed here.
- A snapshot fetched later may list different symbols or ticks.

## 4. Pipeline

| Step | Command | Output |
|---|---|---|
| Synthetic validation | `python -I -B scripts/synthetic_validation.py` | `outputs/synthetic_validation.json` |
| Contract screening (development data) | `python -I -B scripts/screen.py` | `outputs/screening.json` |
| Replay, per contract and period | `python -I -B scripts/run_period.py --symbol ADAUSDT --period dev` (also `val`, `test`; BTCUSDT with `--replay-every 7`; validation v2 with `--out-tag _v2`) | `outputs/<period>/<SYM>.jsonl` |
| Summary and inference | `python -I -B scripts/summarize.py --period test` | `outputs/test_summary.json` |
| Conversion to basis points | `python -I -B scripts/post_test_bp_conversion.py --periods dev val test` | `outputs/post_test_correction/bp_conversion_*.json` |

A full replay of one contract over one period takes about 10–25 minutes on a laptop.

## 5. What not to do with this sample

All three periods, including the final test, have been used. Any new hypothesis evaluated on them is exploratory and must be labelled as such. A confirmatory test needs data after 2024-03-30, and the cap in `xexec/isolation.py` would have to be changed explicitly to read it.

## 6. Exploratory replay

Results and their evidence level: [`docs/exploratory.md`](docs/exploratory.md).

**From the committed daily aggregates** (no market data needed, under a minute): check against the archived final test, then rebuild the tables.

```
python -I -B scripts/xr_check_archive.py
python -I -B scripts/xr_tables.py
```

**From raw data.** This needs the `exchangeInfo` snapshot of section 3. Each raw file is downloaded, verified, parsed and deleted, so at most about 0.2 GB of raw data per process is on disk; the order logs take about 1.3 GB. It took 45 to 51 minutes and 3 to 4 GB of memory per contract on a laptop, with other jobs running. Finished days are skipped, so write to a new folder to repeat the run.

```
for s in ADAUSDT XRPUSDT DOGEUSDT; do
  python -I -B scripts/xr_run.py --symbol $s --start 2023-12-04 --end 2024-03-30 --tmp-dir tmp_raw --out OUT
done
python -I -B scripts/xr_check_archive.py --out OUT
python -I -B scripts/xr_tables.py --out OUT
python -I -B scripts/xr_case.py --tmp-dir tmp_raw --out OUT
```

`scripts/xr_forced.py`, `scripts/xr_gap_days.py` and `scripts/xr_gap_summary.py` produce the two later additions described in [`docs/methods.md`](docs/methods.md). They use `outputs/exploratory/`.
