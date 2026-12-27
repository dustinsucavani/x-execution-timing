# Data licence

## Raw market data: not included, and no licence granted

- This repository contains **no raw market data**.
- The study used Binance Vision USD-M futures `bookTicker` daily files (https://data.binance.vision), May 2023 to March 2024. They can be downloaded with `scripts/download.py`.
- Those data are provided by Binance Vision under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International licence (CC BY-NC-SA 4.0).
- This repository grants no licence of any kind to the raw data. Users must obtain them from the source and comply with the source's terms.

## Derived outputs (`outputs/`): CC BY-NC-SA 4.0

- **What they are.** The files under `outputs/` are day-level aggregates, period summaries, a download log and two single-order case summaries computed from the Binance Vision data.
- **Licence.** As adaptations of CC BY-NC-SA 4.0 material, they are distributed under the same licence:
  - **CC BY-NC-SA 4.0**, https://creativecommons.org/licenses/by-nc-sa/4.0/;
  - attribution: *"Derived from Binance Vision data (data.binance.vision), licensed CC BY-NC-SA 4.0"*;
  - non-commercial use only; adaptations must be shared under the same licence.

## Code: MIT

- The source code (`xexec/`, `xreplay/`, `scripts/`, `tests/`) is licensed under the MIT License; see `LICENSE`.
- The MIT License does not extend to `outputs/` or to any market data.

## Documents

- The research documents (`README.md`, `REPRODUCE.md`, `docs/`) describe the code and the derived results.
- They contain tables of numbers taken from `outputs/`. Those numbers carry the CC BY-NC-SA 4.0 terms above.
