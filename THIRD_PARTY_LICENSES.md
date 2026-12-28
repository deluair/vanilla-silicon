# Third-Party Licenses & Data Provenance

All original source code in this repository (`silicon/`, `baselines/`, `scripts/`, `tests/`) is licensed under the [MIT License](LICENSE).

The repository also pins primary-source public data artifacts under `data/` (SHA-256 verified by `scripts/fetch_data.py --verify`) whose upstream licenses or terms differ from MIT and remain governed by their respective upstream notices:

## 1. `data/RND_1.2.tar.gz` — GPL (>= 2)

- **Package:** `RND` (Risk Neutral Density Extraction Package), version `1.2` (2017-01-10)
- **Author / Maintainer:** Kam Hamidieh (published on CRAN)
- **Upstream URL:** `https://cran.r-project.org/src/contrib/RND_1.2.tar.gz`
- **SHA-256:** `05b18330fbe734153a9e387402f16ee9242bc54ff12a0a7e20880dc2df5585e6`
- **Upstream License:** **GNU General Public License, version 2 or later (`GPL (>= 2)`)** (per `RND/DESCRIPTION` inside the archive)
- **Scope & Separation:** `data/RND_1.2.tar.gz` is archived unmodified solely as a reproducible primary-source provenance pin for `RND/data/sp500.2013.06.24.rda` (Cboe S&P 500 Delayed Quote Table snapshot on 2013-06-24, extracted offline by `scripts/fetch_data.py` into `data/sp500_2013_06_24.csv`). No R source files (`RND/R/*.R`) from this tarball are executed, ported, linked, or incorporated into `vanilla-silicon`. Redistribution of `data/RND_1.2.tar.gz` remains subject to the terms of `GPL (>= 2)`.

## 2. Other Primary-Source Market & Macro Data

- **FRED `DTB3` (3-Month Treasury Bill Secondary Market Rate, Discount Basis, 2013-06-24 = 0.06%):** Board of Governors of the Federal Reserve System (US), retrieved from FRED (public government statistical series).
- **Deribit Public Market API Snapshots (`data/deribit_btc_options.json`, `data/deribit_eth_options.json`, `data/deribit_options.csv`):** Public unauthenticated order-book summary snapshots retrieved from `https://www.deribit.com/api/v2/public/get_book_summary_by_currency` on `2026-12-24T14:27:43+00:00` UTC for academic/benchmarking reproducibility.
