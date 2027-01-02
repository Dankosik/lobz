# lobz 1.0.0 Reproducible Benchmark Results

Measured on a single **Apple M5 Pro** workstation (`macOS-26.6-arm64`, 15 logical cores, 48.0 GiB RAM) using [`bench/run_bench.py`](run_bench.py) (`--workers 1,4`, `--part-rows 524288`, `--warmups 1`, `--rounds 3`) with strict pre-timing bit-exact roundtrip verification (schema, row order, exact IEEE-754 `f64` bit patterns, null validity bitmaps, 1% mid-stream slices, symbol seeks, and full-prefix reference BBO verification).

- **Toolchains:** Rust `rustc 1.101.0 (4fe83d837 2026-12-22)` (`--release`), Python `3.15.3`
- **Core & Ecosystem Versions:** `lobz` `1.0.0`, `lobz_py` `1.0.0`, `pyarrow` `27.0.0`, `numpy` `2.6.0`, `polars` `2.2.0`, `duckdb` `2.0.1`, `aura` `1.1.0`
- **Reproduction & Methodology:** See [`bench/README.md`](README.md) for dataset download URLs, normalized Arrow IPC SHA-256 checksums, deterministic scenario seeds, and CLI flags.

---

## Executive Summary

- **Real Exchange L2 (3 public crypto feeds, 15,796,740 rows, 835.67 MB Arrow IPC):**
  - `lobz` (`524k`, v2 `Optimal`, measured on `15c722e`) compresses to **29.074 MB** (`1.841 B/row`, **28.74×** vs uncompressed Arrow IPC) — **3.41× smaller than Parquet + Zstd-12** (`99.006 MB`), **3.48× smaller than Parquet + Zstd-3** (`101.048 MB`), and **15.1% smaller than Aura 1.1.0** (`34.232 MB`).
  - `lobz --seed` (`524k`) embeds full per-part resting L2 book seeds for O(1) mid-file BBO reconstruction in **29.107 MB** — only **+33 KB (+0.11%)** over unseeded `lobz` (and on `t03` is 1 KB smaller than unseeded).
  - `lobz --single` reaches **28.779 MB** (`1.822 B/row`, **29.04×**).
  - At 4 workers, `lobz` packs in **0.554 s** (`28.51 M/s`) and unpacks in **0.338 s** (`46.74 M/s`), `lobz --fast` packs in **0.447 s** (`35.34 M/s`) and unpacks in **0.333 s** (`47.44 M/s`), and zero-copy `lobz_py` packs in **0.488 s** (`32.37 M/s`) and unpacks in **0.263 s** (`60.06 M/s`) — **7.8×–9.6× faster pack** than Aura 1.1.0 (`4.307 s`) and **10.9×–13.5× faster pack** than Parquet + Zstd-12 (`6.049 s`), with CLI peak RSS of **174 / 97 MiB** (1t) and **362 / 231 MiB** (4t) vs Aura's **1,061–1,065 MiB** pack RSS.
- **Extra Side Columns (`book_main`, 1,645,840 rows, 77.56 MB Arrow IPC, 7 cols incl. `orders: Int64`):**
  - `lobz` compresses to **4.966 MB** (`lobz_seed`: **4.968 MB**, +2 KB / +0.04%), **2.13× smaller than Parquet + Zstd-12** (`10.601 MB`). Aura 1.1.0 is 6.2% smaller here (**4.657 MB**), while `lobz_py` at 4t packs **7.6× faster** (`0.067 s` / `24.61 M/s` vs `0.509 s` / `3.23 M/s`) and unpacks **4.4× faster** (`0.036 s` / `46.17 M/s` vs `0.160 s` / `10.29 M/s`).
- **4-Feed Combined Total (`17,442,580` rows, `913.23 MB` Arrow IPC):**
  - `lobz` **34.040 MB** (`1.952 B/row`, 26.83×) · `lobz_seed` **34.075 MB** (+35 KB / +0.10%) · `lobz_single` **33.751 MB** · `Aura 1.1.0` **38.889 MB** (`2.230 B/row`) · `Parquet + Zstd-12` **109.607 MB** · `Parquet + Zstd-3` **111.798 MB**.
- **7-Scenario Deterministic Stress Suite:**
  - `lobz` wins on compression ratio on **`topn_snapshots`** (**522.19×** vs Aura `383.91×`), **`multi_symbol_50`** (**78.75×** vs Aura `63.43×`), **`wide_outlier_span`** (**26.52×** vs Aura `25.74×`), and **`extra_cme_okx_cols`** (**23.63×** vs Aura `23.29×`), and packs **2.4×–9.9× faster** than Aura across all 7 scenarios.
  - Aura is smaller on **`deep_deltas`** (`34.66×` vs `30.59×`), **`negative_spreads`** (`27.72×` vs `20.12×`), and **`seeded_book_seek_1pct`** (`29.76×` vs `28.51×` unseeded / `27.44×` seeded), and faster on single-threaded full unpack and unseeded raw-event 1% slices.
  - On **`seeded_book_seek_1pct`** (500k rows across 16 parts, seeking a 1% window at `[50%, 51%]` with exact resting-book live BBO verification), **`lobz_py` seeded BBO seek completes in 5.0 ms (1t) / 5.7 ms (4t) vs Aura 10.1 ms (1t) / 8.3 ms (4t)** (both passing exact `BBO (ok)`).

---

## Part 1 — Real Exchange L2 Datasets (17.44M Rows Across 4 Feeds)

### 1.1 Combined 3-Feed Public Crypto Summary (`t03` + `t12` + `t19`)

Aggregated across the three public exchange feeds (**15,796,740 rows**, **835.67 MB** uncompressed Arrow IPC, `52.90 B/row`):
- **`t03`** — Bybit `LTCUSDT` `ob500` (`5,853,409` rows, 8 cols, `322.68 MB` IPC)
- **`t12`** — Crypto Lake Binance `AVAX-USDT` (`3,943,331` rows, 6 cols, `158.23 MB` IPC)
- **`t19`** — Tardis Bybit `BTCUSDT` (`6,000,000` rows, 8 cols, `354.76 MB` IPC)

Sizes and times are exact sums of the three per-dataset medians; Peak RSS is the maximum observed child-process `ru_maxrss` across the three datasets.

| Codec | Workers | Total Size (MB) | B/row | Ratio vs IPC | Pack (s) | Pack (M/s) | Unpack (s) | Unpack (M/s) | 1% Slice (s) | Peak RSS P/U (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arrow IPC (uncompressed) | — | 835.670 | 52.90 | 1.00× | — | — | — | — | — | — |
| `lobz` (`524k`, v2) | 1 | **29.074** | **1.841** | **28.74×** | 1.664 | 9.49 | 1.098 | 14.39 | 0.1136 | **174 / 97** |
| `lobz` (`524k`, v2) | 4 | **29.074** | **1.841** | **28.74×** | 0.554 | 28.51 | 0.338 | 46.74 | 0.1143 | 362 / 231 |
| `lobz_fast` (`524k`, v1) | 1 | 30.070 | 1.904 | 27.79× | 1.269 | 12.45 | 0.922 | 17.13 | 0.1102 | **170 / 97** |
| `lobz_fast` (`524k`, v1) | 4 | 30.070 | 1.904 | 27.79× | **0.447** | **35.34** | 0.333 | 47.44 | 0.1145 | 356 / 222 |
| `lobz_seed` (`524k`, v2) | 1 | **29.107** | **1.843** | **28.71×** | 2.310 | 6.84 | 0.990 | 15.96 | 0.1170 | 183 / 100 |
| `lobz_seed` (`524k`, v2) | 4 | **29.107** | **1.843** | **28.71×** | 0.909 | 17.38 | 0.443 | 35.66 | 0.1222 | 365 / 234 |
| `lobz_single` (`LOBP`, v2) | 1 | **28.779** | **1.822** | **29.04×** | 2.512 | 6.29 | 1.300 | 12.15 | 1.1526 | 921 / 567 |
| `lobz_py` *(in-mem PyCapsule, v2)*¹ | 1 | **29.074** | **1.841** | **28.74×** | 1.706 | 9.26 | 0.919 | 17.19 | 0.0989 | 540 / 448 |
| `lobz_py` *(in-mem PyCapsule, v2)*¹ | 4 | **29.074** | **1.841** | **28.74×** | 0.488 | 32.37 | **0.263** | **60.06** | 0.0983 | 644 / 492 |
| `aura` (`1.1.0`) | 1 | 34.232 | 2.167 | 24.41× | 3.539 | 4.46 | 1.008 | 15.67 | 0.0373 | 1,065 / 522 |
| `aura` (`1.1.0`) | 4 | 34.232 | 2.167 | 24.41× | 4.307 | 3.67 | 0.601 | 26.28 | **0.0338** | 1,061 / 590 |
| `parquet_zstd3` (`524k`) | 1 | 101.048 | 6.397 | 8.27× | 2.656 | 5.95 | 1.474 | 10.72 | 0.8181 | 443 / 519 |
| `parquet_zstd3` (`524k`) | 4 | 101.048 | 6.397 | 8.27× | 2.641 | 5.98 | 1.386 | 11.40 | 0.7290 | 443 / 534 |
| `parquet_zstd12` (`524k`) | 1 | 99.006 | 6.267 | 8.44× | 8.589 | 1.84 | 1.890 | 8.36 | 0.7468 | 457 / 520 |
| `parquet_zstd12` (`524k`) | 4 | 99.006 | 6.267 | 8.44× | 6.049 | 2.61 | 1.690 | 9.35 | 0.8178 | 458 / 530 |

*¹ `lobz_py` measures zero-copy in-memory Arrow PyCapsule `Table <-> .lobz` without intermediate Arrow IPC file serialization; all other rows time full file-to-file `Arrow IPC <-> archive` roundtrips. All `lobz*` rows in Part 1 were measured on merged v2 `15c722e`; `Aura 1.1.0` and `Parquet` rows are from the identical-host, identical-input `bench/run_bench.py` run.*

---

### 1.2 Per-Dataset Real Exchange Tables

#### Dataset `t03` — Bybit `LTCUSDT` `ob500`

**Rows:** 5,853,409 · **Cols:** 8 · **Uncompressed Arrow IPC:** 322.68 MB (55.13 B/row) · **1% time slice:** 47,124 rows

| Codec | Workers | Status | Size (MB) | B/row | Ratio vs IPC | Pack (s) | Pack (M/s) | Unpack (s) | Unpack (M/s) | 1% Slice (s) | Sym / BBO Seek (s) | Peak RSS P/U (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lobz` | 1 | PASS | 10.396 | 1.776 | 31.04× | 0.583 | 10.05 | 0.488 | 12.01 | 0.0376 | — | 85 / 58 |
| `lobz` | 4 | PASS | 10.396 | 1.776 | 31.04× | 0.193 | 30.39 | 0.117 | 49.84 | 0.0358 | — | 286 / 172 |
| `lobz_fast` | 1 | PASS | 10.646 | 1.819 | 30.31× | 0.423 | 13.85 | 0.338 | 17.31 | 0.0357 | — | 80 / 57 |
| `lobz_fast` | 4 | PASS | 10.646 | 1.819 | 30.31× | 0.154 | 38.01 | 0.127 | 45.91 | 0.0375 | — | 278 / 178 |
| `lobz_seed` | 1 | PASS | 10.395 | 1.776 | 31.04× | 0.781 | 7.50 | 0.344 | 17.00 | 0.0357 | — | 87 / 57 |
| `lobz_seed` | 4 | PASS | 10.395 | 1.776 | 31.04× | 0.273 | 21.44 | 0.116 | 50.68 | 0.0365 | — | 277 / 172 |
| `lobz_single` | 1 | PASS | 10.248 | 1.751 | 31.49× | 0.610 | 9.60 | 0.356 | 16.43 | 0.3286 | — | 826 / 451 |
| `lobz_single` | 4 | SKIPPED | — | — | — | — | — | — | — | — | — | — |
| `lobz_py` | 1 | PASS | 10.396 | 1.776 | 31.04× | 0.558 | 10.49 | 0.317 | 18.47 | 0.0301 | — | 425 / 397 |
| `lobz_py` | 4 | PASS | 10.396 | 1.776 | 31.04× | 0.159 | 36.73 | 0.089 | 66.01 | 0.0282 | — | 544 / 421 |
| `parquet_zstd3` | 1 | PASS | 35.442 | 6.055 | 9.10× | 1.235 | 4.74 | 0.613 | 9.55 | 0.3769 | — | 410 / 494 |
| `parquet_zstd3` | 4 | PASS | 35.442 | 6.055 | 9.10× | 1.248 | 4.69 | 0.680 | 8.61 | 0.3281 | — | 410 / 498 |
| `parquet_zstd12` | 1 | PASS | 34.843 | 5.953 | 9.26× | 2.325 | 2.52 | 0.621 | 9.42 | 0.3281 | — | 427 / 494 |
| `parquet_zstd12` | 4 | PASS | 34.843 | 5.953 | 9.26× | 2.902 | 2.02 | 0.910 | 6.43 | 0.4044 | — | 427 / 497 |
| `aura` | 1 | PASS | 11.680 | 1.995 | 27.63× | 1.751 | 3.34 | 0.684 | 8.56 | 0.0219 | — | 1065 / 456 |
| `aura` | 4 | PASS | 11.680 | 1.995 | 27.63× | 2.098 | 2.79 | 0.381 | 15.38 | 0.0123 | — | 1061 / 501 |

#### Dataset `t12` — Crypto Lake Binance `AVAX-USDT`

**Rows:** 3,943,331 · **Cols:** 6 · **Uncompressed Arrow IPC:** 158.23 MB (40.13 B/row) · **1% time slice:** 43,639 rows

| Codec | Workers | Status | Size (MB) | B/row | Ratio vs IPC | Pack (s) | Pack (M/s) | Unpack (s) | Unpack (M/s) | 1% Slice (s) | Sym / BBO Seek (s) | Peak RSS P/U (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lobz` | 1 | PASS | 9.282 | 2.354 | 17.05× | 0.418 | 9.43 | 0.223 | 17.64 | 0.0348 | — | 86 / 48 |
| `lobz` | 4 | PASS | 9.282 | 2.354 | 17.05× | 0.154 | 25.68 | 0.096 | 41.05 | 0.0364 | — | 270 / 145 |
| `lobz_fast` | 1 | PASS | 9.627 | 2.441 | 16.44× | 0.330 | 11.95 | 0.224 | 17.64 | 0.0350 | — | 85 / 48 |
| `lobz_fast` | 4 | PASS | 9.627 | 2.441 | 16.44× | 0.122 | 32.35 | 0.081 | 48.44 | 0.0356 | — | 255 / 143 |
| `lobz_seed` | 1 | PASS | 9.315 | 2.362 | 16.99× | 0.587 | 6.72 | 0.246 | 16.00 | 0.0380 | — | 98 / 48 |
| `lobz_seed` | 4 | PASS | 9.315 | 2.362 | 16.99× | 0.215 | 18.36 | 0.084 | 46.72 | 0.0372 | — | 258 / 144 |
| `lobz_single` | 1 | PASS | 9.285 | 2.355 | 17.04× | 0.538 | 7.33 | 0.245 | 16.10 | 0.2340 | — | 465 / 264 |
| `lobz_single` | 4 | SKIPPED | — | — | — | — | — | — | — | — | — | — |
| `lobz_py` | 1 | PASS | 9.282 | 2.354 | 17.05× | 0.475 | 8.31 | 0.229 | 17.23 | 0.0338 | — | 290 / 244 |
| `lobz_py` | 4 | PASS | 9.282 | 2.354 | 17.05× | 0.134 | 29.35 | 0.065 | 60.31 | 0.0333 | — | 402 / 274 |
| `parquet_zstd3` | 1 | PASS | 30.728 | 7.792 | 5.15× | 0.599 | 6.59 | 0.417 | 9.46 | 0.2313 | — | 273 / 329 |
| `parquet_zstd3` | 4 | PASS | 30.728 | 7.792 | 5.15× | 0.561 | 7.03 | 0.259 | 15.25 | 0.2009 | — | 273 / 338 |
| `parquet_zstd12` | 1 | PASS | 29.982 | 7.603 | 5.28× | 1.506 | 2.62 | 0.298 | 13.22 | 0.1986 | — | 309 / 323 |
| `parquet_zstd12` | 4 | PASS | 29.982 | 7.603 | 5.28× | 1.632 | 2.42 | 0.298 | 13.23 | 0.1969 | — | 310 / 336 |
| `aura` | 1 | PASS | 10.879 | 2.759 | 14.54× | 0.857 | 4.60 | 0.117 | 33.67 | 0.0086 | — | 640 / 285 |
| `aura` | 4 | PASS | 10.879 | 2.759 | 14.54× | 1.101 | 3.58 | 0.113 | 34.88 | 0.0102 | — | 650 / 330 |

#### Dataset `t19` — Tardis Bybit `BTCUSDT`

**Rows:** 6,000,000 · **Cols:** 8 · **Uncompressed Arrow IPC:** 354.76 MB (59.13 B/row) · **1% time slice:** 47,299 rows · **Symbol seek (`BTCUSDT`):** 6,000,000 rows

| Codec | Workers | Status | Size (MB) | B/row | Ratio vs IPC | Pack (s) | Pack (M/s) | Unpack (s) | Unpack (M/s) | 1% Slice (s) | Sym / BBO Seek (s) | Peak RSS P/U (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lobz` | 1 | PASS | 9.396 | 1.566 | 37.76× | 0.663 | 9.06 | 0.387 | 15.50 | 0.0412 | 0.3807 sym | 174 / 97 |
| `lobz` | 4 | PASS | 9.396 | 1.566 | 37.76× | 0.207 | 29.03 | 0.125 | 47.91 | 0.0421 | 0.1260 sym | 362 / 231 |
| `lobz_fast` | 1 | PASS | 9.797 | 1.633 | 36.21× | 0.516 | 11.64 | 0.360 | 16.66 | 0.0395 | 0.3609 sym | 170 / 97 |
| `lobz_fast` | 4 | PASS | 9.797 | 1.633 | 36.21× | 0.171 | 35.08 | 0.125 | 47.84 | 0.0414 | 0.1256 sym | 356 / 222 |
| `lobz_seed` | 1 | PASS | 9.397 | 1.566 | 37.75× | 0.942 | 6.37 | 0.400 | 15.01 | 0.0433 | 0.4289 sym | 183 / 100 |
| `lobz_seed` | 4 | PASS | 9.397 | 1.566 | 37.75× | 0.421 | 14.26 | 0.243 | 24.67 | 0.0485 | 0.1668 sym | 365 / 234 |
| `lobz_single` | 1 | PASS | 9.246 | 1.541 | 38.37× | 1.364 | 4.40 | 0.699 | 8.58 | 0.5900 | 0.6826 sym | 921 / 567 |
| `lobz_single` | 4 | SKIPPED | — | — | — | — | — | — | — | — | — | — |
| `lobz_py` | 1 | PASS | 9.396 | 1.566 | 37.76× | 0.673 | 8.92 | 0.373 | 16.08 | 0.0350 | 0.3759 sym | 540 / 448 |
| `lobz_py` | 4 | PASS | 9.396 | 1.566 | 37.76× | 0.195 | 30.84 | 0.109 | 55.08 | 0.0368 | 0.1034 sym | 644 / 492 |
| `parquet_zstd3` | 1 | PASS | 34.878 | 5.813 | 10.17× | 0.822 | 7.30 | 0.444 | 13.50 | 0.2099 | 0.4556 sym | 443 / 519 |
| `parquet_zstd3` | 4 | PASS | 34.878 | 5.813 | 10.17× | 0.832 | 7.21 | 0.447 | 13.43 | 0.2000 | 0.3800 sym | 443 / 534 |
| `parquet_zstd12` | 1 | PASS | 34.181 | 5.697 | 10.38× | 4.758 | 1.26 | 0.971 | 6.18 | 0.2201 | 0.8356 sym | 457 / 520 |
| `parquet_zstd12` | 4 | PASS | 34.181 | 5.697 | 10.38× | 1.515 | 3.96 | 0.482 | 12.45 | 0.2165 | 0.4033 sym | 458 / 530 |
| `aura` | 1 | PASS | 11.673 | 1.945 | 30.39× | 0.931 | 6.45 | 0.207 | 29.00 | 0.0068 | 0.1987 sym | 1035 / 522 |
| `aura` | 4 | PASS | 11.673 | 1.945 | 30.39× | 1.108 | 5.42 | 0.107 | 56.30 | 0.0113 | 0.3137 sym | 1048 / 590 |

---

### 1.3 Dataset `book_main` — 7-Column Feed with `orders: Int64` Side Column

**Rows:** 1,645,840 · **Cols:** 7 (including `orders: Int64` side column via `PART_FLAG_SIDE_COLUMNS`) · **Uncompressed Arrow IPC:** 77.56 MB (47.13 B/row) · **1% time slice:** 16,464 rows

| Codec | Workers | Status | Size (MB) | B/row | Ratio vs IPC | Pack (s) | Pack (M/s) | Unpack (s) | Unpack (M/s) | 1% Slice (s) | Peak RSS P/U (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lobz` | 1 | PASS | 4.966 | 3.017 | 15.62× | 0.212 | 7.76 | 0.116 | 14.22 | 0.0411 | 145 / 60 |
| `lobz` | 4 | PASS | 4.966 | 3.017 | 15.62× | 0.123 | 13.42 | 0.061 | 27.01 | 0.0464 | 234 / 134 |
| `lobz_fast` | 1 | PASS | 4.979 | 3.025 | 15.58× | 0.196 | 8.38 | 0.133 | 12.35 | 0.0429 | 156 / 61 |
| `lobz_fast` | 4 | PASS | 4.979 | 3.025 | 15.58× | 0.091 | 18.17 | 0.063 | 26.19 | 0.0482 | 236 / 135 |
| `lobz_seed` | 1 | PASS | 4.968 | 3.018 | 15.61× | 0.306 | 5.38 | 0.122 | 13.46 | 0.0462 | 157 / 61 |
| `lobz_seed` | 4 | PASS | 4.968 | 3.018 | 15.61× | 0.158 | 10.43 | 0.054 | 30.39 | 0.0430 | 213 / 133 |
| `lobz_single` | 1 | PASS | 4.972 | 3.021 | 15.60× | 0.201 | 8.20 | 0.116 | 14.14 | 0.1103 | 190 / 146 |
| `lobz_single` | 4 | SKIPPED | — | — | — | — | — | — | — | — | — |
| `lobz_py` *(in-mem PyCapsule)* | 1 | PASS | 4.966 | 3.017 | 15.62× | 0.186 | 8.84 | 0.101 | 16.24 | 0.0336 | 210 / 171 |
| `lobz_py` *(in-mem PyCapsule)* | 4 | PASS | 4.966 | 3.017 | 15.62× | **0.067** | **24.61** | **0.036** | **46.17** | 0.0326 | 296 / 200 |
| `aura` (`1.1.0`) | 1 | PASS | **4.657** | **2.829** | **16.66×** | 0.566 | 2.91 | 0.066 | 25.00 | **0.0175** | 347 / 186 |
| `aura` (`1.1.0`) | 4 | PASS | **4.657** | **2.829** | **16.66×** | 0.509 | 3.23 | 0.160 | 10.29 | 0.0271 | 349 / 228 |
| `parquet_zstd3`¹ | 1 | PASS | 10.750 | 6.532 | 7.21× | 0.334 | 4.93 | 0.433 | 3.80 | 0.4231 | 197 / 225 |
| `parquet_zstd3`¹ | 4 | PASS | 10.750 | 6.532 | 7.21× | 0.284 | 5.79 | 0.244 | 6.75 | 0.1984 | 197 / 227 |
| `parquet_zstd12`¹ | 1 | PASS | 10.601 | 6.441 | 7.32× | 0.585 | 2.82 | 0.289 | 5.70 | 0.2572 | 235 / 225 |
| `parquet_zstd12`¹ | 4 | PASS | 10.601 | 6.441 | 7.32× | 0.891 | 1.85 | 0.510 | 3.23 | 0.5568 | 234 / 227 |

*¹ Parquet rows on `book_main` were measured immediately after fixing tz-naive timestamp filter handling in `bench/run_bench.py`, using identical config (`workers=[1, 4]`, `part_rows=524,288`, `warmups=1`, `rounds=3`) on the same host.*

---

## Part 2 — 7-Scenario Deterministic Stress Suite (`--synthetic`)

Scenarios 1–6 were run at `250,000` rows (`part_rows=524,288`, single-part `LOBZ`); Scenario 7 (`seeded_book_seek_1pct`) ran at `500,000` rows across **16 parts** (`part_rows=31,250`) to stress multi-part seeded mid-stream BBO seek at `[50%, 51%]`.

### 2.1 Cross-Scenario Summary

| Scenario | Rows (Cols) | Raw IPC | `lobz` (Ratio) | `lobz_seed` (Ratio) | `Aura 1.1.0` (Ratio) | `Parquet+Zstd-12` (Ratio) | Pack 1t / 4t (`lobz_py` vs `Aura`) | Highlight / Seek Result |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `deep_deltas` | 250k (8) | 13.78 MB | 0.451 MB (30.59×) | 0.451 MB (30.59×) | **0.398 MB (34.66×)** | 1.760 MB (7.83×) | `0.031 s / 0.034 s` vs `0.218 s / 0.191 s` | Aura 11.8% smaller; `lobz_py` packs 5.6–7.0× faster |
| `topn_snapshots` | 250k (7) | 11.78 MB | **0.023 MB (522.19×)** | **0.023 MB (522.19×)** | 0.031 MB (383.91×) | 0.110 MB (106.88×) | `0.006 s / 0.005 s` vs `0.154 s / 0.217 s` | Auto Snapshot-Diff: `lobz` **1.35× smaller than Aura**, **4.78× smaller than Parquet** |
| `multi_symbol_50` | 250k (7) | 13.89 MB | **0.176 MB (78.75×)** | **0.176 MB (78.75×)** | 0.219 MB (63.43×) | 0.660 MB (21.05×) | `0.030 s / 0.029 s` vs `0.209 s / 1.211 s` | `lobz` **1.24× smaller**; symbol seek `lobz_py` **5.3 ms** (1t) / **5.4 ms** (4t) vs Aura `7.3 ms` / `134.6 ms` |
| `wide_outlier_span` | 250k (6) | 9.78 MB | **0.369 MB (26.52×)** | **0.369 MB (26.52×)** | 0.380 MB (25.74×) | 1.151 MB (8.50×) | `0.038 s / 0.035 s` vs `0.210 s / 0.222 s` | `BODY_FLAG_PRICE_TABLE` handles `~10^8` tick span; `lobz` smaller & 5.5–6.3× faster pack |
| `negative_spreads` | 250k (6) | 9.78 MB | 0.486 MB (20.12×) | 0.486 MB (20.12×) | **0.353 MB (27.72×)** | 1.278 MB (7.66×) | `0.043 s / 0.044 s` vs `0.374 s / 0.208 s` | Signed negative prices (`-12.50..+8.75`); Aura smaller, `lobz_py` packs 4.7–8.7× faster |
| `extra_cme_okx_cols` | 250k (10) | 16.46 MB | **0.697 MB (23.63×)** | **0.697 MB (23.63×)** | 0.707 MB (23.29×) | 2.000 MB (8.23×) | `0.044 s / 0.040 s` vs `0.209 s / 0.237 s` | `PART_FLAG_SIDE_COLUMNS` (`orders`, `flags`, nullable `venue_tag`): `lobz` smaller & 4.8–5.9× faster pack |
| `seeded_book_seek_1pct` | 500k (8) | 27.56 MB | 0.967 MB (28.51×) | 1.004 MB (27.44×) | **0.926 MB (29.76×)** | 4.803 MB (5.74×) | `0.193 s / 0.058 s` vs `0.450 s / 0.576 s` | **1% seeded BBO seek (`BBO (ok)`):** `lobz_py` **5.0 ms (1t) / 5.7 ms (4t)** vs Aura **10.1 ms (1t) / 8.3 ms (4t)** |

*Note on `lobz_seed` overhead:* Scenarios 1–6 fit inside a single `524k`-row part (zero continuation parts, so zero seed bytes emitted). Scenario 7 (`seeded_book_seek_1pct`) splits 500,000 rows into 16 parts of 31,250 rows (15 seeded continuation parts with deep resting levels), adding **+37 KB (+3.83%)** over unseeded `lobz` (`0.967 MB -> 1.004 MB`).

---

### 2.2 Per-Scenario Measured Tables

#### Scenario 1: `deep_deltas`

**Rows:** 250,000 · **Cols:** 8 · **Uncompressed Arrow IPC:** 13.78 MB (55.13 B/row) · **1% time slice:** 2,485 rows

| Codec | Workers | Status | Size (MB) | B/row | Ratio vs IPC | Pack (s) | Pack (M/s) | Unpack (s) | Unpack (M/s) | 1% Slice (s) | Sym / BBO Seek (s) | Peak RSS P/U (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lobz` | 1 | PASS | 0.451 | 1.802 | 30.59× | 0.044 | 5.64 | 0.031 | 8.10 | 0.0294 | — | 57 / 37 |
| `lobz` | 4 | PASS | 0.451 | 1.802 | 30.59× | 0.042 | 5.94 | 0.031 | 7.97 | 0.0284 | — | 57 / 37 |
| `lobz_fast` | 1 | PASS | 0.453 | 1.811 | 30.44× | 0.038 | 6.60 | 0.029 | 8.50 | 0.0273 | — | 57 / 37 |
| `lobz_fast` | 4 | PASS | 0.453 | 1.811 | 30.44× | 0.037 | 6.82 | 0.029 | 8.67 | 0.0276 | — | 57 / 37 |
| `lobz_seed` | 1 | PASS | 0.451 | 1.802 | 30.59× | 0.054 | 4.65 | 0.029 | 8.77 | 0.0269 | — | 57 / 37 |
| `lobz_seed` | 4 | PASS | 0.451 | 1.802 | 30.59× | 0.053 | 4.68 | 0.031 | 8.03 | 0.0271 | — | 57 / 37 |
| `lobz_py` | 1 | PASS | 0.451 | 1.802 | 30.59× | 0.031 | 8.07 | 0.020 | 12.82 | 0.0196 | — | 122 / 101 |
| `lobz_py` | 4 | PASS | 0.451 | 1.802 | 30.59× | 0.034 | 7.37 | 0.020 | 12.54 | 0.0205 | — | 132 / 101 |
| `parquet_zstd3` | 1 | PASS | 1.819 | 7.277 | 7.58× | 0.034 | 7.34 | 0.173 | 1.44 | 0.1740 | — | 124 / 148 |
| `parquet_zstd3` | 4 | PASS | 1.819 | 7.277 | 7.58× | 0.042 | 5.93 | 0.221 | 1.13 | 0.2026 | — | 125 / 149 |
| `parquet_zstd12` | 1 | PASS | 1.760 | 7.039 | 7.83× | 0.201 | 1.25 | 0.208 | 1.20 | 0.2018 | — | 150 / 148 |
| `parquet_zstd12` | 4 | PASS | 1.760 | 7.039 | 7.83× | 0.174 | 1.44 | 0.188 | 1.33 | 0.1879 | — | 150 / 148 |
| `aura` | 1 | PASS | 0.398 | 1.591 | 34.66× | 0.218 | 1.15 | 0.009 | 27.95 | 0.0060 | — | 191 / 109 |
| `aura` | 4 | PASS | 0.398 | 1.591 | 34.66× | 0.191 | 1.31 | 0.007 | 34.17 | 0.0059 | — | 191 / 109 |

#### Scenario 2: `topn_snapshots`

**Rows:** 250,000 · **Cols:** 7 · **Uncompressed Arrow IPC:** 11.78 MB (47.13 B/row) · **1% time slice:** 2,480 rows

| Codec | Workers | Status | Size (MB) | B/row | Ratio vs IPC | Pack (s) | Pack (M/s) | Unpack (s) | Unpack (M/s) | 1% Slice (s) | Sym / BBO Seek (s) | Peak RSS P/U (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lobz` | 1 | PASS | 0.023 | 0.090 | 522.19× | 0.017 | 14.97 | 0.016 | 15.96 | 0.0139 | — | 34 / 25 |
| `lobz` | 4 | PASS | 0.023 | 0.090 | 522.19× | 0.018 | 14.21 | 0.015 | 16.50 | 0.0126 | — | 34 / 26 |
| `lobz_fast` | 1 | PASS | 0.023 | 0.091 | 519.01× | 0.016 | 15.60 | 0.014 | 18.41 | 0.0123 | — | 32 / 25 |
| `lobz_fast` | 4 | PASS | 0.023 | 0.091 | 519.01× | 0.016 | 15.97 | 0.014 | 17.37 | 0.0122 | — | 33 / 26 |
| `lobz_seed` | 1 | PASS | 0.023 | 0.090 | 522.19× | 0.023 | 11.07 | 0.014 | 17.76 | 0.0122 | — | 34 / 25 |
| `lobz_seed` | 4 | PASS | 0.023 | 0.090 | 522.19× | 0.021 | 12.09 | 0.012 | 20.26 | 0.0110 | — | 34 / 26 |
| `lobz_py` | 1 | PASS | 0.023 | 0.090 | 522.19× | 0.006 | 44.39 | 0.003 | 84.26 | 0.0031 | — | 102 / 89 |
| `lobz_py` | 4 | PASS | 0.023 | 0.090 | 522.19× | 0.005 | 45.53 | 0.003 | 80.10 | 0.0031 | — | 102 / 89 |
| `parquet_zstd3` | 1 | PASS | 0.119 | 0.475 | 99.15× | 0.017 | 14.50 | 0.169 | 1.48 | 0.1690 | — | 87 / 141 |
| `parquet_zstd3` | 4 | PASS | 0.119 | 0.475 | 99.15× | 0.018 | 13.53 | 0.189 | 1.33 | 0.1768 | — | 87 / 141 |
| `parquet_zstd12` | 1 | PASS | 0.110 | 0.441 | 106.88× | 0.039 | 6.36 | 0.181 | 1.38 | 0.1863 | — | 89 / 141 |
| `parquet_zstd12` | 4 | PASS | 0.110 | 0.441 | 106.88× | 0.032 | 7.75 | 0.188 | 1.33 | 0.1720 | — | 88 / 141 |
| `aura` | 1 | PASS | 0.031 | 0.123 | 383.91× | 0.154 | 1.62 | 0.006 | 39.49 | 0.0045 | — | 160 / 105 |
| `aura` | 4 | PASS | 0.031 | 0.123 | 383.91× | 0.217 | 1.15 | 0.008 | 33.05 | 0.0053 | — | 167 / 106 |

#### Scenario 3: `multi_symbol_50`

**Rows:** 250,000 · **Cols:** 7 · **Uncompressed Arrow IPC:** 13.89 MB (55.54 B/row) · **1% time slice:** 2,411 rows · **Symbol seek (`MEME00-USDT`):** 2,891 rows

| Codec | Workers | Status | Size (MB) | B/row | Ratio vs IPC | Pack (s) | Pack (M/s) | Unpack (s) | Unpack (M/s) | 1% Slice (s) | Sym / BBO Seek (s) | Peak RSS P/U (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lobz` | 1 | PASS | 0.176 | 0.705 | 78.75× | 0.043 | 5.86 | 0.020 | 12.22 | 0.0193 | 0.0134 sym | 48 / 32 |
| `lobz` | 4 | PASS | 0.176 | 0.705 | 78.75× | 0.048 | 5.21 | 0.023 | 10.88 | 0.0233 | 0.0162 sym | 49 / 32 |
| `lobz_fast` | 1 | PASS | 0.177 | 0.708 | 78.43× | 0.038 | 6.63 | 0.020 | 12.36 | 0.0187 | 0.0132 sym | 47 / 32 |
| `lobz_fast` | 4 | PASS | 0.177 | 0.708 | 78.43× | 0.038 | 6.53 | 0.020 | 12.56 | 0.0188 | 0.0132 sym | 47 / 32 |
| `lobz_seed` | 1 | PASS | 0.176 | 0.705 | 78.75× | 0.054 | 4.60 | 0.021 | 12.02 | 0.0188 | 0.0133 sym | 48 / 32 |
| `lobz_seed` | 4 | PASS | 0.176 | 0.705 | 78.75× | 0.058 | 4.29 | 0.025 | 10.08 | 0.0220 | 0.0170 sym | 49 / 32 |
| `lobz_py` | 1 | PASS | 0.176 | 0.705 | 78.75× | 0.030 | 8.30 | 0.011 | 23.20 | 0.0110 | **0.0053 sym** | 115 / 95 |
| `lobz_py` | 4 | PASS | 0.176 | 0.705 | 78.75× | 0.029 | 8.68 | 0.010 | 24.43 | 0.0106 | **0.0054 sym** | 115 / 95 |
| `parquet_zstd3` | 1 | PASS | 0.678 | 2.714 | 20.47× | 0.026 | 9.56 | 0.176 | 1.42 | 0.1666 | 0.1696 sym | 92 / 146 |
| `parquet_zstd3` | 4 | PASS | 0.678 | 2.714 | 20.47× | 0.031 | 8.11 | 0.234 | 1.07 | 0.1988 | 0.1969 sym | 92 / 152 |
| `parquet_zstd12` | 1 | PASS | 0.660 | 2.638 | 21.05× | 0.060 | 4.16 | 0.209 | 1.20 | 0.1995 | 0.2066 sym | 96 / 146 |
| `parquet_zstd12` | 4 | PASS | 0.660 | 2.638 | 21.05× | 0.056 | 4.45 | 0.196 | 1.27 | 0.1876 | 0.1821 sym | 96 / 152 |
| `aura` | 1 | PASS | 0.219 | 0.876 | 63.43× | 0.209 | 1.20 | 0.010 | 25.15 | 0.0058 | 0.0073 sym | 181 / 111 |
| `aura` | 4 | PASS | 0.219 | 0.876 | 63.43× | 1.211 | 0.21 | 0.024 | 10.48 | 0.0113 | 0.1346 sym | 186 / 112 |

#### Scenario 4: `wide_outlier_span`

**Rows:** 250,000 · **Cols:** 6 · **Uncompressed Arrow IPC:** 9.78 MB (39.13 B/row) · **1% time slice:** 2,467 rows

| Codec | Workers | Status | Size (MB) | B/row | Ratio vs IPC | Pack (s) | Pack (M/s) | Unpack (s) | Unpack (M/s) | 1% Slice (s) | Sym / BBO Seek (s) | Peak RSS P/U (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lobz` | 1 | PASS | 0.369 | 1.475 | 26.52× | 0.074 | 3.37 | 0.038 | 6.60 | 0.0385 | — | 71 / 39 |
| `lobz` | 4 | PASS | 0.369 | 1.475 | 26.52× | 0.061 | 4.07 | 0.034 | 7.44 | 0.0338 | — | 64 / 39 |
| `lobz_fast` | 1 | PASS | 0.369 | 1.475 | 26.52× | 0.048 | 5.21 | 0.031 | 8.17 | 0.0309 | — | 61 / 37 |
| `lobz_fast` | 4 | PASS | 0.369 | 1.475 | 26.52× | 0.045 | 5.56 | 0.033 | 7.67 | 0.0294 | — | 56 / 39 |
| `lobz_seed` | 1 | PASS | 0.369 | 1.475 | 26.52× | 0.060 | 4.14 | 0.029 | 8.68 | 0.0269 | — | 56 / 37 |
| `lobz_seed` | 4 | PASS | 0.369 | 1.475 | 26.52× | 0.064 | 3.92 | 0.029 | 8.61 | 0.0282 | — | 58 / 37 |
| `lobz_py` | 1 | PASS | 0.369 | 1.475 | 26.52× | 0.038 | 6.62 | 0.020 | 12.78 | 0.0198 | — | 128 / 101 |
| `lobz_py` | 4 | PASS | 0.369 | 1.475 | 26.52× | 0.035 | 7.18 | 0.019 | 13.37 | 0.0191 | — | 122 / 101 |
| `parquet_zstd3` | 1 | PASS | 1.198 | 4.793 | 8.16× | 0.028 | 8.84 | 0.184 | 1.36 | 0.1718 | — | 122 / 143 |
| `parquet_zstd3` | 4 | PASS | 1.198 | 4.793 | 8.16× | 0.029 | 8.71 | 0.172 | 1.45 | 0.1904 | — | 122 / 143 |
| `parquet_zstd12` | 1 | PASS | 1.151 | 4.602 | 8.50× | 0.128 | 1.95 | 0.215 | 1.16 | 0.2161 | — | 148 / 143 |
| `parquet_zstd12` | 4 | PASS | 1.151 | 4.602 | 8.50× | 0.132 | 1.89 | 0.190 | 1.32 | 0.2195 | — | 149 / 143 |
| `aura` | 1 | PASS | 0.380 | 1.520 | 25.74× | 0.210 | 1.19 | 0.008 | 31.42 | 0.0064 | — | 178 / 106 |
| `aura` | 4 | PASS | 0.380 | 1.520 | 25.74× | 0.222 | 1.12 | 0.009 | 28.26 | 0.0059 | — | 176 / 106 |

#### Scenario 5: `negative_spreads`

**Rows:** 250,000 · **Cols:** 6 · **Uncompressed Arrow IPC:** 9.78 MB (39.13 B/row) · **1% time slice:** 2,536 rows

| Codec | Workers | Status | Size (MB) | B/row | Ratio vs IPC | Pack (s) | Pack (M/s) | Unpack (s) | Unpack (M/s) | 1% Slice (s) | Sym / BBO Seek (s) | Peak RSS P/U (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lobz` | 1 | PASS | 0.486 | 1.945 | 20.12× | 0.050 | 4.99 | 0.029 | 8.69 | 0.0283 | — | 58 / 37 |
| `lobz` | 4 | PASS | 0.486 | 1.945 | 20.12× | 0.050 | 4.99 | 0.030 | 8.32 | 0.0279 | — | 62 / 37 |
| `lobz_fast` | 1 | PASS | 0.487 | 1.947 | 20.10× | 0.042 | 5.99 | 0.027 | 9.28 | 0.0258 | — | 58 / 37 |
| `lobz_fast` | 4 | PASS | 0.487 | 1.947 | 20.10× | 0.043 | 5.77 | 0.029 | 8.76 | 0.0280 | — | 57 / 38 |
| `lobz_seed` | 1 | PASS | 0.486 | 1.945 | 20.12× | 0.070 | 3.57 | 0.037 | 6.76 | 0.0335 | — | 65 / 38 |
| `lobz_seed` | 4 | PASS | 0.486 | 1.945 | 20.12× | 0.078 | 3.22 | 0.034 | 7.30 | 0.0321 | — | 65 / 39 |
| `lobz_py` | 1 | PASS | 0.486 | 1.945 | 20.12× | 0.043 | 5.88 | 0.022 | 11.41 | 0.0222 | — | 125 / 102 |
| `lobz_py` | 4 | PASS | 0.486 | 1.945 | 20.12× | 0.044 | 5.73 | 0.021 | 12.01 | 0.0201 | — | 127 / 101 |
| `parquet_zstd3` | 1 | PASS | 1.323 | 5.292 | 7.39× | 0.050 | 4.95 | 0.310 | 0.81 | 0.4318 | — | 123 / 144 |
| `parquet_zstd3` | 4 | PASS | 1.323 | 5.292 | 7.39× | 0.033 | 7.48 | 0.176 | 1.42 | 0.1715 | — | 122 / 143 |
| `parquet_zstd12` | 1 | PASS | 1.278 | 5.111 | 7.66× | 0.124 | 2.02 | 0.189 | 1.33 | 0.1906 | — | 149 / 143 |
| `parquet_zstd12` | 4 | PASS | 1.278 | 5.111 | 7.66× | 0.127 | 1.98 | 0.216 | 1.16 | 0.2039 | — | 148 / 143 |
| `aura` | 1 | PASS | 0.353 | 1.411 | 27.72× | 0.374 | 0.67 | 0.012 | 21.65 | 0.0077 | — | 180 / 106 |
| `aura` | 4 | PASS | 0.353 | 1.411 | 27.72× | 0.208 | 1.20 | 0.009 | 27.48 | 0.0064 | — | 179 / 106 |

#### Scenario 6: `extra_cme_okx_cols`

**Rows:** 250,000 · **Cols:** 10 (`orders: int64`, `flags: uint32`, nullable `venue_tag: string`) · **Uncompressed Arrow IPC:** 16.46 MB (65.85 B/row) · **1% time slice:** 2,498 rows

| Codec | Workers | Status | Size (MB) | B/row | Ratio vs IPC | Pack (s) | Pack (M/s) | Unpack (s) | Unpack (M/s) | 1% Slice (s) | Sym / BBO Seek (s) | Peak RSS P/U (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lobz` | 1 | PASS | 0.697 | 2.787 | 23.63× | 0.055 | 4.56 | 0.030 | 8.42 | 0.0304 | — | 65 / 44 |
| `lobz` | 4 | PASS | 0.697 | 2.787 | 23.63× | 0.055 | 4.55 | 0.031 | 8.07 | 0.0286 | — | 67 / 43 |
| `lobz_fast` | 1 | PASS | 0.697 | 2.787 | 23.62× | 0.049 | 5.14 | 0.033 | 7.47 | 0.0325 | — | 61 / 42 |
| `lobz_fast` | 4 | PASS | 0.697 | 2.787 | 23.62× | 0.049 | 5.15 | 0.029 | 8.48 | 0.0283 | — | 63 / 42 |
| `lobz_seed` | 1 | PASS | 0.697 | 2.787 | 23.63× | 0.063 | 3.94 | 0.029 | 8.51 | 0.0278 | — | 72 / 42 |
| `lobz_seed` | 4 | PASS | 0.697 | 2.787 | 23.63× | 0.062 | 4.02 | 0.028 | 8.86 | 0.0266 | — | 62 / 42 |
| `lobz_py` | 1 | PASS | 0.697 | 2.787 | 23.63× | 0.044 | 5.71 | 0.021 | 11.70 | 0.0209 | — | 127 / 106 |
| `lobz_py` | 4 | PASS | 0.697 | 2.787 | 23.63× | 0.040 | 6.22 | 0.020 | 12.24 | 0.0209 | — | 127 / 106 |
| `parquet_zstd3` | 1 | PASS | 2.042 | 8.168 | 8.06× | 0.041 | 6.13 | 0.174 | 1.44 | 0.1800 | — | 131 / 154 |
| `parquet_zstd3` | 4 | PASS | 2.042 | 8.168 | 8.06× | 0.049 | 5.10 | 0.229 | 1.09 | 0.2222 | — | 133 / 154 |
| `parquet_zstd12` | 1 | PASS | 2.000 | 7.998 | 8.23× | 0.290 | 0.86 | 0.324 | 0.77 | 0.2712 | — | 159 / 155 |
| `parquet_zstd12` | 4 | PASS | 2.000 | 7.998 | 8.23× | 0.206 | 1.21 | 0.197 | 1.27 | 0.2067 | — | 157 / 154 |
| `aura` | 1 | PASS | 0.707 | 2.827 | 23.29× | 0.209 | 1.20 | 0.013 | 19.73 | 0.0083 | — | 212 / 119 |
| `aura` | 4 | PASS | 0.707 | 2.827 | 23.29× | 0.237 | 1.06 | 0.012 | 20.92 | 0.0090 | — | 212 / 119 |

#### Scenario 7: `seeded_book_seek_1pct`

**Rows:** 500,000 · **Cols:** 8 · **Uncompressed Arrow IPC:** 27.56 MB (55.13 B/row) · **1% time slice:** 4,909 rows · **Scenario `part_rows`:** 31,250 (16 parts)

| Codec | Workers | Status | Size (MB) | B/row | Ratio vs IPC | Pack (s) | Pack (M/s) | Unpack (s) | Unpack (M/s) | 1% Slice (s) | Sym / BBO Seek (s) | Peak RSS P/U (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lobz` | 1 | PASS | 0.967 | 1.934 | 28.51× | 0.188 | 2.66 | 0.082 | 6.13 | 0.0166 | — | 54 / 19 |
| `lobz` | 4 | PASS | 0.967 | 1.934 | 28.51× | 0.087 | 5.76 | 0.039 | 12.95 | 0.0170 | — | 89 / 33 |
| `lobz_fast` | 1 | PASS | 0.970 | 1.941 | 28.41× | 0.180 | 2.78 | 0.082 | 6.13 | 0.0165 | — | 52 / 19 |
| `lobz_fast` | 4 | PASS | 0.970 | 1.941 | 28.41× | 0.085 | 5.92 | 0.037 | 13.50 | 0.0157 | — | 82 / 32 |
| `lobz_seed` | 1 | PASS | 1.004 | 2.009 | 27.44× | 0.256 | 1.95 | 0.083 | 6.00 | 0.0165 | 0.0182 BBO (ok) | 54 / 19 |
| `lobz_seed` | 4 | PASS | 1.004 | 2.009 | 27.44× | 0.124 | 4.02 | 0.038 | 13.05 | 0.0154 | 0.0195 BBO (ok) | 87 / 36 |
| `lobz_py` *(seeded)*¹ | 1 | PASS | 1.004 | 2.009 | 27.44× | 0.193 | 2.60 | 0.056 | 8.92 | 0.0043 | **0.0050 BBO (ok)** | 121 / 106 |
| `lobz_py` *(seeded)*¹ | 4 | PASS | 1.004 | 2.009 | 27.44× | **0.058** | **8.56** | **0.017** | **29.41** | **0.0038** | **0.0057 BBO (ok)** | 169 / 109 |
| `parquet_zstd3` | 1 | PASS | 4.900 | 9.800 | 5.63× | 0.138 | 3.62 | 0.366 | 1.37 | 0.3292 | — | 112 / 163 |
| `parquet_zstd3` | 4 | PASS | 4.900 | 9.800 | 5.63× | 0.087 | 5.74 | 0.204 | 2.45 | 0.1940 | — | 112 / 168 |
| `parquet_zstd12` | 1 | PASS | 4.803 | 9.606 | 5.74× | 0.728 | 0.69 | 0.247 | 2.03 | 0.2039 | — | 119 / 162 |
| `parquet_zstd12` | 4 | PASS | 4.803 | 9.606 | 5.74× | 1.066 | 0.47 | 0.340 | 1.47 | 0.3334 | — | 121 / 168 |
| `aura` (`1.1.0`)¹ | 1 | PASS | 0.926 | 1.852 | 29.76× | 0.450 | 1.11 | 0.034 | 14.92 | 0.0150 | 0.0101 BBO (ok) | 241 / 127 |
| `aura` (`1.1.0`)¹ | 4 | PASS | 0.926 | 1.852 | 29.76× | 0.576 | 0.87 | 0.048 | 10.32 | 0.0142 | 0.0083 BBO (ok) | 239 / 139 |

*¹ Both `lobz_py` (`lobz.bbo(...)` -> in-memory Arrow Table) and `aura` (`aura.read(..., depth=1, start=..., end=...)` -> in-memory NumPy arrays) time pure in-memory mid-stream BBO reconstruction; `lobz_seed` CLI (`lobz bbo`) additionally includes process startup and Arrow IPC output serialization. `lobz_seed` and `lobz_py` also passed exact `seed_seek` resting-book verification against the full-prefix reference book.*

---

## Part 3 — Environment, Competitor Detection & Caveats

### 3.1 Detected Environment

| Tool / Codec | Available | Version | Notes |
|---|---:|---|---|
| `lobz` | yes | `lobz 1.0.0` | Release CLI binary (`cargo build --release --bin lobz`) |
| `lobz_py` | yes | `1.0.0` | Zero-copy Arrow PyCapsule bindings |
| `pyarrow` | yes | `27.0.0` | Arrow IPC + Parquet Zstd-3 / Zstd-12 |
| `numpy` | yes | `2.6.0` | Bit-exact IEEE-754 verification |
| `polars` | yes | `2.2.0` | Ready |
| `duckdb` | yes | `2.0.1` | Ready |
| `aura` | yes | `1.1.0` | Python API (`aura.write_book` / `aura.read`) |
| `vortex` | no | — | Python package `vortex` not installed in local venv |
| `tparquet` | no | — | Python package `tparquet` not installed in local venv |
| `pcodec` | no | — | Neither `pco-bench` binary nor Python `pcodec` installed in local venv |
| `bookpack` | no | — | Python package `bookpack` not installed in local venv |

### 3.2 Caveats & Reproduction

1. **Single-host timings:** All latency and throughput measurements were collected on a single Apple M5 Pro arm64 workstation (warm OS page cache, median of 3 subprocess-isolated rounds after 1 warmup). Relative speedups can vary on x86_64 servers, cold NVMe/object storage, or memory-constrained containers.
2. **Optional competitors not installed locally:** `vortex`, `tparquet`, `pcodec`, and `bookpack` were not installed in this Python `3.15.3` environment and were cleanly skipped by `run_bench.py`. Prior reference measurements on the identical 3 public feeds (`Pcodec` raw `f64` & scaled `i64`, `Parquet + Zstd-19`, and 5-column `Bookpack` `bk1`/`f3`) are documented separately in the root [`README.md`](../README.md#benchmarks).
3. **File-to-file CLI vs in-memory PyCapsule:** `lobz`, `lobz_fast`, `lobz_seed`, `lobz_single`, `parquet_zstd3`, `parquet_zstd12`, and `aura` pack/unpack/slice timings include full file-to-file Arrow IPC I/O. `lobz_py` intentionally times zero-copy in-memory `Arrow Table <-> .lobz` via the Arrow PyCapsule Interface (eliminating intermediate IPC serialization). On `seeded_book_seek_1pct` BBO seek, both `lobz_py` and `aura` time in-memory extraction (`5.0–5.7 ms` vs `8.3–10.1 ms`).
4. **Reproducing locally:** Follow [`bench/README.md`](README.md) to run either the zero-download 7-scenario stress suite (`python bench/run_bench.py --synthetic --workers 1,4 --rounds 3`) or the public exchange feeds (`python bench/run_bench.py --inputs ... --workers 1,4 --part-rows 524288 --rounds 3`).
