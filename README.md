# lobz

**Lossless compression codec and seekable archive format for Level-2 (L2) limit order-book update streams.**

**Wire format v1.0 is frozen** ([SPEC.md](https://github.com/Dankosik/lobz/blob/main/SPEC.md)) — see [CHANGELOG.md](https://github.com/Dankosik/lobz/blob/main/CHANGELOG.md) for the `1.0.0` release summary and [SECURITY.md](https://github.com/Dankosik/lobz/blob/main/SECURITY.md) for fail-closed decoder guarantees.

`lobz` is a dedicated, memory-safe (`#![forbid(unsafe_code)]`), zero-copy **Level-2 (L2) order-book codec and seekable archive format** — engineered specifically for single-instrument and multi-symbol L2 delta feeds and periodic Top-N snapshots, seeded random-access resting-book and live BBO replay, outlier-safe wide and negative price grids, arbitrary typed and nullable side columns, and crash-safe prefix recovery (`salvage`). It is **not** a general-purpose replacement for Parquet or Aura across trades, OHLCV bars, options chains, or L3/MBO order-by-order feeds.

`lobz` models the live state of an order book — active price levels, best-price anchors, per-level quantity history, short-lived order cancellations, and recent lot sizes — then entropy-codes the residuals with a self-contained, deterministic 12-bit rANS coder and Pcodec metadata lanes.

> **Wire format versions.** The default two-pass `Optimal` encoder writes
> history-aware **v2** `LOBC` blocks and `LOBP` parts (`22,752` contexts,
> level-history reversals & absolute returns, `0xd1` decimal tails, and v2
> metadata modes). For single-pass encoding or older v1 readers (`cfd1f4a`),
> use `EncodeMode::Fast`, `lobz pack --fast`, or Python `fast=True` to write
> **v1** blocks/parts. Readers accept **both** v1 and v2 transparently, and the
> seekable `LOBZ` container stays at **v1** in both modes. See
> [SPEC.md](https://github.com/Dankosik/lobz/blob/main/SPEC.md).

- **~3.3× smaller than Parquet + Zstd-12** and **~1.6× smaller than Pcodec** (and **13.0% smaller than Aura 1.1.0**) on real multi-million-row exchange L2 feeds (pre-merge v1 `Optimal` baseline; history-aware v2 compresses further) — bit-exact down to IEEE-754 `f64` bit patterns, exact signed integer ticks (`TicksBookSlice`), Arrow `Int64`/`UInt64`/`Decimal128` (`0..=18` decimals), and `Utf8View`/`LargeUtf8` columns.
- **Universal L2 coverage:** automatically detects periodic Top-N snapshots (`BODY_FLAG_SNAPSHOT_DIFF`, up to **522×** on synthetic Top-20 and **2.1×–4.0× smaller than Parquet** on real exchange snapshots), handles **negative calendar-spread prices and wide outlier spans `> 2^20` ticks** via automatic sorted price tables (`BODY_FLAG_PRICE_TABLE`), preserves **arbitrary typed & nullable side columns** (`PART_FLAG_SIDE_COLUMNS` — CME `orders`, `flags`, `Decimal128`, `Float32/64`, strings, binary) and nullable optional core columns (`cts`/`u`/`seq`/`is_snapshot`), and packs multi-symbol / multi-exchange tables into seekable `LOBP`/`LOBZ` archives.
- **O(1) mid-file resting book & BBO seeking (`--seed`):** embeds compact per-part resting L2 book seeds (`BODY_FLAG_BOOK_SEED` / `CONTAINER_FLAG_SEEDED`) at only **+0.11% (+33 KB across 15.8M rows)** overhead for instant mid-stream `seed` and exact live `bbo` replay (`5.0 ms` in-memory 1% BBO seek via `lobz_py`).
- **Fast parallel packing, low RSS & crash-safe recovery:** packs 15.8M rows in **1.38 s** (`1.08 s` `--fast`, **0.85 s** zero-copy `lobz_py` at 4t) with **187 / 114 MiB** 1t CLI peak RSS, supports O(1) `LOBX` time & symbol slicing and metadata-only `decode_meta` / `lobz meta` scans, and recovers intact prefixes of truncated or partially corrupted `.lobz` files via `salvage`.
- **Zero `unsafe` code (`#![forbid(unsafe_code)]`)** in the Rust crate (PyCapsule C-FFI is isolated to [`python/`](https://github.com/Dankosik/lobz/blob/main/python/README.md)), minimal permissive core dependencies (`pco`, `crc32fast`, `fearless_simd`, `strength_reduce` with `--no-default-features`), and dual-licensed under `MIT OR Apache-2.0`.

---

## Installation

### Rust (`crates.io`)

```sh
# Full crate (Arrow container API + CLI support)
cargo add lobz

# CLI binary
cargo install lobz
```

Or for the Arrow-free core codec (`--no-default-features`, zero Arrow dependency):

```toml
[dependencies]
lobz = { version = "1.0", default-features = false }
```

### Python (Polars / PyArrow / DuckDB)

```sh
pip install lobz
```

Or build from source (requires Rust `1.101+` and `maturin`): `maturin develop --release` — see [`python/README.md`](https://github.com/Dankosik/lobz/blob/main/python/README.md).

---

## Benchmarks

> **Measurement baseline:** The tables below and [`bench/RESULTS.md`](https://github.com/Dankosik/lobz/blob/main/bench/RESULTS.md) were measured on pre-merge commit `190e3ed` (v1 `Optimal` baseline, before merging upstream `81cc29d`'s history-aware v2 compression for `Optimal`).

Measured on **Apple M5 Pro** (`macOS-26.6-arm64`, 15 logical cores, 48 GiB RAM, Rust `1.101.0`, Python `3.15.3`, PyArrow `27.0.0`, Polars `2.2.0`, DuckDB `2.0.1`, Aura `1.1.0`) using [`bench/run_bench.py`](https://github.com/Dankosik/lobz/blob/main/bench/README.md). Every codec passed strict pre-timing bit-exact roundtrip verification (schema, row order, exact IEEE-754 `f64` bit patterns, null bitmaps, 1% time slices, and reference BBO checks).

Full per-dataset tables, all 7 synthetic stress scenarios, RSS breakdowns, and caveats are published in **[`bench/RESULTS.md`](https://github.com/Dankosik/lobz/blob/main/bench/RESULTS.md)**; exact download scripts and SHA-256 checksums live in **[`bench/README.md`](https://github.com/Dankosik/lobz/blob/main/bench/README.md)**.

### 1. Real exchange L2 feeds (15,796,740 rows, 835.67 MB Arrow IPC)

Aggregated across three public single-instrument feeds (`524,288` rows/part, sums of 3-round per-table medians; RSS is max child peak across the three tables):

- **Bybit `LTCUSDT` `ob500`**: `5,853,409` rows, 8 cols (`ts`, `cts`, `u`, `seq`, `is_snapshot`, `side`, `price`, `qty`)
- **Binance `AVAX-USDT`** (Crypto Lake): `3,943,331` rows, 6 cols (`timestamp`, `receipt_timestamp`, `sequence_number`, `side_is_bid`, `price`, `size`)
- **Bybit `BTCUSDT`** (Tardis): `6,000,000` rows, 8 cols (`exchange`, `symbol`, `timestamp`, `local_timestamp`, `is_snapshot`, `side`, `price`, `amount`)

| Codec / mode | Total size | B/row | Ratio | Pack (1t / 4t) | Unpack (1t / 4t) | 1% Slice (1t / 4t) | Peak RSS P/U (1t) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arrow IPC (uncompressed) | 835.67 MB | 52.90 | 1.00× | — | — | — | — |
| Parquet + Zstd-3 (`524k`) | 101.05 MB | 6.40 | 8.27× | 2.66 s / 2.64 s | 1.47 s / 1.39 s | 0.82 s / 0.73 s | 443 / 519 MiB |
| Parquet + Zstd-12 (`524k`) | 99.01 MB | 6.27 | 8.44× | 8.59 s / 6.05 s | 1.89 s / 1.69 s | 0.75 s / 0.82 s | 457 / 520 MiB |
| Parquet + Zstd-19 *(prior ref., 1t)*¹ | 92.92 MB | 5.88 | 8.99× | 73.35 s / — | 1.67 s / — | — | 876 / 575 MiB |
| Pcodec raw `f64` *(prior ref., 1t)*¹ | 51.26 MB | 3.25 | 16.30× | 1.96 s / — | 0.50 s / — | — | 788 / 65 MiB |
| Pcodec scaled `i64` *(prior ref., 1t)*¹ | 48.48 MB | 3.07 | 17.24× | 1.81 s / — | **0.43 s** / — | — | 783 / 64 MiB |
| Aura 1.1.0 | 34.23 MB | 2.17 | 24.41× | 3.54 s / 4.31 s | 1.01 s / 0.60 s | **0.04 s / 0.03 s** | 1,065 / 522 MiB |
| **lobz (`524k`)** | **29.78 MB** | **1.89** | **28.06×** | 4.22 s / 1.38 s | 1.97 s / 0.77 s | 0.20 s / 0.24 s | **187 / 114 MiB** |
| **lobz (`524k --fast`)** | 30.07 MB | 1.90 | 27.79× | 2.71 s / 1.08 s | 1.73 s / 0.65 s | 0.21 s / 0.21 s | **185 / 113 MiB** |
| **lobz (`524k --seed`)** | **29.82 MB** | **1.89** | **28.03×** | 3.65 s / 1.28 s | 1.35 s / **0.52 s** | 0.16 s / 0.17 s | **185 / 112 MiB** |
| **lobz (`--single`, 1t)** | **29.31 MB** | **1.86** | **28.51×** | 3.53 s / — | 1.74 s / — | 1.41 s / — | 911 / 624 MiB |
| **lobz (`lobz_py` PyCapsule)**² | **29.78 MB** | **1.89** | **28.06×** | **2.50 s / 0.85 s** | 1.22 s / 0.53 s | 0.12 s / 0.12 s | 536 / 454 MiB |

*¹ `Parquet + Zstd-19` and `Pcodec` rows are reference measurements from the prior identical-dataset benchmark on the same Apple M5 Pro (`e10c782`, exact same three Arrow IPC inputs); `pcodec` was not installed in the `3.15.3` venv used for the `1.0.0` run. All `lobz 1.0.0`, `Aura 1.1.0`, and `Parquet + Zstd-3/12` rows were measured freshly via `bench/run_bench.py --inputs`; exact 3-decimal totals (`29.783`, `29.816` [+33 KB / +0.11%], `29.314`, `34.232`, `101.048`, `99.006 MB`) and per-feed breakdowns are in [`bench/RESULTS.md`](https://github.com/Dankosik/lobz/blob/main/bench/RESULTS.md).*
*² `lobz_py` measures zero-copy in-memory Arrow PyCapsule `Table <-> .lobz` without intermediate IPC file serialization; all other rows time full file-to-file `Arrow IPC <-> archive` roundtrips.*

**Why `lobz` beats scaled Pcodec by ~39%:** even after scaling floats to integer ticks/lots, column-wise Pcodec spends **35.83 MB (74% of its entire file)** on `price` and `qty` alone because it does not track active book levels or level histories. `lobz` stores the entire 6–8-column table in **29.31–29.78 MB** (or **29.82 MB** with per-part resting book seeds).

### 2. Extra side columns (`book_main`, 1.65M rows) & 7-scenario stress suite

Measured with `lobz 1.0.0`, `Aura 1.1.0`, and `Parquet + Zstd-3/12` via `bench/run_bench.py` (full tables in [`bench/RESULTS.md`](https://github.com/Dankosik/lobz/blob/main/bench/RESULTS.md)):

| Workload | Rows (Cols) | Raw IPC | `lobz` (Ratio) | `lobz_seed` (Ratio) | `Aura 1.1.0` (Ratio) | `Parquet Zstd-12` | Key takeaway |
|---|---:|---:|---:|---:|---:|---:|---|
| **`book_main`** *(real, incl. `orders: Int64`)* | 1.65M (7) | 77.56 MB | 4.956 MB (15.65×) | 4.958 MB (15.64×) | **4.657 MB (16.66×)** | 10.601 MB (7.32×) | `lobz_py` 4t: pack **0.077 s** (`21.44 M/s`), unpack **0.035 s** (`46.53 M/s`) vs Aura `0.509 s` / `0.160 s` |
| `deep_deltas` | 250k (8) | 13.78 MB | 0.451 MB (30.59×) | 0.451 MB (30.59×) | **0.398 MB (34.66×)** | 1.760 MB (7.83×) | Aura smaller; `lobz_py` packs 5.6–7.0× faster |
| `topn_snapshots` | 250k (7) | 11.78 MB | **0.023 MB (522.19×)** | **0.023 MB (522.19×)** | 0.031 MB (383.91×) | 0.110 MB (106.88×) | Auto Snapshot-Diff: `lobz` **1.35× smaller than Aura**, **4.78× smaller than Parquet** |
| `multi_symbol_50` | 250k (7) | 13.89 MB | **0.176 MB (78.75×)** | **0.176 MB (78.75×)** | 0.219 MB (63.43×) | 0.660 MB (21.05×) | `lobz` **1.24× smaller**; symbol seek `lobz_py` **5.3 ms** (1t) vs Aura `7.3 ms` (1t) / `134.6 ms` (4t) |
| `wide_outlier_span` | 250k (6) | 9.78 MB | **0.369 MB (26.52×)** | **0.369 MB (26.52×)** | 0.380 MB (25.74×) | 1.151 MB (8.50×) | `BODY_FLAG_PRICE_TABLE` handles `~10^8` outlier span cleanly & faster |
| `negative_spreads` | 250k (6) | 9.78 MB | 0.486 MB (20.12×) | 0.486 MB (20.12×) | **0.353 MB (27.72×)** | 1.278 MB (7.66×) | Signed `-12.50..+8.75` calendar spread; Aura smaller, `lobz_py` packs 4.7–8.7× faster |
| `extra_cme_okx_cols` | 250k (10) | 16.46 MB | **0.697 MB (23.63×)** | **0.697 MB (23.63×)** | 0.707 MB (23.29×) | 2.000 MB (8.23×) | Typed + nullable `orders`/`flags`/`venue_tag`; `lobz` smaller & 4.8–5.9× faster pack |
| `seeded_book_seek_1pct` *(16 parts)* | 500k (8) | 27.56 MB | 0.967 MB (28.51×) | 1.004 MB (27.44×) | **0.926 MB (29.76×)** | 4.803 MB (5.74×) | **1% seeded BBO seek (`BBO (ok)`):** `lobz_py` **5.0 ms (1t) / 5.7 ms (4t)** vs Aura **10.1 ms / 8.3 ms** |

### 3. Specialized workflows (metadata skip, streaming replay, Python zero-copy)

From prior dedicated microbenchmarks on the identical 15.8M-row feeds (`e10c782`, Apple M5 Pro):

- **Metadata-only decode (`decode_meta` / `lobz meta`, skips vocabulary & rANS):** CLI on 15.8M rows (`3,105,005` frames) runs in **`0.099 s`** (1t) and **`0.050 s`** (4t); in-process `LOBZ` on 5.85M `LTCUSDT` runs **21.2×** faster at 1t (`18.6 ms` vs `394.0 ms`) and **17.2×** at 4t (`6.2 ms` vs `107.4 ms`).
- **Streaming integer-tick replay (`decode_events`):** zero output-column allocation and no per-row `f64` division — **`17.9M rows/s`** (`18.0M rows/s` with live `BookBbo`) on a real 524k `LOBC` slice and **`53.5M rows/s`** (4t) on the full 5.85M-row container.

### 4. Core 5-column L2 stream `[ts, side, price, size, u]` vs Bookpack *(prior reference)*

Because [Bookpack](https://github.com/ndidichenko/bookpack)'s specialized order-book codecs (`bk1` arithmetic coder and `f3` fast codec) activate specifically on 5-column non-negative single-book JSONL feeds, this reference table records the prior head-to-head (`e10c782`, same Apple M5 Pro) on the exact 5-column core of all three tables (`15,796,740` rows):

| Codec / mode | Total size | `LTC` / `AVAX` / `BTC`, MB | Pack (1t / 4t) | Read / Unpack (1t / 4t) |
|---|---:|---|---:|---:|
| Parquet + Zstd-12 (`524k`) | 87.99 MB | 28.74 / 24.58 / 34.66 | 8.40 s / — | 0.87 s / — |
| Pcodec scaled `i64` (`524k`) | 44.20 MB | 15.68 / 12.69 / 15.83 | 1.34 s / — | 0.62 s / — |
| Bookpack `fast` (`f3`)³ | 37.95 MB | 10.68 / 10.44 / 16.83 | 27.20 s / 21.15 s | **0.32 s / 0.12 s** *(in-mem)* |
| Bookpack `balanced` (`bk1`/auto)³ | 29.68 MB | **8.36** / 9.25 / 12.07 | 123.10 s / 64.44 s | 24.81 s / 11.20 s *(in-mem)* |
| **lobz (`524k`)** | **27.62 MB** | 9.08 / **8.37** / **10.17** | **2.16 s / 0.79 s** | 1.14 s / 0.56 s *(to IPC)* |
| **lobz (`--single`)** | **27.14 MB** | 8.95 / **8.16** / **10.02** | 2.27 s / — | 1.22 s / — *(to IPC)* |

*³ Bookpack `pack` reads gzipped JSONL and runs its first-reader check (`--verify-later` disables only the second reader); Bookpack read times measure in-memory `read_records(check=False)` without rebuilding JSON or writing Arrow IPC. On `LTC` (`bk1`), Bookpack is 7% smaller than `lobz --single` at ~54× slower pack / ~20× slower read; on `AVAX` (`bk1`), `lobz` is 10–12% smaller and tens of times faster; on `BTC` (no exchange `u`), Bookpack fell back from `bk1` to `xz`.*

### 5. Multi-exchange snapshot feeds & multi-symbol archives *(prior reference)*

Measured in the prior multi-exchange suite across 5 real BTC feeds totaling **230,852 rows** (`binance` spot `depth20@100ms`, `binance` USDM `depth20@100ms`, `deribit` `book.20.100ms`, `kraken` spot delta, `okx` swap delta), verifying exact `f64::to_bits()` roundtrip vs Parquet + Zstd-12:

| Workload | Parquet Zstd-12 | `lobz` | Savings vs Parquet |
|---|---:|---:|---:|
| 5 exchanges, single file per feed (sum) | 376,559 B | **130,269 B** | **−65.4% (2.89× smaller)** |
| — `binance` spot `depth20@100ms` (79,520 rows, auto Snapshot-Diff) | 41,245 B | **10,313 B** | **−75.0% (4.00× smaller)** |
| — `deribit` `book.20.100ms` (24,520 rows, auto Snapshot-Diff) | 17,854 B | **8,475 B** | **−52.5% (2.11× smaller)** |
| 5 exchanges, 13–16 short segments each (76 short parts) | 527,231 B | **210,128 B** | **−60.1% (2.51× smaller)** |
| All 5 exchanges combined in 1 interleaved multi-symbol archive | 415,618 B | **133,011 B** | **−68.0% (3.12× smaller)** |
| 50-symbol multi-coin archive (500k rows incl. 12-decimal meme coins, 10 parts) | 451,091 B | **171,819 B** | **−61.9% (2.63× smaller)** |

### Honest trade-offs

- **Where `lobz` shines:** dedicated single-instrument and multi-symbol L2 order-book archives (deltas and periodic Top-N snapshots), minimal disk footprint, fast ingestion/packing (3×–10× faster than Aura, 4×–7× faster than Parquet Zstd-12 at 4t), low streaming CLI RAM, zero-`unsafe` fail-closed decoding, crash-safe `salvage`, O(1) mid-file resting book & BBO seeks (`--seed`), metadata-only scans (`decode_meta`), zero-allocation tick replay (`decode_events`), and zero-copy Polars/PyArrow/DuckDB Arrow PyCapsule interop.
- **Where another format is a better fit:**
  - **Aura:** better when you want one unified archive ecosystem across trades, OHLCV bars, and L2 with native DuckDB/DataFusion SQL integration, or when single-threaded raw unpack / unseeded 1% raw-event slicing dominates (Aura was also 6.0% smaller on `book_main` and smaller on synthetic `deep_deltas`/`negative_spreads`/`seeded_book_seek_1pct`, though slower to pack and larger on the 15.8M-row real crypto feeds, `topn_snapshots`, and `multi_symbol_50`).
  - **Pcodec / `tparquet`:** better when maximum single-threaded full-table decode throughput (`0.43 s` vs `1.25–1.97 s` 1t), Parquet column projection pushdown, or strict Parquet file compatibility outweighs ~1.6×–3.3× larger L2 archives.
  - **Parquet / Vortex:** better for general-purpose data lakes, arbitrary analytical schemas, and universal SQL query-engine interoperability across non-L2 datasets.
  - **Bookpack:** better if you must preserve **byte-exact raw exchange JSONL text** (field ordering, whitespace, numeric string formatting).
  - **L3 / MBO feeds (`itchpress` / Databento DBN):** `lobz` targets **Level-2 (aggregated price-level)** books with exact base-10 decimal prices/quantities (`0..=18` decimals, `|ticks| < 10^18`, up to `2^20` distinct price levels per book per part); order-by-order L3/MBO feeds are better served by L3-native formats.

---

## Try It Yourself in 5 Seconds

Zero market-data downloads required:

```sh
# Arrow-free Rust core synthetic benchmark
cargo run --release --no-default-features --example bench_synthetic

# Full 7-scenario reproducible Python benchmark suite (requires pyarrow + numpy)
python bench/run_bench.py --synthetic --rows 100000 --rounds 1
```

---

## CLI Usage

```sh
# Compress an Arrow IPC table into a seekable LOBZ container (524k rows/part, 4 workers)
lobz pack --workers 4 --rows 524288 book.ipc book.lobz

# Fast single-pass packing (v1 parts in a LOBZ v1 container)
lobz pack --fast --workers 4 --rows 524288 book.ipc book.lobz

# Embed per-part starting resting book seeds (+~0.11% size) for O(1) mid-file BBO replay
lobz pack --seed --workers 4 --rows 524288 book.ipc book.lobz

# Pack as a single standalone LOBP part for maximum compression
lobz pack --single --rows 10000000 --max-bytes 536870912 book.ipc book.lobp

# Inspect schema, row counts, timestamp bounds, symbols, seeded flag, and part index in O(1)
lobz info book.lobz

# Seek in O(1) to the embedded resting book seed at a timestamp / symbol
lobz seed --from-ts 1748750000000 --symbol BTCUSDT book.lobz

# Replay live top-of-book BBO for a mid-file time window (initialized from embedded seeds)
lobz bbo --workers 4 --from-ts 1748750000000 --to-ts 1748750600000 --symbol BTCUSDT -o bbo.ipc book.lobz

# Decode only frame metadata (timestamps, snapshots, bid/ask counts) without rANS decoding
lobz meta --workers 4 --from-ts 1748750000000 --to-ts 1748750600000 -o frames.ipc book.lobz

# Verify container CRC32, LOBX footer index, per-part CRC32, and lossless decoding
lobz verify --workers 4 book.lobz

# Crash-safe prefix recovery for truncated or partially corrupted LOBZ containers
lobz salvage --workers 4 truncated.lobz recovered.lobz

# Restore the full table or an inclusive timestamp / symbol slice (O(1) LOBX part skipping)
lobz unpack --workers 4 book.lobz restored.ipc
lobz unpack --workers 4 --symbol BTCUSDT --from-ts 1748750000000 --to-ts 1748750600000 book.lobz slice.ipc
```

---

## Rust Library Usage

### Core API (`default-features = false`, zero Arrow dependency)

Supports exact `f64` (`BookSlice`) and zero-float signed `i64` ticks (`TicksBookSlice`), negative prices and wide spans `> 2^20` (`BODY_FLAG_PRICE_TABLE`), embedded resting book seeds (`BODY_FLAG_BOOK_SEED`), streaming replay, and metadata-only decoding:

```rust
use lobz::core::{
    BookSeedLevel, BookSeedSlice, BookSlice, EncodeMode, MAX_SEED_LEVELS, Scratch, TicksBookSlice,
    decode_book, decode_book_seed, decode_events_with_seed, decode_meta, encode_book_seeded,
    encode_ticks_seeded,
};

let mut scratch = Scratch::default();

// Starting resting book state (sorted strictly ascending by price_ticks)
let seed_bids = [BookSeedLevel { price_ticks: -125, qty_lots: 100 }];
let seed_asks = [BookSeedLevel { price_ticks: 10_000_000, qty_lots: 250 }];
let seed = BookSeedSlice {
    p_scale: 2,
    q_scale: 2,
    continues_snapshot: false,
    bids: &seed_bids,
    asks: &seed_asks,
};

// Signed negative calendar-spread & wide-span (> 2^20) prices via exact i64 ticks:
let ts = [1_748_736_000_000i64; 2];
let is_bid = [true, false];
let price_ticks = [-125i64, 10_000_000]; // -1.25 and +100,000.00 (auto BODY_FLAG_PRICE_TABLE)
let qty_lots = [150u64, 200];
let ticks = TicksBookSlice {
    ts: &ts,
    cts: None,
    u: None,
    seq: None,
    is_snapshot: None,
    is_bid: &is_bid,
    p_scale: 2,
    q_scale: 2,
    price_ticks: &price_ticks,
    qty_lots: &qty_lots,
};

// Default 2-pass Optimal writes LOBC v2; Fast writes single-pass LOBC v1.
let bytes = encode_ticks_seeded(&ticks, Some(&seed), EncodeMode::Optimal, &mut scratch)?;

// Or encode f64 slices with optional resting seed (LOBC v1 via EncodeMode::Fast):
let price = [-1.25, 100_000.0];
let qty = [1.5, 2.0];
let f64_bytes = encode_book_seeded(
    &BookSlice {
        ts: &ts, cts: None, u: None, seq: None, is_snapshot: None,
        is_bid: &is_bid, price: &price, qty: &qty,
    },
    Some(&seed),
    EncodeMode::Fast,
    &mut scratch,
)?;

// O(1) seed-only decode (skips vocabulary and rANS streams):
let decoded_seed = decode_book_seed(&bytes, 1024, MAX_SEED_LEVELS)?;
assert!(decoded_seed.is_some());

// Streaming replay delivering the resting seed first, then each update + live BBO:
let header = decode_events_with_seed(
    &f64_bytes,
    1024,
    &mut scratch,
    |_maybe_seed| Ok(()),
    |ev, bbo| {
        let _spread = bbo.spread_ticks();
        let _px = ev.price_f64();
        Ok(())
    },
)?;
assert!(header.has_seed && header.has_price_table);

let restored = decode_book(&bytes, 1024)?;
assert_eq!(restored.price, price);
let meta = decode_meta(&bytes, 1024)?;
assert_eq!(meta.frames.len(), 1);
```

### Arrow Table & Seekable Container API (`feature = "arrow"`, default)

```rust
use lobz::{BookState, Format, Options};
use std::io::Cursor;

let options = Options {
    workers: 4,
    rows: 524_288,
    ..Options::default()
}
.with_seed(true);

let mut archive = Vec::new();
let parts = options.encode(batches.into_iter().map(Ok), &mut archive, Format::Blocked)?;

// O(1) footer inspection without decoding any part payloads
let info = options.inspect(Cursor::new(&archive))?;
println!("{} rows across {} parts (seeded={})", info.total_rows, info.parts.len(), info.seeded);

// O(1) mid-file seed extraction (skips side columns, dictionary, and rANS)
let part_seed = options.decode_seed_filtered(Cursor::new(&archive), Some(t0), Some("BTCUSDT"))?;

// Mid-file live BBO replay initialized automatically from embedded part seeds
options.decode_events_with_bbo_filtered(
    Cursor::new(&archive),
    Some(t0),
    Some(t1),
    Some("BTCUSDT"),
    |ev, bbo| {
        let _mid = (bbo.best_bid_f64(ev.p_scale), bbo.best_ask_f64(ev.p_scale));
        Ok(())
    },
)?;

// Or access the full live resting BookState (exact 10^-18 fixed-point levels)
options.decode_events_with_book_filtered(
    Cursor::new(&archive),
    Some(t0),
    Some(t1),
    Some("BTCUSDT"),
    |_ev, book: &BookState| {
        let _depth = (book.bids_len(), book.asks_len());
        Ok(())
    },
)?;

// Crash-safe prefix recovery of a truncated or partially corrupted LOBZ container
let mut recovered = Vec::new();
let report = options.salvage(Cursor::new(&truncated_bytes), &mut recovered)?;
println!("recovered {} parts ({} rows)", report.recovered_parts, report.recovered_rows);
```

---

## Python Usage (Polars / PyArrow / DuckDB)

Zero-copy Python bindings ([`python/README.md`](https://github.com/Dankosik/lobz/blob/main/python/README.md)) implement the standard **Arrow PyCapsule Interface** (`__arrow_c_schema__` and `__arrow_c_stream__`) so Polars, PyArrow, and DuckDB read and write `.lobz` / `.lobp` archives directly without intermediate Arrow IPC files:

```python
import duckdb
import lobz
import polars as pl
import pyarrow as pa

# Pack any __arrow_c_stream__ object (Polars, PyArrow, DuckDB); seed=True embeds per-part seeds
parts = lobz.pack(pl.read_ipc("book.ipc"), "book.lobz", rows=524_288, workers=4, seed=True)

# O(1) metadata inspection and full checksum/decode verification
meta = lobz.info("book.lobz")
lobz.verify("book.lobz", workers=4)

# O(1) mid-file resting book seed and live BBO replay (with exact resting levels)
seed = lobz.seed("book.lobz", from_ts=meta["min_ts"] + 60_000, symbol="BTCUSDT")
bbo_df = pl.DataFrame(
    lobz.bbo("book.lobz", from_ts=meta["min_ts"] + 60_000, to_ts=meta["min_ts"] + 120_000, symbol="BTCUSDT", workers=4)
)

# Crash-safe prefix recovery for truncated or partially corrupted LOBZ containers
report = lobz.salvage("truncated.lobz", "recovered.lobz")

# Zero-copy streaming into Polars, PyArrow, or DuckDB (with optional LOBX time/symbol filter)
df = pl.DataFrame(lobz.scan("book.lobz", workers=4))
slice_df = pl.DataFrame(
    lobz.scan("book.lobz", symbol="BTCUSDT", from_ts=meta["min_ts"], to_ts=meta["min_ts"] + 60_000)
)
table = pa.RecordBatchReader.from_stream(lobz.scan("book.lobz")).read_all()
stream = lobz.scan("book.lobz")
counts = duckdb.sql("SELECT side, count(*) FROM stream GROUP BY side").fetchall()
```

---

## How lobz Works

```
Arrow RecordBatch / BookSlice / TicksBookSlice
  │
  ├──► Typed & nullable side columns + optional-core null bitmaps (PART_FLAG_SIDE_COLUMNS)
  │       └─► Constant / Raw / Pcodec / Dictionary / RLE-Bitmap payloads
  │
  ├──► Frame grouper (ts, cts, u, seq, snap, bid_count, ask_count)
  │       └─► Adaptive Pcodec/varint metadata lanes (GCD time units, tick+phase / PLL clocks,
  │           Hawkes/Markov side counts, dt-bucketed lag diffs, linear & count-residual seq)
  │
  └──► Exact 0..=18 decimal scaling + affine GCD grid or sorted price table (BODY_FLAG_PRICE_TABLE)
          ├─► Optional per-part resting L2 book seed (BODY_FLAG_BOOK_SEED / CONTAINER_FLAG_SEEDED)
          └─► Stateful L2 predictor (per side, auto BODY_FLAG_SNAPSHOT_DIFF for Top-N snapshots):
                • Active-level 3-tier bitmap (active & inactive rank/select + best/edge offsets)
                • Per-level state (last, older, 12 changes of quantity — reversals & v2 returns)
                • 4,096-entry recent-lot ring + equal-code-length bucket-sorted vocabulary
                └─► 2-pass cost-minimizing encoder (v2) or 1-pass --fast (v1)
                      └─► 22,752 contexts (17,376 in v1) → MDL clustering + zero-bit constants
                            └─► 3-stream 4-way sparse alias-table 12-bit rANS + split literal/decimal bit tape
                                  └─► Self-contained CRC32 LOBP parts + LOBX time/symbol index (salvageable)
```

For the frozen bit-level wire format (LOBZ v1 + LOBP/LOBC v1 & v2) and conformance vectors, see [SPEC.md](https://github.com/Dankosik/lobz/blob/main/SPEC.md).

---

## Testing, Fuzzing, and Verification

```sh
cargo fmt --all -- --check
CARGO_BUILD_WARNINGS=deny cargo clippy --all-targets --all-features
CARGO_BUILD_WARNINGS=deny cargo clippy --all-targets --no-default-features
cargo test --no-default-features
cargo test --all-features
cargo test --doc --all-features
```

Twelve golden wire-conformance fixtures (covering both v1 `Fast` and v2 `Optimal` layouts) live in `tests/fixtures/` (`tests/conformance.rs`), and `libFuzzer` targets (`decode_core` and `decode_container`) live under `fuzz/`. See [SECURITY.md](https://github.com/Dankosik/lobz/blob/main/SECURITY.md) for decoder safety bounds.

---

## License

Dual-licensed under either:

- MIT License ([LICENSE-MIT](https://github.com/Dankosik/lobz/blob/main/LICENSE-MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/Dankosik/lobz/blob/main/LICENSE-APACHE))

at your option.
