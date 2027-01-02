# lobz

**Lossless compression codec and seekable archive format for Level-2 (L2) limit order-book update streams.**

`lobz` models the live state of an order book — active price levels, best-price anchors, per-level quantity history, short-lived order cancellations, and recent lot sizes — then entropy-codes the residuals with a self-contained, deterministic 12-bit rANS coder and Pcodec metadata lanes.

> **Choosing a format.** The default two-pass `Optimal` encoder writes `LOBC`
> blocks and `LOBP` parts in v2. For readers that require the v1 layout at
> `cfd1f4a`, use `EncodeMode::Fast`, `lobz pack --fast` or Python `fast=True`.
> This reader supports both versions. The seekable `LOBZ` container stays
> at v1 in both modes. See [the format specification](SPEC.md).

The size and speed figures below were measured on earlier builds.

- **~3.4× smaller than Parquet + Zstd-12** and **~1.6× smaller than Pcodec** on real multi-million-row exchange L2 feeds — bit-exact down to IEEE-754 `f64` bit patterns, plus exact integer ticks (`TicksBookSlice`), Arrow `Int64`/`UInt64`/`Decimal128` (`0..=18` decimals), and `Utf8View`/`LargeUtf8` columns.
- **Universal L2 coverage (delta feeds, periodic top-N snapshots, short segments & multi-symbol archives):** automatically detects periodic Top-N snapshot feeds (e.g. Binance `depth20@100ms`, Deribit `book.20.100ms`) and applies reversible snapshot-diff encoding (**2.1×–4.0× smaller than Parquet**), keeps short segments compact via per-family default rANS clusters and compact varint/Pcodec sub-tables, and packs multi-symbol / multi-exchange tables into seekable `LOBP`/`LOBZ` archives with per-book price grids and independent snapshot-diff/delta selection.
- **Fast multi-threaded I/O and low memory:** **~0.65 s** (`Optimal`) or **~0.55 s** (`--fast`, 29.0M rows/s) to pack and **~0.41–0.42 s** to unpack 15.8M rows (836 MB Arrow IPC → 29.8 MB) on 4 threads; low streaming RAM (~105–168 MiB peak RSS at 1t).
- **O(1) inspection, indexed time & symbol slices, and metadata-only scans:** `LOBZ` containers append a `LOBX` per-part `[min_ts, max_ts]` and symbol footer index (~1 KiB for 32 parts) for **~0.12 s** 1% time-window reads and O(1) symbol part skipping (`--from-ts`/`--to-ts`/`--symbol`), while `decode_meta` / `lobz meta` skips rANS decoding completely (**8–21× faster**).
- **Streaming replay & zero-copy Python interop:** `decode_events` replays integer ticks directly with zero output-column allocation (`decode_events_with_bbo` adds live BBO); separate [`python/`](python/README.md) bindings expose the Arrow PyCapsule Interface for direct **Polars (44.2M rows/s), PyArrow, and DuckDB** reads/writes with `lobz.scan(..., symbol=...)` and no intermediate IPC files.
- **Zero `unsafe` code (`#![forbid(unsafe_code)]`)** in the Rust crate (PyCapsule C-FFI is isolated to [`python/`](python/README.md)), and minimal permissive dependencies: the core slice API (`--no-default-features`) depends only on `pco`, `crc32fast`, `fearless_simd`, and `strength_reduce`.
- **Dual-licensed** under `MIT OR Apache-2.0`.

> **Status: source-only preview.** No crate release or frozen wire version has been published yet. The codec, format ([SPEC.md](SPEC.md)), and performance optimizations are actively evolving; build directly from source.

---

## Benchmarks

These historical results predate the change to v2 in `Optimal`.

Measured locally on **Apple M5 Pro (macOS arm64, Rust 1.101.0 release)** across three public single-instrument L2 feeds totaling **15,796,740 rows** (**835.67 MB** uncompressed Arrow IPC):

- **Bybit `LTCUSDT`**: 5,853,409 rows, 8 columns (`ts`, `cts`, `u`, `seq`, `is_snapshot`, `side`, `price`, `qty`)
- **Binance `AVAX`**: 3,943,331 rows, 6 columns (`timestamp`, `receipt_timestamp`, `sequence_number`, `side_is_bid`, `price`, `size`)
- **Bybit `BTCUSDT`** (Tardis schema): 6,000,000 rows, 8 columns (`exchange`, `symbol`, `timestamp`, `local_timestamp`, `is_snapshot`, `side`, `price`, `amount`)

Every codec below passed exact lossless roundtrip verification (schema, row order, and exact `f64::to_bits()`). Times are sums of per-table medians (after warmup) for file-to-file Arrow IPC → archive → Arrow IPC; RSS is the maximum child-process peak (`wait4`).

### 1. Full L2 tables (all 6–8 columns)

| Codec / mode | Total size | Bytes / row | Pack | Unpack | 1% time slice | Peak RSS (pack / unpack) |
|---|---:|---:|---:|---:|---:|---:|
| Arrow IPC (uncompressed) | 835.67 MB | 52.90 | — | — | — | — |
| Arrow IPC + Zstd-3 (1t) | 151.30 MB | 9.58 | 1.21 s | 0.61 s | — | 42 / 8 MiB |
| Parquet + Zstd-3 (524k, 1t) | 109.63 MB | 6.94 | 2.54 s | 1.67 s | — | 876 / 581 MiB |
| Parquet + Zstd-12 (524k, 1t) | 101.37 MB | 6.42 | 10.10 s | 1.34 s | — | 876 / 578 MiB |
| Parquet + Zstd-12 (524k, 4t) | 101.37 MB | 6.42 | 3.44 s | 1.15 s | — | 926 / 618 MiB |
| Parquet + Zstd-19 (524k, 1t) | 92.92 MB | 5.88 | 73.35 s | 1.67 s | — | 876 / 575 MiB |
| Pcodec raw `f64` (524k, 1t) | 51.26 MB | 3.25 | 1.96 s | 0.50 s | — | 788 / 65 MiB |
| Pcodec scaled `i64` (524k, 1t) | 48.48 MB | 3.07 | 1.81 s | **0.43 s** | — | 783 / 64 MiB |
| Aura 1.1.0 *(ref., 4t)*¹ | 34.23 MB | 2.17 | 2.79 s | 0.95 s | 0.52 s | 524 / 586 MiB |
| **lobz (`524k`, 1t)** | **29.78 MB** | **1.89** | 2.00 s | 1.25 s | **0.12 s** | **168 / 105 MiB** |
| **lobz (`524k --fast`, 1t)** | 30.07 MB | 1.90 | 1.48 s | 1.11 s | — | 171 / 108 MiB |
| **lobz (`524k`, 4t)** | **29.78 MB** | **1.89** | 0.65 s | 0.42 s | **0.12 s** | 357 / 251 MiB |
| **lobz (`524k --fast`, 4t)** | 30.07 MB | 1.90 | **0.55 s** | **0.41 s** | — | 351 / 248 MiB |
| **lobz (`--single`, 1t)** | **29.32 MB** | **1.86** | 2.12 s | 1.45 s | — | 883 / 579 MiB |

*¹Aura 1.1.0 sizes and file-to-file 4-thread timings measured on the same machine and identical three tables. All `lobz` rows (`524k`, `--fast`, `--single`, 1% time-slice, and `wait4` peak RSS) are sums of 5-trial per-table medians on `e10c782` with exact `f64::to_bits()` roundtrip verification.*

#### Specialized workflows (metadata skip, streaming replay, Python zero-copy, wide grids)

- **`--fast` (`EncodeMode::Fast`, wire-compatible v1):** `30.07 MB` (`1.903 B/row`, **+0.96%** vs `29.78 MB` default), packing **1.35× faster** at 1t (`2.00 s → 1.48 s`, `10.7M rows/s`) and **1.20× faster** at 4t (`0.65 s → 0.55 s`, `29.0M rows/s`).
- **Metadata-only decode (`decode_meta` / `lobz meta`, skips vocabulary & rANS):** CLI on 15.8M rows (`3,105,005` frames) runs in **`0.099 s`** vs `1.245 s` unpack (**12.6×** at 1t) and **`0.050 s`** vs `0.415 s` (**8.3×** at 4t); in-process `LOBZ` on 5.85M `LTCUSDT` runs **21.2×** faster at 1t (`18.6 ms` vs `394.0 ms`) and **17.2×** at 4t (`6.2 ms` vs `107.4 ms`, `54.5M rows/s` full decode); core `LOBC` runs **21.2×** faster (`1.44 ms` vs `30.6 ms` on a real 524k slice).
- **Streaming integer-tick replay (`decode_events`):** zero output-column allocation and no per-row `f64` division — **`17.9M rows/s`** (`29.3 ms` vs `decode_book` `30.6 ms` / `17.2M rows/s`, **1.04×**; **`18.0M rows/s`** with live `BookBbo`) on a real 524k `LOBC` slice, **`18.2M rows/s`** median (`17.4M–18.4M rows/s`) on 500k synthetic rows, and **`16.7M rows/s`** (**1.12×** at 1t) / **`53.5M rows/s`** (4t) on the full 5.85M-row container.
- **Python Arrow C Data Interface (`python/`, Polars 2.2 on 5.85M `LTCUSDT`):** `pl.DataFrame(lobz.scan(..., workers=4))` loads all 5.85M rows in **`0.132 s`** (`44.2M rows/s`, **2.41×** faster than CLI `unpack` + `pl.read_ipc` `0.319 s`; `0.523 s` vs `0.643 s` at 1t, **1.23×**); 1% time-range slices (`40,365` rows) run in **`36.7 ms`** (`1.68×`, 1t) / **`33.8 ms`** (`1.49×`, 4t); `lobz.pack` writes 5.85M rows from Polars in `0.282 s` (`20.7M rows/s`, optimal) / **`0.213 s`** (`27.5M rows/s`, `fast=True`, 4t).
- **Wide sparse price grids (`span = 500,000` ticks, 100k rows, 4 parts):** adaptive sparse level storage + 3-tier bitmap summary compresses to `147 KB` (`1.47 B/row`) and cuts pack time **−69%** (`165 → 24 MiB` RSS, **−85%**) and unpack time **−61%** (`126 → 15 MiB` RSS, **−88%**) vs dense grid scans.

**Why `lobz` beats scaled Pcodec by ~39%:** even after scaling floats to integer ticks/lots, Pcodec spends **35.83 MB (74% of its entire file)** on `price` and `qty` alone because column-wise codecs do not track active book levels or level histories. `lobz` stores the entire 6–8-column table in **29.32–29.78 MB**.

### 2. Core 5-column L2 stream `[ts, side, price, size, u]` vs Bookpack (`bk1` / `f3`)

Because [Bookpack](https://github.com/ndidichenko/bookpack)'s specialized order-book codecs (`bk1` arithmetic coder and `f3` fast codec) activate specifically on 5-column JSONL feeds, we also ran a dedicated head-to-head on the exact 5-column core of all three tables (15,796,740 rows):

| Codec / mode | Total size | `LTC` / `AVAX` / `BTC`, MB | Pack (1t / 4t) | Read / Unpack (1t / 4t) |
|---|---:|---|---:|---:|
| Parquet + Zstd-12 (524k) | 87.99 MB | 28.74 / 24.58 / 34.66 | 8.40 s / — | 0.87 s / — |
| Pcodec scaled `i64` (524k) | 44.20 MB | 15.68 / 12.69 / 15.83 | 1.34 s / — | 0.62 s / — |
| Bookpack `fast` (`f3`)² | 37.95 MB | 10.68 / 10.44 / 16.83 | 27.20 s / 21.15 s | **0.32 s / 0.12 s** *(in-mem)* |
| Bookpack `balanced` (`bk1`/auto)² | 29.68 MB | **8.36** / 9.25 / 12.07 | 123.10 s / 64.44 s | 24.81 s / 11.20 s *(in-mem)* |
| **lobz (`524k`)** | **27.62 MB** | 9.08 / **8.37** / **10.17** | **2.16 s / 0.79 s** | 1.14 s / 0.56 s *(to IPC)* |
| **lobz (`--single`)** | **27.14 MB** | 8.95 / **8.16** / **10.02** | 2.27 s / — | 1.22 s / — *(to IPC)* |

*²Bookpack `pack` reads gzipped JSONL and runs its first-reader check (`--verify-later` disables only the second reader); Bookpack read times measure in-memory `read_records(check=False)` without rebuilding JSON or writing Arrow IPC. Table 2 `lobz` rows are sums of 5-trial per-table medians on `e10c782` over the exact 5-column `[ts, side_is_bid, price, size, u]` Arrow IPC files. On `LTC` (`bk1`), Bookpack is 7% smaller than `lobz --single` at ~54× slower pack / ~20× slower read; on `AVAX` (`bk1`), `lobz` is 10–12% smaller and tens of times faster; on `BTC` (no exchange `u`), Bookpack's trial fell back from `bk1` to `xz`.*

### 3. Multi-exchange snapshot feeds, short segments, and multi-symbol archives

Measured across 5 real multi-exchange BTC feeds totaling **230,852 rows** (`binance` spot `depth20@100ms`, `binance` USDM `depth20@100ms`, `deribit` `book.20.100ms`, `kraken` spot delta, and `okx` swap delta), verifying exact `f64::to_bits()` roundtrip vs Parquet + Zstd-12:

| Workload | Parquet Zstd-12 | `lobz` | Savings vs Parquet |
|---|---:|---:|---:|
| 5 exchanges, single file per feed (sum) | 376,559 B | **130,269 B** | **−65.4% (2.89× smaller)** |
| — `binance` spot `depth20@100ms` (79,520 rows, auto Snapshot-Diff) | 41,245 B | **10,313 B** | **−75.0% (4.00× smaller)** |
| — `deribit` `book.20.100ms` (24,520 rows, auto Snapshot-Diff) | 17,854 B | **8,475 B** | **−52.5% (2.11× smaller)** |
| 5 exchanges, 13–16 short segments each (76 short parts) | 527,231 B | **210,128 B** | **−60.1% (2.51× smaller)** |
| All 5 exchanges combined in 1 interleaved multi-symbol archive | 415,618 B | **133,011 B** | **−68.0% (3.12× smaller)** |
| 50-symbol multi-coin archive (500k rows incl. 12-decimal meme coins, 10 parts) | 451,091 B | **171,819 B** | **−61.9% (2.63× smaller)** |

### Honest trade-offs

- **Where `lobz` shines:** single-instrument and multi-symbol L2 archives (both incremental delta feeds and periodic Top-N snapshot feeds), archival storage cost, fast ingestion/packing (including 1-pass `--fast`), low streaming RAM, indexed timestamp & symbol slicing (`decode_filtered`), metadata-only scans (`decode_meta`), zero-allocation tick replay (`decode_events`), and zero-copy Polars/PyArrow/DuckDB loading.
- **Where another format is better:**
  - If **maximum single-threaded full-table decode throughput** matters more than storage size, **Pcodec** decodes ~2.9× faster single-threaded (`0.43 s` vs `1.25 s`, at ~1.6× the size). Multi-threaded `lobz` matches or beats it (`0.41–0.42 s` on 4 threads for 15.8M rows, or `44.2M rows/s` directly into Polars).
  - If you are archiving **microscopic standalone files of just a few dozen rows each**, fixed Arrow IPC schema headers (~330 B per standalone file) dominate total size — group multiple symbols into one multi-symbol `LOBP`/`LOBZ` part when possible.
  - `lobz` targets **Level-2 (aggregated price-level)** books with exact decimal prices/quantities (`0..=18` decimal places, raw ticks `< 10^18`, price span `<= 2^20` ticks per book per part); it is not designed for L3 order-by-order feeds or arbitrary floating-point scientific data.

---

## Try it yourself in 5 seconds (synthetic benchmark)

No market data files required:

```sh
cargo run --release --no-default-features --example bench_synthetic
```

An earlier Apple M5 Pro run compressed 500,000 synthetic L2 rows (20.5 MB raw) down to ~0.71 MB (`1.41 bytes/row`, 29.0× ratio) and reported bit-exact timings for `Optimal` (~9.2M–10.6M rows/s, median ~10.0M rows/s), `Fast` (~11.6M–13.9M rows/s, median ~13.3M rows/s at +0.75% size), `decode_book` (~16.0M–16.6M rows/s, median ~16.3M rows/s), `decode_events` (~17.4M–18.4M rows/s, median ~18.2M rows/s), and `decode_meta` (~1.2 ms, ~24–25× faster than full decode).

---

## CLI Usage

Build from source:

```sh
cargo build --release --bin lobz
```

```sh
# Compress an Arrow IPC table into a seekable LOBZ container (524k rows/part, 4 workers)
lobz pack --workers 4 --rows 524288 book.ipc book.lobz

# Fast single-pass packing (v1 parts in a LOBZ v1 container)
lobz pack --fast --workers 4 --rows 524288 book.ipc book.lobz

# Or pack as a single standalone LOBP part for maximum compression
lobz pack --single --rows 10000000 --max-bytes 536870912 book.ipc book.lobp

# Inspect schema, row counts, timestamp bounds, and part index in O(1)
lobz info book.lobz

# Decode only frame metadata (timestamps, snapshots, bid/ask counts) without rANS decoding
lobz meta --workers 4 book.lobz
lobz meta --workers 4 --from-ts 1748750000000 --to-ts 1748750600000 -o frames.ipc book.lobz

# Verify container CRC32, LOBX footer index, per-part CRC32, and lossless decoding
lobz verify --workers 4 book.lobz

# Restore the full table back to Arrow IPC
lobz unpack --workers 4 book.lobz restored.ipc

# Extract an inclusive timestamp and/or symbol slice (skips non-matching parts via LOBX index in O(1))
lobz unpack --workers 4 --symbol BTC-USDT --from-ts 1748750000000 --to-ts 1748750600000 book.lobz slice.ipc
```

---

## Rust Library Usage

### Core API (zero Arrow dependency)

Use `default-features = false` in `Cargo.toml` (via a local `path` or `git` dependency):

```rust
use lobz::core::{
    BookSlice, EncodeMode, Scratch, decode_book, decode_events, decode_meta, encode_book,
    encode_book_with_mode,
};

let ts = [1_748_736_000_000i64; 3];
let is_bid = [true, true, false];
let price = [100.0, 99.5, 100.5];
let qty = [12.5, 4.0, 8.25];
let slice = BookSlice {
    ts: &ts,
    cts: None,
    u: None,
    seq: None,
    is_snapshot: None,
    is_bid: &is_bid,
    price: &price,
    qty: &qty,
};

let bytes = encode_book(&slice)?;
// Or fast 1-pass mode (LOBC v1)
let fast_bytes = encode_book_with_mode(&slice, EncodeMode::Fast, &mut Scratch::default())?;

let restored = decode_book(&bytes, 1024)?;
assert_eq!(restored.price, price);
assert_eq!(restored.qty, qty);

// Zero-allocation streaming replay directly in integer ticks/lots:
let header = decode_events(&fast_bytes, 1024, |ev| {
    let _px = ev.price_f64();
    Ok(())
})?;
assert_eq!(header.rows, 3);

// Metadata-only fast decode (skips vocabulary and rANS decoding):
let meta = decode_meta(&bytes, 1024)?;
assert_eq!(meta.frames.len(), 1);
```

### Arrow Table & Seekable Container API (`feature = "arrow"`, default)

```rust
use lobz::{EncodeMode, Format, Options};
use std::io::Cursor;

let options = Options {
    workers: 4,
    rows: 524_288,
    max_bytes: 128 << 20,
};

let mut archive = Vec::new();
let parts = options.encode(batches.into_iter().map(Ok), &mut archive, Format::Blocked)?;
// Or fast 1-pass mode:
// options.encode_with_mode(batches.into_iter().map(Ok), &mut archive, Format::Blocked, EncodeMode::Fast)?;

// O(1) footer inspection without decoding any part payloads
let info = options.inspect(Cursor::new(&archive))?;
println!("{} rows across {} parts", info.total_rows, info.parts.len());

// Indexed time-range scan (inclusive bounds)
options.decode_range(Cursor::new(&archive), Some(t0), Some(t1), |batch| {
    // process matching rows
    Ok(())
})?;

// Streaming L2 event replay or metadata-only frame scan (both also support `*_range`)
options.decode_events_range(Cursor::new(&archive), Some(t0), Some(t1), |ev| {
    let _ticks = ev.price_ticks;
    Ok(())
})?;
options.decode_meta_range(Cursor::new(&archive), Some(t0), Some(t1), |part| {
    let _frames = part.frames.len();
    Ok(())
})?;
```

---

## Python Usage (Polars / PyArrow / DuckDB)

Zero-copy Python bindings live in [`python/`](python/README.md) and implement the standard **Arrow PyCapsule Interface** (`__arrow_c_schema__` and `__arrow_c_stream__`) so Polars, PyArrow, and DuckDB can read and write `.lobz` / `.lobp` archives directly without intermediate Arrow IPC files:

```python
import duckdb
import lobz
import polars as pl
import pyarrow as pa

# Pack any __arrow_c_stream__ object (Polars, PyArrow, DuckDB); pass fast=True for 1-pass mode
parts = lobz.pack(pl.read_ipc("book.ipc"), "book.lobz", rows=524_288, workers=4, fast=False)

# O(1) metadata inspection and full checksum/decode verification
meta = lobz.info("book.lobz")
lobz.verify("book.lobz", workers=4)

# Zero-copy streaming directly into Polars, PyArrow, or DuckDB (with optional LOBX time/symbol filter)
df = pl.DataFrame(lobz.scan("book.lobz", workers=4))
slice_df = pl.DataFrame(
    lobz.scan("book.lobz", symbol="BTCUSDT", from_ts=meta["min_ts"], to_ts=meta["min_ts"] + 60_000)
)
table = pa.RecordBatchReader.from_stream(lobz.scan("book.lobz")).read_all()
stream = lobz.scan("book.lobz")
counts = duckdb.sql("SELECT side, count(*) FROM stream GROUP BY side").fetchall()
```

See [`python/README.md`](python/README.md) for build instructions (`maturin` or standalone `cargo build --release`), full API reference, and Polars 2.x `from_arrow` notes.

---

## How lobz Works

```
Arrow RecordBatch / BookSlice
  │
  ├──► Frame grouper (ts, cts, u, seq, snap, bid_count, ask_count)
  │       └─► Adaptive Pcodec metadata lanes (GCD time units, tick+phase / PLL clocks,
  │           Hawkes/Markov side counts, dt-bucketed lag diffs, linear & count-residual seq)
  │
  └──► Decimal-to-integer scaling + GCD tick grid (price_lo, price_step, span)
          └─► Stateful L2 predictor (per side):
                • Active-level bitmap (active & inactive rank/select + best-bid/ask & edge offsets)
                • Per-level state (last, older, 12 changes of quantity)
                • 4,096-entry recent-lot ring + equal-code-length bucket-sorted vocabulary
                └─► 2-pass cost-minimizing encoder (or 1-pass --fast)
                      └─► 22,752 contexts (17,376 in v1) → MDL clustering + zero-bit constants
                            └─► 3-stream 4-way sparse alias-table 12-bit rANS + split literal bit tape
                                  └─► CRC32-checked LOBP parts + LOBX seekable time index
```

For the full bit-level wire format, see [SPEC.md](SPEC.md).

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

LibFuzzer targets live under `fuzz/` (`decode_core` and `decode_container`); see [SECURITY.md](SECURITY.md) for decoder safety bounds.

---

## License

Dual-licensed under either:

- MIT License ([LICENSE-MIT](LICENSE-MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))

at your option.
