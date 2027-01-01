# lobz

**Lossless compression codec and seekable archive format for Level-2 (L2) limit order-book update streams.**

`lobz` models the live state of an order book — active price levels, best-price anchors, per-level quantity history, short-lived order cancellations, and recent lot sizes — then entropy-codes the residuals with a self-contained, deterministic 12-bit rANS coder and Pcodec metadata lanes.

- **~3.3× smaller than Parquet + Zstd-12** and **~1.6× smaller than Pcodec** on real multi-million-row exchange L2 feeds — bit-exact down to IEEE-754 `f64` bit patterns.
- **Fast multi-threaded I/O and low memory:** **~0.79 s** (`Optimal`) or **~0.59 s** (`--fast`, 26.7M rows/s) to pack and **~0.66 s** to unpack 15.8M rows (836 MB Arrow IPC → 31.1 MB) on 4 threads; low streaming RAM (~111–177 MiB peak RSS at 1t).
- **O(1) inspection, indexed time slices & metadata-only scans:** `LOBZ` containers append a `LOBX` per-part `[min_ts, max_ts]` footer index (~1 KiB for 32 parts) for **~0.23 s** 1% time-window reads, while `decode_meta` / `lobz meta` skips rANS decoding completely (**11–40× faster**).
- **Streaming replay & zero-copy Python interop:** `decode_events` replays integer ticks directly with zero output-column allocation (`decode_events_with_bbo` adds live BBO); separate [`python/`](python/README.md) bindings expose the Arrow PyCapsule Interface for direct **Polars (39.3M rows/s), PyArrow, and DuckDB** reads/writes without intermediate IPC files.
- **Zero `unsafe` code (`#![forbid(unsafe_code)]`)** in the Rust crate (PyCapsule C-FFI is isolated to [`python/`](python/README.md)), and minimal permissive dependencies: the core slice API (`--no-default-features`) depends only on `pco`, `crc32fast`, `fearless_simd`, and `strength_reduce`.
- **Dual-licensed** under `MIT OR Apache-2.0`.

> **Status: source-only preview.** No crate release or frozen wire version has been published yet. The codec, format ([SPEC.md](SPEC.md)), and performance optimizations are actively evolving; build directly from source.

---

## Benchmarks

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
| **lobz (`524k`, 1t)** | **31.14 MB** | **1.97** | 2.83 s | 2.17 s | **0.23 s** | **177 / 111 MiB** |
| **lobz (`524k --fast`, 1t)** | 31.46 MB | 1.99 | 2.01 s | 2.21 s | — | — |
| **lobz (`524k`, 4t)** | **31.14 MB** | **1.97** | 0.79 s | **0.66 s** | 0.24 s | 360 / 270 MiB |
| **lobz (`524k --fast`, 4t)** | 31.46 MB | 1.99 | **0.59 s** | 0.73 s | — | — |
| **lobz (`--single`, 1t)** | **29.86 MB** | **1.89** | 3.72 s | 2.48 s | — | 936 / 593 MiB |

*¹Aura 1.1.0 sizes and file-to-file 4-thread timings measured on the same machine and identical three tables. `lobz` `524k` pack/unpack timings are sums of per-table medians (`76abfb1`, `--fast` decoded and verified bit-identically by the initial `7e8f596` decoder); 1% time-slice, `--single`, and peak RSS come from the 5-trial A/B suite on the same three tables.*

#### Specialized workflows (metadata skip, streaming replay, Python zero-copy, wide grids)

- **`--fast` (`EncodeMode::Fast`, wire-compatible v1):** `31.46 MB` (`1.992 B/row`, **+1.03%** vs `31.14 MB` default), packing **1.41× faster** at 1t (`2.83 s → 2.01 s`, `7.86M rows/s`) and **1.33× faster** at 4t (`0.79 s → 0.59 s`, `26.7M rows/s`).
- **Metadata-only decode (`decode_meta` / `lobz meta`, skips vocabulary & rANS):** CLI on 15.8M rows (`3,105,005` frames) runs in **`0.131 s`** vs `2.166 s` unpack (**16.6×** at 1t) and **`0.059 s`** vs `0.657 s` (**11.2×** at 4t); in-process `LOBZ` on 5.85M `LTCUSDT` runs **27.3×** faster at 1t (`20.7 ms` vs `564.6 ms`) and **20.2×** at 4t (`7.2 ms` vs `146.3 ms`); core `LOBC` runs **29×–40×** faster (`1.68 ms` on a real 524k slice).
- **Streaming integer-tick replay (`decode_events`):** zero output-column allocation and no per-row `f64` division — **`11.86M rows/s`** (**1.10×** vs `decode_book` `10.79M rows/s`; `11.60M rows/s` with live `BookBbo`) on a real 524k `LOBC` slice, **`12.32M rows/s`** (**1.17×**) on 500k synthetic rows, and **`11.17M rows/s`** (**1.08×** at 1t) on the full 5.85M-row container.
- **Python Arrow C Data Interface (`python/`, Polars 2.2 on 5.85M `LTCUSDT`):** `pl.DataFrame(lobz.scan(..., workers=4))` loads all 5.85M rows in **`0.149 s`** (`39.3M rows/s`, **1.82×** faster than CLI `unpack` + `pl.read_ipc` `0.270 s`; `0.463 s` vs `0.631 s` at 1t, **1.36×**); 1% time-range slices (`40,365` rows) run in **`39.2 ms`** (`1.52×`, 1t) / **`40.3 ms`** (`1.69×`, 4t); `lobz.pack` writes 5.85M rows from Polars at `0.243 s` (optimal) / **`0.186 s`** (`fast=True`, `31.5M rows/s`, 4t).
- **Wide sparse price grids (`span = 500,000` ticks, 100k rows, 4 parts):** adaptive sparse level storage + 2-tier bitmap summary cuts pack time **−73.3%** (`165 → 23 MiB` RSS, **−86%**) and unpack time **−62.0%** (`126 → 16 MiB` RSS, **−87%**) vs dense grid scans.

**Why `lobz` beats scaled Pcodec by ~36%:** even after scaling floats to integer ticks/lots, Pcodec spends **35.83 MB (74% of its entire file)** on `price` and `qty` alone because column-wise codecs do not track active book levels or level histories. `lobz` stores the entire 6–8-column table in **29.86–31.14 MB**.

### 2. Core 5-column L2 stream `[ts, side, price, size, u]` vs Bookpack (`bk1` / `f3`)

Because [Bookpack](https://github.com/ndidichenko/bookpack)'s specialized order-book codecs (`bk1` arithmetic coder and `f3` fast codec) activate specifically on 5-column JSONL feeds, we also ran a dedicated head-to-head on the exact 5-column core of all three tables (15,796,740 rows):

| Codec / mode | Total size | `LTC` / `AVAX` / `BTC`, MB | Pack (1t / 4t) | Read / Unpack (1t / 4t) |
|---|---:|---|---:|---:|
| Parquet + Zstd-12 (524k) | 87.99 MB | 28.74 / 24.58 / 34.66 | 8.40 s / — | 0.87 s / — |
| Pcodec scaled `i64` (524k) | 44.20 MB | 15.68 / 12.69 / 15.83 | 1.34 s / — | 0.62 s / — |
| Bookpack `fast` (`f3`)² | 37.95 MB | 10.68 / 10.44 / 16.83 | 27.20 s / 21.15 s | **0.32 s / 0.12 s** *(in-mem)* |
| Bookpack `balanced` (`bk1`/auto)² | 29.68 MB | **8.36** / 9.25 / 12.07 | 123.10 s / 64.44 s | 24.81 s / 11.20 s *(in-mem)* |
| **lobz (`524k`)** | **28.26 MB** | 9.38 / **8.57** / **10.31** | **2.27 s / 0.93 s** | 2.40 s / 1.18 s *(to IPC)* |
| **lobz (`--single`)** | **27.00 MB** | 8.98 / **8.25** / **9.77** | 2.59 s / — | 2.85 s / — *(to IPC)* |

*²Bookpack `pack` reads gzipped JSONL and runs its first-reader check (`--verify-later` disables only the second reader); Bookpack read times measure in-memory `read_records(check=False)` without rebuilding JSON or writing Arrow IPC. On `LTC` (`bk1`), Bookpack is 7% smaller than `lobz --single` at ~66× slower pack / ~17× slower read; on `AVAX` (`bk1`), `lobz` is 7–11% smaller and tens of times faster; on `BTC` (no exchange `u`), Bookpack's trial fell back from `bk1` to `xz`.*

### Honest trade-offs

- **Where `lobz` shines:** long single-instrument L2 archives (hundreds of thousands to millions of updates), archival storage cost, fast ingestion/packing (including 1-pass `--fast`), low streaming RAM, indexed timestamp slicing (`decode_range`), metadata-only scans (`decode_meta`), zero-allocation tick replay (`decode_events`), and zero-copy Polars/PyArrow/DuckDB loading.
- **Where another format is better:**
  - If **maximum single-threaded full-table decode throughput** matters more than storage size, **Pcodec** decodes ~5× faster single-threaded (`0.43 s` vs `2.17 s`, at ~1.6× the size). Multi-threaded `lobz` closes much of that gap (`0.66 s` on 4 threads for 15.8M rows, or `39.3M rows/s` directly into Polars).
  - If you are archiving **thousands of tiny multi-symbol fragments** mixed in small groups (dozens of updates per book before resetting), static per-part rANS tables and headers add overhead — adaptive byte/context coders or general columnar formats can beat `lobz` there.
  - `lobz` targets **Level-2 (aggregated price-level)** books with exact decimal prices/quantities (`0..=9` decimal places, price span `<= 2^20` ticks per part); it is not designed for L3 order-by-order feeds or arbitrary floating-point scientific data.

---

## Try it yourself in 5 seconds (synthetic benchmark)

No market data files required:

```sh
cargo run --release --no-default-features --example bench_synthetic
```

On Apple M5 Pro this compresses 500,000 synthetic L2 rows (20.5 MB raw) down to ~0.76 MB (`1.52 bytes/row`, 27× ratio) and reports bit-exact timings for `Optimal` (~9.5M–10.8M rows/s), `Fast` (~14.0M–15.9M rows/s at +0.9% size), `decode_book` (~10.6M–12.5M rows/s), `decode_events` (~12.3M–13.0M rows/s), and `decode_meta` (~1.2 ms, ~40× faster than full decode).

---

## CLI Usage

Build from source:

```sh
cargo build --release --bin lobz
```

```sh
# Compress an Arrow IPC table into a seekable LOBZ container (524k rows/part, 4 workers)
lobz pack --workers 4 --rows 524288 book.ipc book.lobz

# Fast single-pass packing (higher write throughput, 100% wire-compatible LOBZ v1)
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

# Extract only an inclusive timestamp slice (skips non-overlapping parts via LOBX index)
lobz unpack --workers 4 --from-ts 1748750000000 --to-ts 1748750600000 book.lobz slice.ipc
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
// Or fast 1-pass mode (wire-compatible LOBC v1):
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

# Zero-copy streaming directly into Polars, PyArrow, or DuckDB (with optional LOBX time slice)
df = pl.DataFrame(lobz.scan("book.lobz", workers=4))
slice_df = pl.DataFrame(lobz.scan("book.lobz", from_ts=meta["min_ts"], to_ts=meta["min_ts"] + 60_000))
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
  │       └─► Pcodec metadata lanes (GCD time units, tick+phase clock,
  │           conditioned side counts, lag buckets, linear seq rate forecast)
  │
  └──► Decimal-to-integer scaling + GCD tick grid (price_lo, price_step, span)
          └─► Stateful L2 predictor (per side):
                • Active-level bitmap (rank/select + best-bid/ask & edge offsets)
                • Per-level state (last, older, 12-slot signed lifetime FIFO)
                • 4,096-entry recent-lot ring + frequency-ordered vocabulary
                └─► 2-pass cost-minimizing encoder (or 1-pass --fast)
                      └─► 17,376 sparse contexts → 3-stream 4-way alias-table 12-bit rANS + split literal bit tape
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
