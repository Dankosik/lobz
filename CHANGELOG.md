# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

## [1.0.0] - 2027-01-02

Initial stable `1.0.0` release with a **frozen wire format specification**
(`LOBZ` v1, `LOBX`, and dual v1/v2 `LOBP`/`LOBC` — specified in `SPEC.md`).

### Added
- **Standalone `lobz` Rust crate & CLI** (Edition 2024, `#![forbid(unsafe_code)]`,
  dual `MIT OR Apache-2.0`) with an Arrow-free core codec
  (`--no-default-features`, depending only on `pco`, `crc32fast`,
  `fearless_simd`, and `strength_reduce`) and a default Apache Arrow container
  layer (`feature = "arrow"`, `feature = "cli"`).
- **History-aware v2 blocks for `Optimal` with v1 compatibility for `Fast`:**
  - The default 2-pass `EncodeMode::Optimal` encoder writes `LOBC` blocks and
    `LOBP` parts in **v2** (22,752 contexts, `EXTENDED_CONTEXTS = 0x80`):
    distinguishes fresh vs older price levels, conditions interior price codes
    on remaining updates in the side, uses per-level quantity history for both
    reverse moves (`0..=11`) and absolute returns (`12..=22`), reuses Pass-1
    history matches in Pass 2, adds optional `0xd1` decimal-grid literal tails,
    and introduces v2 metadata modes (queue-based lag prediction mode 3,
    repeated-timestamp side-count splits mode 3, and elapsed/size-conditioned
    sequence residuals mode 4).
  - Readers accept **both** v2 and v1 (`cfd1f4a` + additive v1.0 flags)
    including mixed-version `LOBZ` containers and reused `Scratch` buffers.
    Select `EncodeMode::Fast` (`lobz pack --fast` or `fast=True`) to write
    single-pass v1 blocks/parts. The seekable `LOBZ` container and `LOBX`
    footer stay at v1 in both modes.
- **Wide price spans & signed prices (`BODY_FLAG_PRICE_TABLE`, `1 << 2`):**
  automatically encodes a compact sorted distinct-price table (`ptable_bytes`)
  whenever `price_lo < 0` or `(price_hi - price_lo) / price_step >= 2^20`,
  supporting arbitrary wide/fat-finger price spans (up to `2^20` distinct
  levels per book per part) and signed `i64` price ticks strictly in
  `(-10^18, +10^18)` (e.g., negative calendar spreads) with strict `-0.0`
  rejection across `Float64`, `Int64`, `Decimal128`, and `TicksBookSlice` APIs.
- **Per-part resting L2 book seeds & O(1) mid-file BBO replay
  (`BODY_FLAG_BOOK_SEED` `1 << 1`, `CONTAINER_FLAG_SEEDED` `1 << 0`):**
  - Core API: `BookSeed`, `BookSeedSlice`, `BookSeedLevel`, `MAX_SEED_LEVELS`
    (`65_536`), `encode_book_seeded`, `encode_ticks_seeded`,
    `decode_book_seed`, `decode_events_with_seed`, and mid-snapshot
    continuation (`SEED_FLAG_CONTINUES_SNAPSHOT`).
  - Container API: `Options::seed` / `Options::with_seed`, `FileInfo::seeded`,
    `BookState` (exact `10^-18` fixed-point live order book), `PartBookSeed`,
    `BookSeedEntry`, `Options::decode_seed_filtered`,
    `Options::decode_events_with_bbo_filtered`, and
    `Options::decode_events_with_book_filtered`.
  - CLI: `lobz pack --seed`, `lobz seed`, and `lobz bbo`.
  - Python: `lobz.pack(..., seed=True)`, `lobz.seed(...)`,
    `lobz.bbo(...)` (`LobzBboStream`), and `lobz.info(...)["seeded"]`.
- **Arbitrary typed & nullable side columns + nullable optional core columns
  (`PART_FLAG_SIDE_COLUMNS`, `1 << 1`, `src/side.rs`, `src/part.rs`):**
  - Preserves arbitrary extra Arrow columns (`Int8`, `Int16`, `Int32`, `Int64`,
    `UInt8`, `UInt16`, `UInt32`, `UInt64`, bit-exact `Float32`/`Float64`,
    `Boolean`, `Timestamp`, `Decimal128`, `Utf8`, `LargeUtf8`, `Utf8View`, and
    `Binary`) with per-column validity bitmaps (`AllValid`, `AllNull`,
    `RawBitmap`, `RleBitmap`) and adaptive `Constant` / `Raw` / `Pcodec` /
    `Dictionary` / `Plain` / `RleBitmap` value payloads.
  - Supports nullable optional core columns (`cts`, `u`, `seq`, `is_snapshot`)
    via `core_null_mask` with zero wire overhead when all values are non-null.
  - Python bindings normalize `Utf8View`/`LargeUtf8` to `Utf8` and
    `BinaryView`/`LargeBinary` to `Binary` while preserving null validity
    bitmaps.
- **Crash-safe prefix recovery (`salvage`):**
  `Options::salvage` -> `SalvageReport`, CLI `lobz salvage`, and Python
  `lobz.salvage` scan intact leading `LOBP` parts sequentially from byte 8,
  run full `part::verify_part` and cross-part Arrow schema checks, propagate
  `Error::LimitExceeded` instead of silently truncating valid parts under tight
  caller budgets, fail with zero bytes written if no valid part is recovered,
  and emit a freshly indexed `LOBZ` v1 archive with rebuilt `LOBX` (+
  `LOBX_EXT_SYMBOLS`) and container CRC-32 preserving `CONTAINER_FLAG_SEEDED`.
- **Seekable `LOBZ` v1 containers & multi-symbol indexing (`PART_FLAG_MULTI_BOOK`,
  `LOBX_EXT_SYMBOLS`):**
  self-contained CRC32-checked `LOBP` v1/v2 parts with a trailing `LOBX` per-part
  `[min_ts, max_ts]` and symbol index for O(1) `Options::inspect`,
  `Options::{decode_range, decode_filtered, decode_events_range,
  decode_events_filtered, decode_meta_range, decode_meta_filtered}`, CLI
  `--from-ts`/`--to-ts`/`--symbol`, and Python `lobz.scan(..., symbol=...)`.
- **Streaming replay, metadata-only scans & single-pass `--fast` mode:**
  zero-allocation `decode_events*`, rANS-skipping `decode_meta*` / `lobz meta`,
  and single-pass `EncodeMode::Fast` (`lobz pack --fast`, `lobz.pack(..., fast=True)`).
- **Zero-copy Python bindings (`python/`):**
  Arrow PyCapsule Interface (`__arrow_c_schema__`, `__arrow_c_stream__`) for
  Polars, PyArrow, and DuckDB (`lobz.scan`, `lobz.bbo`, `lobz.seed`,
  `lobz.pack`, `lobz.info`, `lobz.verify`, `lobz.salvage`) built as a
  standalone `abi3-py310` PyO3 crate with the GIL released during Rust I/O and
  codec work.
- **Packaging, CI & Reproducible Benchmarks:**
  - Root Cargo workspace (`Cargo.toml` covering `.` and `python/`) and PEP 639
    root `pyproject.toml` (`maturin` `abi3-py310` builds).
  - Cross-platform Rust + Python + sdist CI workflow (`.github/workflows/ci.yml`)
    and `crates.io` + PyPI Trusted Publishing release workflow
    (`.github/workflows/release.yml`).
  - Reproducible multi-dataset and 7-scenario deterministic stress benchmark
    suite (`bench/run_bench.py`, `bench/README.md`, `bench/RESULTS.md`) plus
    standalone core benchmark (`examples/bench_synthetic.rs`).

### Security & Conformance
- **Frozen wire specification & golden conformance suite (`SPEC.md`,
  `tests/conformance.rs`, `tests/fixtures/`):**
  froze `LOBZ` v1 / `LOBX` / `LOBP` v1 & v2 / `LOBC` v1 & v2 wire layouts
  backed by 12 committed binary conformance fixtures (`golden_core.lobc`,
  `golden_core_v2.lobc`, `history_v1.lobc`, `history_v2.lobc`,
  `golden_snapshot_diff.lobc`, `golden_wide_signed.lobc`, `golden_single.lobp`,
  `golden_single_v2.lobp`, `golden_blocked.lobz`, `golden_blocked_v2.lobz`,
  `golden_seeded.lobz`, `golden_multi_side.lobz`) and negative fail-closed
  mutation conformance tests (bad magic, unsupported version `3`, untagged
  version `2`, reserved flag bits, mutually exclusive `SNAPSHOT_DIFF | BOOK_SEED`,
  bad CRC-32, trailing bytes, non-`RANS_L` EOF sentinel, and `LOBX` symbol
  mismatch).
- **Cumulative pre-allocation budgets & decompression-bomb hardening (`SECURITY.md`):**
  every `LOBP` decode, verify, event, metadata, and seed path enforces a
  cumulative `Options::max_bytes` auxiliary budget across single-book and
  multi-book parts, charging each book's `price_table` (`price_span * 8`),
  `seed_bytes` (`(bid_count + ask_count) * 16`), and frame metadata before
  allocation; `Tag 0x00` constant lanes validate bounds with zero allocation
  before reserving buffers; symbol-filtered Arrow reads charge variable-width
  side columns strictly for matching `out_rows`; `parse_part_prefix` bounds row
  counts before decoding schemas/strings; and `Decimal128` precision/scale
  bounds are enforced on both core and side columns.
- **Expanded fuzzing & property testing:**
  extended `proptest` suites (`tests/core_api.rs`, `tests/container_api.rs`)
  and `cargo-fuzz` (`libFuzzer`) targets (`fuzz/fuzz_targets/decode_core.rs`,
  `fuzz/fuzz_targets/decode_container.rs`) to cover `decode_ticks`,
  `decode_book_seed`, `decode_events_with_seed`, `decode_seed_filtered`,
  `decode_events_with_bbo_filtered`, `decode_events_with_book_filtered`,
  side-column decoding, and `salvage`.

### Compression
- **Deterministic MDL context clustering & zero-bit constant contexts (`src/cluster.rs`, `src/model.rs`, `src/rans.rs`):**
  merges sparse contexts across 22,752 contexts (17,376 in v1) using pure-integer
  Q16 `log2` MDL criteria, routes single-symbol contexts to zero-bit constants,
  quantizes frequencies with deterministic 128-bit Padé KL ratios, compacts
  sparse alias tables to `n_active.next_power_of_two()` buckets, and adds
  per-family default clusters + compact LEB128 varint sub-tables and 0-byte
  empty rANS lanes for compact short segments.
- **Wider direct price symbols, inactive-level ranks & bucket-sorted vocabulary (`src/levels.rs`, `src/model.rs`):**
  `SMALL_PRICE = 64` with 1 leading mantissa bit, `Grid::select_inactive` ranks
  across all three `Grid` tiers (`Flat`, `Blocked`, `Fenwick`), and ascending
  vocabulary entries within equal-code-length rank buckets.
- **Adaptive frame metadata predictors (`src/meta.rs`):**
  centered grid-PLL and step-PLL timestamp modes, causal Hawkes / 1-sided
  Markov side-count modes, `dt_group`-conditioned latency diffs, and
  `dseq - (bids + asks)` sequence residual mode.
- **Automatic lossless Top-N Snapshot-Diff (`BODY_FLAG_SNAPSHOT_DIFF`):**
  detects periodic Top-N snapshot feeds and encodes only changed levels between
  consecutive frames while preserving exact row order, per-frame side counts,
  and live `BookBbo` (**522×** on synthetic Top-20; **2.1×–4.0× smaller than
  Parquet Zstd-12** on real exchange snapshots).
- **18-decimal precision & exact integer ticks (`MAX_SCALE = 18`, `MAX_TICKS = 10^18`):**
  native support for Arrow `Int64`, `UInt64`, `Decimal128(p, s)` (`0..=18`),
  `Utf8View`, `LargeUtf8`, and zero-float `TicksBookSlice` / `DecodedTicksBook`.

### Performance
- **Three-stream 4-way interleaved 12-bit sparse alias-table rANS (`src/rans.rs`, `src/model.rs`):**
  independent `price`, `command`, and `argument` streams with 4 interleaved
  lanes, 8-byte `u64` decoder buckets inside a reusable `DecodeArena`, 4-wide
  `encode_quad` with reciprocal multiplication, and hybrid `EncodeArena`.
- **Adaptive 3-tier `Grid` & broadword `select64` (`src/levels.rs`):**
  safe SWAR `select_in_word` plus `Flat` / `Blocked` / `Fenwick` active-level
  bitmaps, Pass-1 -> Pass-2 in-place `price_plan` reuse, and precomputed
  context indexing.
- **SIMD scaling/decoding & single-pass parallel verification (`src/codec.rs`, `src/part.rs`, `src/workers.rs`):**
  `fearless_simd` fused decimal validation/scaling and float decode,
  `StrengthReducedU64` clock period division, lock-free `crossbeam-channel`
  bounded MPMC worker pool preserving exact emit order, recycled
  `Vec<BookEvent>` buffers, and single-pass `Options::verify` via
  `Hasher::combine`.
