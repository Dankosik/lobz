# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Changed
- The default `Optimal` encoder now writes `LOBC` blocks and `LOBP` parts in
  [draft v2](SPEC.md). It distinguishes new price levels, conditions price
  codes on remaining updates, and uses quantity history for both reversals
  and absolute returns. It also supports decimal-grid literals, queue-based
  lag prediction, repeated timestamp groups for side counts, and sequence
  residuals grouped by elapsed time and update count.
- Readers accept both v2 and the v1 layout at `cfd1f4a`. Choose `Fast`
  (`--fast` or `fast=True`) to keep writing v1 for older readers.
  Both modes retain the v1 `LOBZ` container and `LOBX` index.

### Added
- Standalone `lobz` Rust crate and CLI (Edition 2024, `#![forbid(unsafe_code)]`, dual `MIT OR Apache-2.0`).
- Self-contained 3-stream 4-way interleaved 12-bit alias-table rANS entropy coder
  (`src/rans.rs`) with deterministic integer frequency quantization and exact
  sentinel EOF validation.
- Arrow-free core L2 codec (`lobz::core::{encode_book, decode_book}`) with
  `LOBC` checksummed framing (`--no-default-features` depends only on `pco`,
  `crc32fast`, `fearless_simd`, and `strength_reduce`).
- Versioned `LOBP` parts and `LOBZ` v1 seekable containers with an embedded
  `LOBX` per-part time-range footer index (`min_ts..=max_ts`) for O(1) metadata
  inspection (`Options::inspect`) and indexed time-window decoding
  (`Options::decode_range`).
- Flexible role-based Arrow schema support covering Bybit, Binance, Tardis, and
  minimal 4–5 column normalized L2 schemas.
- `lobz` CLI with `pack` (including `--fast`), `unpack` (including `--from-ts` /
  `--to-ts` slicing), `meta` (summary or `--output` Arrow IPC frame dump without
  rANS decoding), `info`, and `verify` subcommands.
- Streaming zero-allocation L2 event replay (`lobz::core::{decode_events,
  decode_events_with, decode_events_with_bbo}`, `Options::{decode_events,
  decode_events_range}`) emitting compact integer-tick `BookEvent`s (and optional
  block-local `BookBbo`) directly from the predictor without output column arrays
  or per-row `f64` divisions.
- Metadata-only fast decode (`lobz::core::decode_meta`,
  `Options::{decode_meta, decode_meta_range}`, `lobz meta`) validating headers,
  CRC32, grid bounds, and `Pcodec` frame metadata while skipping vocabulary and
  `rANS` decoding.
- Single-pass fast encoding mode (`EncodeMode::Fast`,
  `lobz::core::encode_book_with_mode`, `Options::encode_with_mode`,
  `lobz pack --fast`) skipping Pass-1 training and Pass-2 candidate cost search
  while emitting 100% wire-compatible `LOBC`/`LOBP`/`LOBZ` v1 bitstreams.
- Zero-copy Python bindings (`python/`) implementing the Arrow C Data / PyCapsule
  Interface (`__arrow_c_schema__`, `__arrow_c_stream__`) with `lobz.scan`,
  `lobz.pack` (including `fast=True`), `lobz.info`, and `lobz.verify` for direct
  interoperability with Polars, PyArrow, and DuckDB (standalone PyO3 `abi3-py310`
  crate with GIL released during Rust I/O and codec work).
- Draft wire specification (`SPEC.md`), golden binary conformance fixtures,
  `proptest` decoder fuzzing, `cargo-fuzz` targets, and synthetic benchmark
  example (`examples/bench_synthetic.rs`).

### Performance
- **Three-stream 4-way interleaved 12-bit alias-table rANS (`src/rans.rs`, `src/model.rs`, `SPEC.md`):**
  splits symbols into independent `price`, `command`, and `argument` streams,
  each carrying four interleaved state lanes (`lane = i & 3`) with Fabian
  Giesen's deterministic Vose/Walker alias slot mapping (`ryg_rans`). Every
  decoder bucket packs into one 8-byte `u64` inside a single reusable
  `DecodeArena` for branchless O(1) decoding and branchless 16-bit
  renormalization; encoding runs 4-wide `encode_quad` with `ceil(2^63 / freq)`
  reciprocal multiplication, `u64`-packed renorm writes, and a hybrid
  `EncodeArena` (direct O(1) remap for hot contexts `>= 1,024` hits, compact
  sorted spans for cold contexts).
- **Adaptive 3-tier `Grid` & broadword `select64` (`src/levels.rs`):**
  Sebastiano Vigna's safe SWAR `select_in_word` plus a 3-tier active-level
  bitmap (`Flat` `<= 512` ticks with zero summary overhead, cache-line-resident
  8-word `Blocked` counts for `513..=16,384` ticks, and 2-level non-empty +
  Fenwick binary-lifting tree for wide grids up to `2^20` ticks).
- **Pass-1 → Pass-2 in-place `price_plan` & precomputed context indexing (`src/levels.rs`, `src/model.rs`):**
  Pass 1 (`Trainer`) packs per-row price codes and grid flags into the unused
  `EncodeBuffers::price_symbols` slot (0 extra RAM) so Pass 2 (`Writer<true>`)
  skips all `Grid` maintenance while overwriting `price_symbols` in place; Pass 2
  also precomputes `index_command` and `arg_context_base` once per row.
- **SIMD scaling/decoding & fast Arrow/metadata paths (`src/codec.rs`, `src/meta.rs`, `src/part.rs`, `src/workers.rs`):**
  `fearless_simd` fused single-pass decimal validation/scaling and float decode,
  direct slice `.fill()` frame expansion, short-circuit `build_frames`,
  `strength_reduce::StrengthReducedU64` clock period division, flat single-buffer
  `meta::grouped` with two-stage probe-then-level-8 mode selection, direct
  `arrow-buffer` `StringArray::try_new` + 3-byte `parse_side_utf8` + periodic
  `is_constant_utf8`, and a lock-free `crossbeam-channel` bounded MPMC worker
  pool preserving exact emit order and bounded in-flight memory.
- Golden binary conformance fixtures in `tests/fixtures/` cover both draft
  wire versions (`SPEC.md`).

### Compression
- **Deterministic MDL context clustering & zero-bit constant contexts (`src/cluster.rs`, `src/model.rs`, `src/rans.rs`, `SPEC.md`):**
  merges sparse contexts per family (`price`, `command`, `argument`) using pure-integer
  Q16 `log2` MDL cost criteria, routes single-symbol contexts to zero-bit constant
  mappings outside the rANS streams, quantizes cluster frequencies with deterministic
  128-bit Padé integer KL ratios (`quantize_kl_into`), and compacts sparse alias
  tables to `n_active.next_power_of_two()` buckets by packing `primary_sym` into the
  unused top 8 bits of each 8-byte decoder bucket — shrinking the decode table working
  set and cutting total 15.8M-row archive size by **4.55%** (`31.20 MB → 29.78 MB` at
  `524k`, `29.96 MB → 29.32 MB` with `--single`) while also speeding up decoding.
- **Wider direct price symbols, inactive-level ranks & bucket-sorted vocabulary (`src/levels.rs`, `src/model.rs`):**
  widens direct price codes to `SMALL_PRICE = 64` with 1 leading mantissa bit,
  replaces positive price offsets (`code % 4 == 3`) with `Grid::select_inactive`
  ranks across all three `Grid` tiers (`Flat`, `Blocked`, and `Fenwick` binary
  lifting), and sorts vocabulary entries ascending within equal-code-length buckets
  (`32..40, 40..48, ...`) for tighter Pcodec dictionary storage at identical symbol
  code lengths.
- **Adaptive frame metadata predictors (`src/meta.rs`):**
  adds centered grid-PLL and step-PLL timestamp modes, separate snapshot + causal
  Hawkes / 1-sided Markov side-count modes, `dt_group`-conditioned first-differenced
  latency mode, and `dseq - (bids + asks)` sequence residual mode selected per block
  via two-stage probing.
- **Automatic lossless Top-N Snapshot-Diff (`BODY_FLAG_SNAPSHOT_DIFF`, `src/codec.rs`, `src/levels.rs`, `src/meta.rs`, `SPEC.md`):**
  automatically detects periodic Top-N snapshot feeds (e.g. Binance `depth20@100ms`,
  Deribit `book.20.100ms`), encodes only changed levels between consecutive frames
  while preserving exact row order, per-frame side counts, and live `BookBbo` — cutting
  periodic snapshot archive sizes by **2.1×–4.0×** vs Parquet + Zstd-12 (**−75.0%**
  on Binance spot `depth20@100ms`, **−52.5%** on Deribit `book.20.100ms`).
- **Short-block MDL defaults, compact sub-tables & 0-byte empty rANS lanes (`src/cluster.rs`, `src/model.rs`, `src/rans.rs`, `src/meta.rs`):**
  adds per-family default rANS clusters (`default_clusters: [u16; 3]`) with true-cost
  MDL merging and rare singleton/context absorption, switches small `dict`/`freq`/`meta`
  sub-tables to compact LEB128 varints when shorter than Pcodec, and omits empty rANS
  lanes (0 bytes instead of 16 bytes) — shrinking short-segment `freq` tables **3.9×**
  and total 76-segment multi-exchange size by **−60.1%** vs Parquet + Zstd-12.
- **18-decimal precision, exact integer ticks & Arrow string/decimal types (`src/codec.rs`, `src/part.rs`, `src/lib.rs`):**
  expands decimal scaling to `0..=18` (`MAX_TICKS = 10^18`), adds zero-float
  `TicksBookSlice` / `DecodedTicksBook` / `encode_ticks*` / `decode_ticks*` core APIs,
  and supports Arrow `Int64`, `UInt64`, `Decimal128(p, s)` (`s in 0..=18`), `Utf8View`,
  and `LargeUtf8` columns natively across Rust, CLI, and Python.
- **Multi-symbol / multi-exchange seekable `LOBP`/`LOBZ` archives (`PART_FLAG_MULTI_BOOK`, `LOBX_EXT_SYMBOLS`, `src/part.rs`, `src/lib.rs`, `src/main.rs`, `python/`):**
  packs multi-symbol and multi-exchange tables in one pass with independent per-book
  price grids, decimal scales, metadata predictors, and Snapshot-Diff selection sharing
  one dictionary and clustered rANS model in O(1) RAM while preserving exact interleaved
  row order; appends a `LOBX` symbol footer index for O(1) part skipping via
  `Options::{decode_filtered, decode_events_filtered, decode_meta_filtered}`, CLI
  `--symbol`, and Python `lobz.scan(..., symbol=...)` / `lobz.info(...)["symbols"]`.
- **Single-pass container verification & SIMD/normalization optimizations (`src/lib.rs`, `src/part.rs`, `src/levels.rs`, `src/codec.rs`, `src/workers.rs`, `python/`):**
  streams `Options::verify` in a single pass via `part::verify_part` + `Hasher::combine`
  across both single-book and multi-book parts (including `Decimal128` bounds and
  `LOBX` symbol-index verification), folds per-part CRC32 in O(1) during `encode_with_mode`,
  recycles `Vec<BookEvent>` across workers in `decode_events`, dispatches `levels::transfer`
  and `transfer_snapshot_diff` via `fearless_simd` on x86/x86_64, uses direct SIMD
  `f64↔u64` conversions, zero-copy sorted `filter_time_range`, and fast Polars
  `Utf8View`/`LargeUtf8` normalization.
