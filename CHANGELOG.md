# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added
- Standalone `lobz` Rust crate and CLI (Edition 2024, `#![forbid(unsafe_code)]`, dual `MIT OR Apache-2.0`).
- Self-contained 3-stream 4-way interleaved 12-bit alias-table rANS entropy coder
  (`src/rans.rs`) with deterministic integer frequency quantization and exact
  sentinel EOF validation.
- Arrow-free core L2 codec (`lobz::core::{encode_book, decode_book}`) with
  `LOBC` v1 checksummed framing (`--no-default-features` depends only on `pco`,
  `crc32fast`, `fearless_simd`, and `strength_reduce`).
- Versioned `LOBP` v1 parts and `LOBZ` v1 seekable containers with an embedded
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
- Golden binary conformance fixtures in `tests/fixtures/` updated to match the
  Draft v1 wire specification (`SPEC.md`).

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
