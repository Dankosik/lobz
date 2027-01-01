# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added
- Standalone `lobz` Rust crate and CLI (Edition 2024, `#![forbid(unsafe_code)]`, dual `MIT OR Apache-2.0`).
- Self-contained 12-bit rANS entropy coder (`src/rans.rs`) with deterministic
  integer frequency quantization and exact sentinel EOF validation.
- Arrow-free core L2 codec (`lobz::core::{encode_book, decode_book}`) with
  `LOBC` v1 checksummed framing (`--no-default-features` depends only on `pco`
  and `crc32fast`).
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
- **Hybrid 12-bit rANS `DecodeModel` (`src/rans.rs`):** inline branchless CDF
  scan for small alphabets (`<= 16` symbols, covering all command contexts with
  zero heap allocation) and lazy promotion from compact binary-search CDF to a
  4 KiB O(1) LUT only on hot larger alphabets (`>= 32` hits), plus reusable
  `DecodeBuffers` inside `Scratch`.
- **Branchless rANS encoding (`src/rans.rs`):** uniform `ceil(2^63 / freq)`
  reciprocal multiplication for all `freq in 1..=4095` (eliminating the
  `freq == 1` branch) and direct byte emission into the output buffer without an
  intermediate `Vec<u16>`.
- **Direct family-split `EncodeBuffers` & typed `Stream` dispatch (`src/model.rs`):**
  8-bin rows for the 12,288 command contexts (cutting model memory ~6× with zero
  slot indirection), touched-list resets across reused `Scratch` calls,
  `TRAIN_ONLY` fast path skipping unused price-context work during Pass 1, and
  `cmd_costs` + `min_arg_cost` pruning during Pass 2 candidate search.
- **Wide-grid scaling & predictor hot paths (`src/levels.rs`, `src/codec.rs`):**
  lazy 2-tier bitmap `Summary` (`nonempty` / `blocks` / `super_blocks`) and
  fast `select_in_word` for sparse/wide grids up to `2^20` ticks, adaptive
  `DenseLevels` vs `SparseLevels` pool, unindexed `Lots` on decode (skipping the
  hash table allocation and writes), compact `DictIndex::{Empty, U16, U32}`
  vocabulary lookup, `choice` probe guards (`value >= 15` / `>= 31`), and
  division-free 2-adic odd-inverse price tick indexing.
- All optimizations preserve **100% byte-for-byte wire compatibility** with
  existing `LOBC`, `LOBP`, and `LOBZ` v1 streams and golden conformance fixtures.
