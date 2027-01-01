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
- `lobz` CLI with `pack`, `unpack` (including `--from-ts` / `--to-ts` slicing),
  `info`, and `verify` subcommands.
- Draft wire specification (`SPEC.md`), golden binary conformance fixtures,
  `proptest` decoder fuzzing, `cargo-fuzz` targets, and synthetic benchmark
  example (`examples/bench_synthetic.rs`).
