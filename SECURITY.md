# Security Policy

## Decoder Hardening (v1.0)

Because `lobz` parses binary archive files that may originate from untrusted
storage or third-party market-data feeds, every v1.0 decoder path fails closed
(returns an error without panicking) and enforces the following invariants:

### 1. Memory Safety & `unsafe` Isolation

- **Zero `unsafe` in core, container, and CLI:** `Cargo.toml`
  (`unsafe_code = "forbid"`), `src/lib.rs` (`#![forbid(unsafe_code)]`), and
  `src/main.rs` (`#![forbid(unsafe_code)]`) statically forbid `unsafe` across
  the entire core codec, Arrow container layer, and CLI binary, including
  portable SIMD acceleration via `fearless_simd`.
- **Isolated Arrow C-FFI boundary (`python/`):** The separate Python extension
  crate (`python/Cargo.toml`) enforces `unsafe_op_in_unsafe_fn = "forbid"`,
  `clippy::undocumented_unsafe_blocks = "deny"`, and `#![deny(unsafe_code)]` in
  `python/src/lib.rs`. All Arrow `PyCapsule` C Data / Stream Interface FFI is
  confined to `python/src/capsule.rs`, where every `unsafe` block carries an
  explicit `// SAFETY:` justification and capsule destructors wrap Rust drops
  in `std::panic::catch_unwind`.

### 2. Pre-Allocation Bounds & Decompression-Bomb Protection

- **Caller budgets (`Options::rows`, `Options::max_bytes`, `max_rows`,
  `max_seed_levels`):**
  - `Options` validation requires `workers >= 1`, `rows in 1..=i32::MAX`, and
    `max_bytes in 1..=u32::MAX`.
  - Every `LOBP` part read rejects compressed payloads of length `0` or
    `> max_bytes` before reading into memory.
  - Every `LOBC` and `LOBP` decode rejects `rows == 0`, `rows > i32::MAX`, or
    `rows > max_rows` before allocating column or predictor buffers.
  - `LOBX` footer indices are capped at `MAX_FOOTER_BYTES = 64 MiB`
    (`64 << 20`), with `4 + 32 * part_count <= footer_len`,
    `sym_count <= remaining_ext_bytes / 4` (and
    `remaining_ext_bytes >= 4 * sym_count + 2 * part_count` when
    `sym_count > 1`), and per-part symbol counts bounded to
    `<= min(sym_count, remaining_ext_bytes)`.
- **Price grid & `ptable_bytes` bounds:**
  - Decoded price grids are capped at `MAX_PRICE_SPAN = 2^20` (`1_048_576`)
    tick slots.
  - When `BODY_FLAG_PRICE_TABLE` is set, `price_span` is tightly bounded to
    `price_span <= rows` (unseeded) or `price_span <= rows + bid_count + ask_count`
    (seeded; checked initially against `min(rows + MAX_SEED_LEVELS, MAX_PRICE_SPAN)`
    and `rows + max_seed_levels` before parsing `seed_bytes`).
  - `compact_u32_fixed` and `compact_u64_fixed` decode `Tag 0x00` constant
    lanes with **zero allocation**, so `ptable_bytes` validates
    `price_lo + (gap + 1) * (price_span - 1) <= 10^18 - 1` in `i128` before
    reserving `price_table` memory. `Tag 0x01` pre-checks remaining byte length
    `>= expected_len` before reserving, and `Tag 0x02` enforces
    `FileDecompressor::n_hint() == expected_len`.
- **Book seed (`seed_bytes`) bounds:**
  - Each book's embedded resting seed is strictly bounded to
    `1 <= bid_count + ask_count <= MAX_SEED_LEVELS = 65_536` (`1 << 16`), with
    `bid_count <= price_span`, `ask_count <= price_span`, and caller-supplied
    `max_seed_levels` enforced in `decode_book_seed`.
  - `Tag 0x00` constant `slot_gaps` and `qtys` are range-validated in `u128`
    (`first_slot + (gap + 1) * (count - 1) < price_span` and `1 <= q < 10^18`)
    with **zero allocation** before reserving seed vectors.
  - Every `LOBP` decode, verify, event, metadata, and seed path enforces a
    cumulative auxiliary budget of `Options::max_bytes` across all books in a
    part, deducting each book's `price_table` (`price_span * 8` bytes when
    `BODY_FLAG_PRICE_TABLE` is set) and resting seed (`(bid_count + ask_count)
    * 16` bytes when `BODY_FLAG_BOOK_SEED` is set) via checked arithmetic
    before decoding lanes or reserving buffers, returning `Error::LimitExceeded`
    before allocation on crafted constant-lane (`Tag 0x00`) or Pcodec
    (`Tag 0x02`) multi-book bombs.
- **Side columns (`side_bytes`) & symbol-filtered output budgets:**
  - Full-part Arrow `decode` and `verify_part` charge logical expanded Arrow
    column bytes against `Options::max_bytes` before allocating output arrays
    (fixed-width columns, expanded book-key strings, null validity bitmaps, and
    variable-width `Utf8`/`LargeUtf8`/`Utf8View`/`Binary` offsets/views + data
    buffers).
  - Symbol-filtered Arrow reads (`decode_filtered`) charge fixed-width columns,
    book-key strings, null bitmaps, and variable-width side columns strictly
    for matching `out_rows` (computing `out_data_bytes` via `row_keep` before
    allocating Arrow buffers). Crafted constant (`Tag 0x00`) or dictionary
    (`Tag 0x01`) string/binary zip bombs fail with `LimitExceeded` before
    output allocation while filtered-out symbols do not consume output budget.
  - `Utf8` and `Binary` side columns enforce `total_data_bytes <= i32::MAX`
    (preventing 32-bit Arrow offset overflow); `Tag 0x00` constant lanes
    validate `len * n == total_data_bytes` and UTF-8 on the single borrowed
    wire slice with zero allocation before charging output bytes.
  - `Decimal128` core columns (`price`/`qty`, `1 <= precision <= 38`,
    `0 <= scale <= min(precision, 18)`) enforce exact scale matching and
    `|v| < min(10^precision, 10^18)` across `encode`, `decode`, and
    `verify_part`.
    `Decimal128` side columns validate Arrow precision/scale rules and enforce
    `|v| < 10^precision` across all payload tags (`0`, `1`, `2`), with
    zero-allocation validation on `Tag 0x00` constant lanes.
- **Vocabulary, frame metadata & rANS tables:**
  - Quantity dictionaries (`dict_bytes`) are bounded to
    `min(2^20, 2 * effective_rows / 16)` entries strictly in `1..2^20`.
  - Frame metadata enforces `frame_count <= rows`, causal bucket sums equal to
    `frame_count`, `sum(bids + asks) == rows`, and snapshot-diff total rows
    `<= rows`.
  - Clustered rANS frequency headers enforce `n_clusters <= 17,376`, active
    symbol counts `2..=256`, strictly increasing symbols in `0..=255`, and
    strictly positive frequencies summing to `4096`.

### 3. End-to-End Integrity & Strict Wire Validation

- **CRC-32 everywhere:** Every `LOBC` block, every `LOBP` part, and every
  `LOBZ` container (`file_crc32` over `[0..file_len-4]`) is protected by IEEE
  CRC-32. Whole-file reads and `verify` validate both container and per-part
  checksums.
- **Exact rANS & bit-tape termination:** All three 4-way interleaved rANS
  streams (`price_ans`, `cmd_ans`, `arg_ans`) enforce initial lane states
  `>= RANS_L` (`65536`), even lengths `>= 16` (or `0` when empty), exact
  termination at `states == [RANS_L; 4]` with zero remaining words, exact
  consumption of all `tail_bits`, zero non-canonical literal padding bits, and
  zero trailing bytes across every section.
- **Strict reserved-bit & schema enforcement:** Non-zero reserved header bytes
  or flag bits (`LOBZ`, `LOBP`, `LOBC`, `core_body`, `seed_flags`,
  `core_null_mask`), mutually exclusive flags
  (`BODY_FLAG_SNAPSHOT_DIFF | BODY_FLAG_BOOK_SEED`), unknown tags, non-zero
  packed bitmap padding bits, null values in non-nullable Arrow columns,
  non-contiguous `LOBX` offsets, footer/part metadata mismatches, and
  cross-part Arrow schema drift all fail closed cleanly.

### 4. Crash-Safe `salvage` Fail-Closed Guarantees

`Options::salvage` recovers the longest valid prefix of a truncated or
partially corrupted `LOBZ` v1 container without weakening safety checks:

- Strictly validates the 8-byte `LOBZ` header (rejecting standalone `LOBP`,
  unsupported versions, and non-zero reserved flags).
- Walks length-prefixed `LOBP` parts from byte `8`, requiring at least
  `4 + MIN_LOBP_LEN` (`40` bytes, `MIN_LOBP_LEN = 36`), inline `"LOBP"` magic,
  and in-bounds `part_len`.
- **No silent drops from tight budgets:** If a part exceeds caller-configured
  `Options::rows` or `Options::max_bytes` (either on `part_len > max_bytes` or
  during `part::verify_part`), `salvage` propagates `Error::LimitExceeded`
  immediately rather than treating the part as corrupt and truncating valid
  data.
- **Full verification & schema consistency:** Every candidate part must pass
  full `part::verify_part` (CRC-32, schema, logical byte budget, side columns,
  metadata, decimal bounds, dictionary, full rANS decode, and EOF sentinels)
  and match the Arrow schema of the first recovered part before being written
  to the salvaged stream.
- **Atomic failure on empty prefix:** If zero valid parts can be recovered,
  `salvage` returns `Error::CorruptData` with zero bytes written to the output
  writer.

### 5. Property-Based (`proptest`) & Continuous Fuzzing (`cargo-fuzz`) Coverage

- **`proptest` suites (`tests/core_api.rs`, `tests/container_api.rs`):**
  - `prop_valid_books_roundtrip_bit_exact`: verifies bit-exact round-trip of
    generated order-book streams across `EncodeMode::Optimal` and
    `EncodeMode::Fast` (`decode_book`, `decode_events_with`, `decode_meta`).
  - `prop_arbitrary_bytes_never_panic_core_decoder`: feeds arbitrary byte
    slices into `decode_book`, `decode_ticks`, `decode_book_seed`,
    `decode_events`, `decode_events_with_bbo`, `decode_events_with_seed`, and
    `decode_meta`.
  - `prop_arbitrary_bytes_never_panic_container_apis`: feeds arbitrary byte
    slices into `inspect`, `verify`, `decode`, `decode_range`, `decode_events`,
    `decode_events_range`, `decode_meta`, `decode_meta_range`,
    `decode_filtered`, `decode_events_filtered`, `decode_meta_filtered`,
    `decode_seed_filtered`, `decode_events_with_bbo_filtered`,
    `decode_events_with_book_filtered`, and `salvage`.
- **`cargo-fuzz` (`libFuzzer`) targets under `fuzz/`:**
  - `fuzz/fuzz_targets/decode_core.rs`: exercises `decode_book`,
    `decode_ticks`, `decode_events_with_bbo`, `decode_events_with_seed`,
    `decode_book_seed`, and `decode_meta` under bounded row and seed ceilings
    (`MAX_ROWS = 65_536`, `MAX_SEED_LEVELS = 65_536`).
  - `fuzz/fuzz_targets/decode_container.rs`: exercises `inspect`, `verify`,
    `decode`, `decode_range`, `decode_filtered`, `decode_events_filtered`,
    `decode_events_with_bbo_filtered` (with and without symbol filter),
    `decode_seed_filtered` (with and without symbol filter),
    `decode_meta_filtered`, and `salvage` under bounded budgets
    (`rows = 65_536`, `max_bytes = 4 MiB`).
- Deterministic adversarial tests in `src/codec.rs`, `tests/core_api.rs`,
  `tests/container_api.rs`, and `tests/cli.rs` additionally pin bit flips,
  truncation, trailing bytes, reserved and mutually exclusive flags, constant
  `Tag 0x00` overflow/zip-bomb cases, `Decimal128` precision bounds,
  symbol-filtered budgets, and `salvage` limit propagation.

## Reporting a Vulnerability

If you discover a panic, unbounded allocation (decompression bomb), integer
overflow, or silent data corruption bug when decoding crafted input, please
report it privately with a minimal reproducing byte sequence before opening a
public issue.
