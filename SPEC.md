# lobz Binary Format Specification (v1.0: `LOBZ` v1, `LOBP`/`LOBC` v1 & v2)

This document specifies the exact wire representation for **LOBZ v1** seekable
multi-part containers (with the **LOBX** time-range and symbol footer index),
**LOBP** standalone Apache Arrow parts (v1 & v2), and **LOBC** standalone
Arrow-free core blocks (v1 & v2).

The reader accepts **both** v1 and v2 for standalone **LOBC** core blocks and
**LOBP** Arrow parts. The writer selects the block/part version by encoding mode:

| Encoding mode | Version byte | `LOBC` flags | `LOBP` flags (allowed bitmask) |
| --- | ---: | ---: | --- |
| `Optimal` (default, 2-pass, history-aware) | `2` | `0x80` | `0x80` \| optional `0x01` (`MULTI_BOOK`) \| optional `0x02` (`SIDE_COLUMNS`) → `{0x80, 0x81, 0x82, 0x83}` |
| `Fast` (1-pass, v1 wire compatible) | `1` | `0x00` | `0x00` \| optional `0x01` (`MULTI_BOOK`) \| optional `0x02` (`SIDE_COLUMNS`) → `{0x00, 0x01, 0x02, 0x03}` |

Bit 7 (`0x80`, `EXTENDED_CONTEXTS`) selects the v2 history-aware 22,752-context
layout, v2 metadata modes, and optional `0xd1` decimal tails; it MUST be set
**iff** `version == 2`. Bit 0 (`0x01`, `PART_FLAG_MULTI_BOOK`) and bit 1
(`0x02`, `PART_FLAG_SIDE_COLUMNS`) are defined only for `LOBP`. Decoders MUST
reject all other version and flag combinations (including `version == 2` without
bit 7, `version == 1` with bit 7, or any reserved bit `2..=6`). Both reserved
header bytes `[6..8]` MUST be zero.

Here v1 includes the `cfd1f4a` wire layout (`body_flags` + `PART_FLAG_MULTI_BOOK`)
plus the orthogonal v1.0 additive flags (`BODY_FLAG_BOOK_SEED`,
`BODY_FLAG_PRICE_TABLE`, `PART_FLAG_SIDE_COLUMNS`, `CONTAINER_FLAG_SEEDED`).
Plain `Fast` blocks without those new features are 100% byte-for-byte compatible
with `cfd1f4a` v1 readers. Readers supporting only v1 cannot open v2 (`Optimal`)
parts or blocks.

The **LOBZ v1** seekable container (`CONTAINER_VERSION = 1`) and its **LOBX**
time-range/symbol footer retain their v1 outer layout in both modes. Each
enclosed `LOBP` part carries its own version byte (`1` or `2`; mixed-version
parts are valid). `FileInfo.version` reports the stored `LOBP` version (`1` or
`2`) for `Format::Single` and the outer `LOBZ` version (`1`) for `Format::Blocked`.

## Stability & Compatibility Guarantee

- **Frozen 1.0 release wire layouts:** The binary layouts, flag definitions,
  encoding tags, and validation invariants in this specification are frozen for
  `CONTAINER_VERSION = 1` and `PART_VERSION = CORE_VERSION = 2` (with full v1
  read support and `EncodeMode::Fast` v1 write support).
- **Version bumps:** Any backwards-incompatible wire change MUST increment the
  major format version byte of the affected layer.
- **Reserved bits and future extensions:** Every reserved header byte and
  reserved flag bit MUST be written as `0` by compliant encoders. Decoders MUST
  fail closed (return an error without panicking) on any non-zero reserved bit,
  unknown future flag, mutually exclusive flag combination, unknown extension
  tag, or unknown encoding tag.
- **Dual-version decoding:** Decoders inspect the version byte of every `LOBC`
  block and `LOBP` part independently and decode both v1 and v2 payloads
  losslessly, including mixed-version `LOBZ` containers and reused `Scratch`
  buffers.

### Common Conventions & Primitive Encodings

- **Byte order:** All multi-byte integers are **little-endian** unless
  explicitly stated otherwise.
- **Checksums:** All checksums use **CRC-32 (IEEE 802.3 / `crc32fast`)**.
- **Unsigned varints (`varint`):** Unsigned LEB128 (7 payload bits per byte,
  MSB continuation bit `0x80`, up to 10 bytes with the 10th byte `<= 1` so the
  value never overflows `u64`; encoders emit minimal form).
- **Signed zigzag (`zigzag(v)`):** `((v << 1) ^ (v >> 63)) as u64`, inverted
  via `((x >> 1) as i64) ^ -((x & 1) as i64)`.
- **Fail-closed decoding:** A compliant decoder MUST fail closed (return an
  error without panicking) on any truncated stream, checksum mismatch,
  unsupported version, non-zero reserved flag/byte, mutually exclusive flag
  combination, out-of-range count or index, arithmetic overflow, invalid UTF-8,
  non-canonical trailing padding bits, or unconsumed trailing byte.

---

## 1. Container Layer: `LOBZ` v1 (`Format::Blocked`, `.lobz`)

A `LOBZ` v1 file stores one or more independent `LOBP` parts sequentially,
followed by a `LOBX` seekable footer index and a whole-file CRC-32 checksum.
Encoders write the file in a single forward streaming pass without seeking.

```
+-------------------------------------------------------------+
| Magic: "LOBZ" (4 B, [0..4])                                 |
| Version: 1 (u8, [4])                                        |
| Flags: u8 ([5]):                                            |
|   bit 0 (0x01) = CONTAINER_FLAG_SEEDED                      |
|   bits 1..=7   = reserved, MUST be 0                        |
| Reserved: 0 (u16 LE, [6..8], MUST be 0)                     |
+-------------------------------------------------------------+
| Part 0:                                                     |
|   part_len:   u32 LE (>= 1; >= 36 for valid LOBP)           |
|   part_bytes: [u8; part_len]    (complete LOBP v1/v2 part)  |
+-------------------------------------------------------------+
| ...                                                         |
| Part K-1:                                                   |
|   part_len:   u32 LE                                        |
|   part_bytes: [u8; part_len]                                |
+-------------------------------------------------------------+
| LOBX Footer Index (footer_len bytes):                       |
|   part_count: u32 LE (K >= 1)                               |
|   For i in 0..K (32 bytes each):                            |
|     offset: u64 LE   (byte offset of part_bytes from 0)     |
|     len:    u32 LE   (== part_len, > 0)                     |
|     rows:   u32 LE   (== part header rows, > 0)             |
|     min_ts: i64 LE   (== part header min_ts)                |
|     max_ts: i64 LE   (== part header max_ts, >= min_ts)     |
|   Optional Symbol Index Extension (when schema has `symbol`)|
|     ext_tag:   u8 (== 1, LOBX_EXT_SYMBOLS)                  |
|     sym_count: u32 LE (1 <= S <= remaining_ext_bytes / 4;   |
|                        if S > 1, remaining_ext_bytes >=     |
|                        4 * S + 2 * K)                       |
|     For s in 0..S:                                          |
|       sym_len: u32 LE, sym_utf8: [u8; sym_len] (distinct)   |
|     If S > 1, for i in 0..K:                                |
|       k: varint (1..=S)                                     |
|       k strictly increasing symbol IDs in 0..S:             |
|         first_id: varint, then (id[j] - id[j-1] - 1)        |
+-------------------------------------------------------------+
| Footer Trailer (12 bytes, [file_len-12..file_len]):         |
|   footer_len:   u32 LE  (36 <= footer_len <= 64 MiB,        |
|                          and 4 + 32*K <= footer_len)        |
|   footer_magic: "LOBX" (4 B)                                |
|   file_crc32:   u32 LE  (CRC-32 over bytes [0..file_len-4]) |
+-------------------------------------------------------------+
```

### Container Invariants

1. `version` MUST equal `1`; `flags & !CONTAINER_FLAG_SEEDED` MUST be `0`;
   `reserved` MUST be `0`.
2. **`CONTAINER_FLAG_SEEDED` (`1 << 0`):** Indicates the container was written
   with automatic cross-part book seeding (`Options::seed = true`), embedding
   per-book starting resting states (`BODY_FLAG_BOOK_SEED`) into `LOBP` parts
   where a book is non-empty and does not start a fresh snapshot frame. This
   enables O(1) mid-file top-of-book (BBO) and full resting book reconstruction
   without replaying earlier parts.
3. `part_count >= 1`, `36 <= footer_len <= 64 MiB` (`64 << 20`),
   `4 + 32 * K <= footer_len`, and `footer_start = file_len - 12 - footer_len > 8`.
4. Index entries MUST contiguously cover `[8 .. footer_start]`:
   - For part `0`: `offset[0] == 8 + 4 = 12`.
   - For part `i > 0`: `offset[i] == offset[i-1] + len[i-1] + 4`.
   - After part `K-1`: `offset[K-1] + len[K-1] == footer_start`.
5. The inline `u32 LE` `part_len` stored at `offset[i] - 4` MUST equal `len[i]`.
6. Every part's decoded `rows`, `min_ts`, `max_ts`, and deduplicated `symbol`
   set (when `LOBX_EXT_SYMBOLS` is present) MUST equal its `LOBX` index entry,
   and all parts MUST share the identical Arrow schema.
7. When `footer_len > 4 + 32 * K`, the remaining bytes MUST form a complete
   `LOBX_EXT_SYMBOLS` (`ext_tag == 1`) extension with valid distinct UTF-8
   symbols and zero trailing bytes. Any other `ext_tag` fails closed. When
   `sym_count == 1`, per-part ID lists are omitted and every part implicitly
   contains symbol `0`.
8. **Whole-file read / `verify`:** Whole-file decoders (`decode`,
   `decode_events`, `decode_meta`) and `verify` MUST validate `file_crc32` over
   bytes `[0 .. file_len - 4]` (in `verify`, computed in a single streaming pass
   via CRC-32 combination of each verified part), in addition to every part's
   own CRC-32.
9. **Indexed range / symbol / seed reads (`decode_range`, `decode_filtered`,
   `decode_events_range`, `decode_events_filtered`, `decode_meta_range`,
   `decode_meta_filtered`, `decode_seed_filtered`,
   `decode_events_with_book_filtered`, `decode_events_with_bbo_filtered`):**
   Seek to the 12-byte trailer to load `LOBX` in O(1), prune non-overlapping
   parts via `Seek`, verify each selected part's inline `part_len`, part
   CRC-32, footer entry consistency, symbol consistency, and cross-part schema
   equality, and emit only matching rows/events/seeds.
10. **Prefix-recovery (`salvage`) structural guarantee:** Because `LOBZ` v1
    writes an 8-byte header followed by length-prefixed, completely
    self-contained `LOBP` v1 parts (`part_len: u32 LE` + `part_bytes`), any
    container truncated mid-part, missing its `LOBX` footer, or corrupted at
    offset `X` retains a self-delimiting valid prefix of every complete `LOBP`
    part ending at or before `X`. `Options::salvage` validates the 8-byte
    `LOBZ` header, scans sequentially from byte `8` requiring at least
    `4 + MIN_LOBP_LEN` (`40` bytes, `MIN_LOBP_LEN = 36`), inline `"LOBP"` magic,
    and full per-part verification (`verify_part` + cross-part schema equality),
    propagates `LimitExceeded` if caller budgets are too tight rather than
    silently dropping valid parts, fails with zero bytes written if no valid
    part is recovered, and emits a freshly indexed `LOBZ` v1 file with rebuilt
    `LOBX` (+ `LOBX_EXT_SYMBOLS`) and `file_crc32` preserving
    `CONTAINER_FLAG_SEEDED`.

---

## 2. Arrow Part Layer: `LOBP` (`Format::Single`, `.lobp`)

Each `LOBP` part (v1 or v2) is completely self-contained (no cross-part
dictionary, rANS model, or mandatory order-book state; optional resting seeds
are embedded directly inside the part's core payload).

```
[0..4]     magic:        "LOBP" (4 B)
[4]        version:      1 or 2 (u8)
[5]        flags:        u8:
                           bit 0 (0x01) = PART_FLAG_MULTI_BOOK
                           bit 1 (0x02) = PART_FLAG_SIDE_COLUMNS
                           bits 2..=6   = reserved, MUST be 0
                           bit 7 (0x80) = EXTENDED_CONTEXTS (MUST be 1 iff version == 2)
[6..8]     reserved:     0 (u16 LE, MUST be 0)
[8..12]    rows:         u32 LE (1..=i32::MAX)
[12..20]   min_ts:       i64 LE (minimum primary timestamp in this part)
[20..28]   max_ts:       i64 LE (maximum primary timestamp in this part, >= min_ts)
[28..32]   schema_len:   u32 LE
[32..]     schema_ipc:   [u8; schema_len] (Arrow IPC MetadataV5 Schema message)
           [If flags & PART_FLAG_MULTI_BOOK == 0 (single-book):]
             constants:  For each book-key string column in schema field order:
                           len: u32 LE, utf8_bytes: [u8; len]
           [If flags & PART_FLAG_MULTI_BOOK != 0 (multi-book, num_books >= 2):]
             book_strings: See Section 2.1
           [If flags & PART_FLAG_SIDE_COLUMNS != 0:]
             side_len:   u32 LE (>= 1)
             side_bytes: [u8; side_len]   (See Section 2.2)
           [If flags & PART_FLAG_MULTI_BOOK == 0:]
             core_body:  See Section 4
           [If flags & PART_FLAG_MULTI_BOOK != 0:]
             multi_body: See Section 4.6
[end-4..]  part_crc32:   u32 LE (CRC-32 over bytes [0..end-4])
```

Encoders verify that `schema_ipc` round-trips identically through Arrow IPC
decoding (`try_schema_from_ipc_buffer(&schema_ipc) == schema`). Decoders MUST
reject `PART_FLAG_SIDE_COLUMNS == 0` whenever the schema contains one or more
typed side columns, MUST reject `PART_FLAG_SIDE_COLUMNS != 0` whenever the
schema contains neither typed side columns nor any nullable optional core
column, and MUST reject `side_len == 0` when `PART_FLAG_SIDE_COLUMNS != 0`.

### Supported Arrow Column Roles & Nullability Rules

A valid `LOBP` Arrow schema MUST have unique column names. `Layout::parse`
assigns roles in the following priority order (the first matching alias claims
each core role; any secondary alias column falls through to remaining columns):

1. **Required core columns (MUST have zero nulls on encode):**
   - **Primary timestamp:** `ts` or `timestamp` — `Int64` or
     `Timestamp(Second | Millisecond | Microsecond | Nanosecond, tz)`.
   - **Side:** `side` (`Utf8`, `LargeUtf8`, or `Utf8View`; every value MUST be
     `"bid"` or `"ask"`) or `side_is_bid` (`Boolean`; `true` = bid,
     `false` = ask).
   - **Price:** `price` — `Float64`, `Int64`, `UInt64`, or
     `Decimal128(precision, scale)` with `1 <= precision <= 38` and
     `0 <= scale <= min(precision, 18)`.
   - **Quantity:** `qty`, `size`, or `amount` — `Float64`, `Int64`, `UInt64`,
     or `Decimal128(precision, scale)` with `1 <= precision <= 38` and
     `0 <= scale <= min(precision, 18)`.
2. **Optional core columns (nullable per part):**
   - **Secondary timestamp:** `cts`, `local_timestamp`, or `receipt_timestamp`
     — `Int64` or `Timestamp(..)`. Defaults to primary timestamp when absent
     (and on null rows inside the core stream).
   - **Update ID:** `u` or `update_id` — `Int64` or `Timestamp(..)`. Defaults
     to `0`.
   - **Sequence number:** `seq` or `sequence_number` — `Int64` or
     `Timestamp(..)`. Defaults to `0`.
   - **Snapshot indicator:** `is_snapshot` — `Boolean`. Defaults to `false`.
   - **Nullability rule:** If all optional core columns in a part have zero
     nulls and no typed side columns exist, `PART_FLAG_SIDE_COLUMNS` is not set
     (zero wire overhead). Whenever any optional core column has `>= 1` null in
     a part, `PART_FLAG_SIDE_COLUMNS` is set, its bit in `core_null_mask` is
     set, its Arrow validity bitmap is stored in `side_bytes`, and the core
     stream carries the column's default placeholder value on null rows.
3. **Book-identity string key columns (`BOOK_KEY_NAMES`, MUST have zero nulls):**
   - `BOOK_KEY_NAMES = ["exchange", "symbol", "venue", "market", "instrument"]`,
     ordered by Arrow schema field index.
   - A column named `"symbol"` MUST have string type (`Utf8`, `LargeUtf8`, or
     `Utf8View`); any non-string `"symbol"` column fails with
     `UnsupportedSchema`.
   - Any of `"exchange"`, `"venue"`, `"market"`, or `"instrument"` with type
     `Utf8`, `LargeUtf8`, or `Utf8View` is treated as a book-key string column
     (if typed as a non-string supported side-column type, it falls through to
     typed side columns).
   - When every book-key string column is constant across all rows in a part
     (or there are none), the part uses single-book encoding
     (`PART_FLAG_MULTI_BOOK == 0`). When any book-key string column varies
     within a part, each distinct tuple of book-key values defines an
     independent logical book (`PART_FLAG_MULTI_BOOK` set, `num_books >= 2`).
4. **Typed side columns (arbitrary remaining column names; nullable per Arrow field):**
   - Supported Arrow types:
     - Signed integers: `Int8`, `Int16`, `Int32`, `Int64`
     - Unsigned integers: `UInt8`, `UInt16`, `UInt32`, `UInt64`
     - Floating-point (bit-exact via `.to_bits()`, preserving `-0.0`, `NaN`
       payloads, and `±inf`): `Float32`, `Float64`
     - `Boolean`
     - `Timestamp(Second | Millisecond | Microsecond | Nanosecond, tz)`
     - `Decimal128(precision, scale)` (any Arrow-valid precision `1..=38` and
       scale accepted by Arrow's `validate_decimal_precision_and_scale`)
     - Variable-length strings and bytes: `Utf8`, `LargeUtf8`, `Utf8View`,
       `Binary`
   - Any other Arrow data type fails closed with `UnsupportedSchema`.
   - Nullability rule: side columns may be all-valid, all-null, or mixed. If
     any null is decoded for a column whose Arrow schema field has
     `nullable == false`, decode and verify fail closed.

### 2.1 Multi-Book String Table (`book_strings`)

Present when `flags & PART_FLAG_MULTI_BOOK != 0` (requires at least one
book-key string column and at least one varying column with
`unique_count > 1`):

```
num_books: u32 LE (2 <= num_books <= rows)
For each book-key string column in schema field order:
  unique_count: u32 LE (1 <= unique_count <= num_books)
  For u in 0..unique_count:
    len: u32 LE, utf8_bytes: [u8; len]   (valid UTF-8)
  If unique_count > 1:
    map_tag: u8
      0 => identity mapping (requires unique_count == num_books; book b -> unique[b])
      1 => idx_len: u32 LE, compact_u32([u32; num_books]) with exact length
           num_books and every value < unique_count
```

### 2.2 Side Columns & Optional-Core Nullability (`side_bytes`)

Present when `flags & PART_FLAG_SIDE_COLUMNS != 0`, prefixed by
`side_len: u32 LE (>= 1)`:

```
core_null_mask: u8
  bit 0 (0x01) = CORE_NULL_CTS
  bit 1 (0x02) = CORE_NULL_U
  bit 2 (0x04) = CORE_NULL_SEQ
  bit 3 (0x08) = CORE_NULL_SNAP
  bits 4..=7   = reserved, MUST be 0

For each bit set in core_null_mask in bit order (CTS, U, SEQ, SNAP):
  validity_bitmap(rows, allow_all_valid = false)

For each typed side column in schema field order:
  validity_bitmap(rows, allow_all_valid = true)   -> non-null count n in 0..=rows
  If n > 0:
    value_payload(data_type, n)                   (only the n non-null values in row order)
```

Invariants on `side_bytes`:
- Each set bit in `core_null_mask` MUST correspond to an optional core column
  present in the schema with `field.is_nullable() == true`.
- If the schema has zero typed side columns, `core_null_mask` MUST be non-zero.
- Zero trailing bytes may remain after the final side column.

#### Validity Bitmaps (`validity_bitmap`)

```
tag: u8
  0 (AllValid):  (0 extra bytes; n = rows)
                 ALLOWED only when allow_all_valid == true; FORBIDDEN for core_null_mask.
  1 (AllNull):   (0 extra bytes; n = 0)
  2 (RawBitmap): non_null_count: u32 LE (1 <= non_null_count < rows)
                 bitmap:         [u8; ceil(rows / 8)] (LSB-first; bit (r%8) of byte (r/8))
                 Invariants: unused high bits of last byte (if rows % 8 != 0) MUST be 0;
                             popcount(bitmap) MUST equal non_null_count.
  3 (RleBitmap): non_null_count: u32 LE (1 <= non_null_count < rows)
                 first_valid:    u8 (0 or 1; > 1 fails closed)
                 run_count:      varint (2 <= run_count <= rows)
                 runs:           [varint; run_count] (alternating runs starting at first_valid;
                                 every run >= 1, sum(runs) == rows,
                                 sum of valid runs == non_null_count)
```

Any other validity tag (`>= 4`) fails closed.

#### Side Value Payloads (`value_payload`, for `n >= 1` non-null values)

1. **Primitives (`Int8`, `Int16`, `Int32`, `Int64`, `UInt8`, `UInt16`,
   `UInt32`, `UInt64`, `Float32`, `Float64`, and `Timestamp(*, tz)` stored as
   `i64`):** Let `W` be the native little-endian byte width (`1`, `2`, `4`, or
   `8`):
   - `tag = 0` (`Constant`): `val: [u8; W]` (repeated `n` times; floats match
     bit-identically via `.to_bits()`).
   - `tag = 1` (`Raw`): `[u8; n * W]` (`n` little-endian native values).
   - `tag = 2` (`Pcodec`): `pco_len: u32 LE`, `pco_bytes: [u8; pco_len]` —
     standalone Pcodec stream of native type `T` (`Int8`/`UInt8` use Pcodec
     8-bit mode `ChunkConfig::with_enable_8_bit(true)`). `n_hint` and decoded
     element count MUST equal `n` with zero trailing bytes. (Encoders consider
     Tag `2` when `n * W >= 16` and `4 + pco_len < n * W`.)
2. **`Decimal128(precision, scale)`:** Every decoded `i128` value `v` MUST
   satisfy `|v| < 10^precision`:
   - `tag = 0` (`Constant128`): `val: i128 LE` (16 bytes).
   - `tag = 1` (`Narrow64`): `Primitive(i64)` payload of length `n`,
     sign-extended to `i128`.
   - `tag = 2` (`Split128`): `Primitive(i64)` payload of length `n` for
     `hi = (v >> 64) as i64`, followed by `Primitive(u64)` payload of length `n`
     for `lo = v as u64`, recombined as `(i128::from(hi) << 64) | i128::from(lo)`.
3. **`Boolean`:**
   - `tag = 0` (`Constant`): `val: u8` (`0` = `false`, `1` = `true`; `> 1`
     fails closed).
   - `tag = 1` (`RawBitmap`): `[u8; ceil(n / 8)]` (LSB-first packed bits;
     unused high bits of final byte when `n % 8 != 0` MUST be `0`).
   - `tag = 2` (`RleBitmap`): `first_val: u8` (`0` or `1`),
     `run_count: varint` (`1 <= run_count <= n`), `runs: [varint; run_count]`
     (alternating runs, each `>= 1`, `sum(runs) == n`).
4. **Variable-length Strings & Binary (`Utf8`, `LargeUtf8`, `Utf8View`,
   `Binary`):**
   Prefixed by `total_data_bytes: u64 LE` (exact sum of byte lengths of all `n`
   non-null entries; MUST be `<= i32::MAX` for `Utf8` and `Binary`), followed
   by `tag: u8`:
   - `tag = 0` (`Constant`):
     - `len: u32 LE`, `raw: [u8; len]`.
     - `u64::from(len) * (n as u64)` MUST equal `total_data_bytes`.
     - For `Utf8`/`LargeUtf8`/`Utf8View`, `raw` MUST be valid UTF-8.
   - `tag = 1` (`Dictionary`):
     - `dict_count: u32 LE` (`2 <= dict_count <= n`).
     - `dict_total_bytes: u32 LE`.
     - `dict_lens_len: u32 LE`, `dict_lens_bytes: [u8; dict_lens_len]`
       (`compact_u32` of exact length `dict_count`; sum MUST equal
       `dict_total_bytes`).
     - `dict_data: [u8; dict_total_bytes]` (concatenated dictionary entries;
       each individual entry MUST be valid UTF-8 for string types).
     - `indices_len: u32 LE`, `indices_bytes: [u8; indices_len]` (`book_order`
       encoding — tags `0` RLE / `1` raw varints / `2` Pcodec `u32`, see
       Section 4.6 — of exact length `n` with every index `< dict_count`).
     - Sum over `k in 0..n` of `dict_lens[indices[k]]` MUST equal
       `total_data_bytes`.
   - `tag = 2` (`Plain`):
     - `lens_len: u32 LE`, `lens_bytes: [u8; lens_len]` (`compact_u32` of exact
       length `n`; sum MUST equal `total_data_bytes`).
     - `raw: [u8; total_data_bytes]` (concatenated entries; each individual
       entry MUST be valid UTF-8 for string types).

Any unknown value-payload tag (`>= 3`) fails closed.

---

## 3. Standalone Core Envelope: `LOBC` (Arrow-Free, `.lobc`)

For callers using `--no-default-features` (`lobz::core::encode_book` /
`encode_ticks` / `decode_book` / `decode_ticks` / `decode_events` /
`decode_meta` / `decode_book_seed`):

```
[0..4]     magic:      "LOBC" (4 B)
[4]        version:    1 or 2 (u8)
[5]        flags:      0x00 for v1 or 0x80 for v2 (u8; all other values MUST fail)
[6..8]     reserved:   0 (u16 LE, MUST be 0)
[8..12]    rows:       u32 LE (1..=i32::MAX)
[12..]     core_body:  See Section 4
[end-4..]  crc32:      u32 LE (CRC-32 over bytes [0..end-4])
```

---

## 4. Core Binary Payload (`core_body`)

The core payload encodes `rows` (`1..=i32::MAX`) ordered L2 updates grouped
into frames of consecutive rows sharing `(ts, cts, u, seq, snap)` with `bids`
bid rows followed by `asks` ask rows.

```
body_flags:    u8:
                 bit 0 (0x01) = BODY_FLAG_SNAPSHOT_DIFF
                 bit 1 (0x02) = BODY_FLAG_BOOK_SEED    (mutually exclusive with bit 0)
                 bit 2 (0x04) = BODY_FLAG_PRICE_TABLE
                 bits 3..=7   = reserved, MUST be 0
price_scale:   u8 (0..=18, exact base-10 decimal places for prices)
qty_scale:     u8 (0..=18, exact base-10 decimal places for quantities)
price_lo:      i64 LE (minimum signed scaled integer price; |price_lo| < 10^18;
                       MUST be >= 0 when BODY_FLAG_PRICE_TABLE == 0)
price_step:    u64 LE (GCD tick step >= 1; MUST be 1 when BODY_FLAG_PRICE_TABLE != 0)
price_span:    u32 LE (number of grid slots: 1..=2^20; tightened when PRICE_TABLE set)
[If body_flags & BODY_FLAG_PRICE_TABLE != 0:]
  ptable_len:   u32 LE (0 iff price_span == 1; >= 1 iff price_span > 1)
  ptable_bytes: [u8; ptable_len]   (sorted distinct-price table; see below)
meta_len:      u32 LE
meta_bytes:    [u8; meta_len]      (Section 4.1)
[If body_flags & BODY_FLAG_SNAPSHOT_DIFF != 0:]
  diff_len:    u32 LE
  diff_bytes:  [u8; diff_len]      (per-frame diff bid/ask counts, Section 4.1)
[If body_flags & BODY_FLAG_BOOK_SEED != 0:]
  seed_len:    u32 LE (>= 1)
  seed_bytes:  [u8; seed_len]      (starting resting L2 book state, Section 4.2)
dict_len:      u32 LE
dict_bytes:    [u8; dict_len]      (compact u32 vocabulary, Section 4.2)
freq_len:      u32 LE
freq_bytes:    [u8; freq_len]      (clustered rANS tables + defaults, Section 4.4)
tail_bits:     u64 LE              (exact count of raw literal bits)
tail_bytes:    [u8; ceil(tail_bits / 8)] (unused high bits of last byte MUST be 0)
price_ans_len: u32 LE              (0 when empty, else even >= 16)
price_ans:     [u8; price_ans_len] (4-way interleaved 12-bit rANS stream, Section 4.5)
cmd_ans_len:   u32 LE              (0 when empty, else even >= 16)
cmd_ans:       [u8; cmd_ans_len]   (4-way interleaved 12-bit rANS stream, Section 4.5)
arg_ans_len:   u32 LE              (0 when empty, else even >= 16)
arg_ans:       [u8; arg_ans_len]   (4-way interleaved 12-bit rANS stream, Section 4.5)
```

`BODY_FLAG_SNAPSHOT_DIFF` (`0x01`) and `BODY_FLAG_BOOK_SEED` (`0x02`) are
mutually exclusive (`body_flags & 0x03 == 0x03` fails closed).
`BODY_FLAG_PRICE_TABLE` (`0x04`) is orthogonal and may combine with `0`,
`BODY_FLAG_SNAPSHOT_DIFF`, or `BODY_FLAG_BOOK_SEED`.

### Decimal Integrity Bounds, Signed Prices & Price Table (`ptable_bytes`)

- **Scaled integer ranges (`MAX_TICKS = 10^18`, `MAX_SCALE = 18`):**
  - Every scaled integer price lies strictly in `(-10^18, +10^18)`
    (`|price_ticks| < 10^18`, signed `i64`).
  - Every scaled integer quantity lies in `[0, 10^18)` (`qty_lots < 10^18`,
    unsigned `u64`).
- **Floating-point exactness (`Float64` / `BookSlice`):** Restored IEEE-754
  `f64` values are `price_ticks as f64 / 10^price_scale` and
  `qty_lots as f64 / 10^qty_scale`. Encoders accept negative and `+0.0` prices
  and non-negative quantities, rejecting `-0.0`, `NaN`, `±inf`, negative
  quantities, or any value where `(rounded / 10^scale).to_bits() != x.to_bits()`.
- **Exact-integer paths (`TicksBookSlice` and Arrow `Int64`/`UInt64`/`Decimal128`):**
  Scaled integers are encoded and restored without floating-point conversion.
  Arrow `Int64`/`UInt64` require `scale == 0` (and `UInt64` prices reject
  `price_lo < 0` or negative decoded ticks); Arrow `Decimal128(precision, scale)`
  requires `1 <= precision <= 38`, `0 <= scale <= min(precision, 18)`, exact
  scale match, and `|price_ticks| < min(10^precision, 10^18)` /
  `qty_lots < min(10^precision, 10^18)` on both encode and decode.
- **Affine price grid (`BODY_FLAG_PRICE_TABLE == 0`):**
  Used when `price_lo >= 0` and `(price_hi - price_lo) / price_step < 2^20`.
  Requires `price_lo >= 0`, `price_step >= 1`, `1 <= price_span <= 2^20`, and
  `price_lo + price_step * (price_span - 1) < 10^18` (checked overflow).
  Grid slot `idx in 0..price_span` resolves to
  `price_lo + price_step * idx`.
- **Sorted distinct-price table (`BODY_FLAG_PRICE_TABLE != 0`, `ptable_bytes`):**
  Activated automatically whenever `price_lo < 0` (signed/negative prices) or
  `(price_hi - price_lo) / price_step >= 2^20` (wide/sparse tick grids).
  - Header invariants: `price_step == 1`, `|price_lo| < 10^18`,
    `1 <= price_span <= 2^20`, and `ptable_len == 0` iff `price_span == 1`.
  - Pre-allocation span bound:
    - When `BODY_FLAG_BOOK_SEED == 0`: `price_span <= rows`.
    - When `BODY_FLAG_BOOK_SEED != 0`: initially
      `price_span <= min(rows + MAX_SEED_LEVELS, MAX_PRICE_SPAN)` (and
      `<= rows + max_seed_levels` when caller-bounded), and strictly
      `price_span <= rows + bid_count + ask_count` once `seed_bytes` is parsed.
  - Payload: empty (`0` bytes) when `price_span == 1` (`table = [price_lo]`);
    otherwise one `compact_u64_fixed` stream of exact length `price_span - 1`
    encoding gap-1 deltas `gap[j] = (table[j+1] - table[j]) - 1` with zero
    trailing bytes. Reconstructed in `i128` (`table[0] = price_lo`,
    `table[j+1] = table[j] + 1 + gap[j]`); every entry MUST be `<= 10^18 - 1`.
    Grid slot `idx in 0..price_span` resolves to `table[idx]`.

### Compact Fixed-Length Integer Streams (`compact_u32_fixed`, `compact_u64_fixed`)

Used by `ptable_bytes` and `seed_bytes` for a non-empty sequence of known
length `expected_len >= 1` (no inner length field):

```
tag: u8
  0x00 (Constant):   v: varint (must fit u32 for compact_u32_fixed), repeated
                     expected_len times. Decoders parse without allocating so
                     bounds are checked before expansion.
  0x01 (RawVarints): expected_len varints back-to-back (each must fit u32 for
                     compact_u32_fixed; decoder checks src.len() >= expected_len
                     before reserving).
  0x02 (Pcodec):     pco_len: u32 LE, pco_bytes: [u8; pco_len] — standalone
                     Pcodec u32 or u64 stream whose decoded length MUST equal
                     expected_len with zero trailing bytes.
```

Any other tag (`>= 3`) fails closed.

### 4.1 Frame Metadata (`meta_bytes`) and Snapshot-Diff Counts (`diff_bytes`)

Each book has its own metadata stream of `F` frames (`1 <= F <= rows`, sum of
`bids + asks == rows`, every frame having `snap <= 1` and `bids + asks >= 1`).
The enclosing block/part version determines the allowed modes; when reading v1,
the decoder MUST reject modes marked v2. For a frame with `total = bids + asks`,
`count_group(total)` is `total` below 8 and `min(15, 5 + floor(log2(total)))`
otherwise. The previous total for the first frame is `1`.

1. `frame_count: u32 LE`, `step: u64 LE` (dominant positive timestamp period, `>= 1`).
2. **Primary timestamp `ts`:** 1-byte mode tag:
   - `0`: lane of wrapped `i64` first differences (`ts[i] - ts[i-1]`).
   - `1`: `origin: u64 LE`, followed by lane of tick delta `(tick[i] - tick[i-1])` where `tick = (ts - origin) / step`, plus lane of phase `(ts - origin) % step` (each phase MUST be `< step`).
   - `2`: centered grid PLL: `origin: u64 LE`, followed by lane of rounded tick delta (`dtick`), plus delta-coded lane of signed centered residuals `rem` such that `ts = origin + tick * step + rem` (`u64` range checked).
   - `3`: step-PLL: `origin: u64 LE`, followed by lane of step multiples `k` and lane of signed centered residuals `err` such that `ts[i] = ts[i-1] + (k * step + err)` (`i64` delta range checked).
3. **Side counts & snapshot flag:** 1-byte mode tag:
   - `0`: lane of `bids | (snap << 32)`, followed by 16-bucket grouped lanes of `asks` conditioned on `min(bids, 2)`.
   - `1`: separate `snap` lane (`0` or `1`), followed by 16 causal length-prefixed buckets of `total - 1` conditioned on `count_group(prev_total)`, followed by 16-bucket grouped lanes of `bids` conditioned on `count_group(total)`.
   - `2`: separate `snap` lane (`0` or `1`), followed by 8 causal length-prefixed buckets of `bids` conditioned on `min(prev_bids, 3) + 4 * (prev_asks > 0)`, followed by 9 causal length-prefixed buckets of `asks` conditioned on `min(bids, 2) + 3 * min(prev_asks, 2)`.
   - `3` (v2): uses the same `snap` lane and splits both mode 2 bucket sets by repeated primary timestamps. Set `repeat = 1` if `i > 0` and `ts[i] == ts[i-1]`, otherwise `0`. Add `8 * repeat` to the bid bucket index and `9 * repeat` to the ask bucket index (16 bid buckets and 18 ask buckets). In modes 2 and 3 both previous counts start at zero.
   - Every decoded frame MUST satisfy `snap <= 1` and `bids + asks >= 1`.
4. **Latency `cts - ts`:** 1-byte mode tag:
   - `0`: single lane (`delta=true`).
   - `1`: 16-bucket grouped by `min(floor(log2(bids + asks)), 7)` (`delta=true`).
   - `2`: first differences `lag[i] - lag[i-1]` in 16 buckets conditioned on `dt_group(ts[i] - ts[i-1])` (`0` if `dt == 0`, else `min(1 + floor(log2(dt)), 15)`).
   - `3` (v2): stores the signed minimum lag in the book as an 8-byte little-endian integer. The first prediction is `0`; each following prediction is `max(floor, (cts[i-1] - ts[i]) as i64)`. Stores `lag[i] - prediction` without delta coding in the same 16 buckets as mode 2. On decode, `cts[i] = ts[i].wrapping_add_signed(prediction.wrapping_add(residual))`. All differences and sums wrap at 64 bits, including resets of either clock.
5. **Update ID `u`:** single lane of first differences `u[i] - u[i-1]`.
6. **Sequence `seq`:** 1-byte mode tag:
   - `0`: single lane of first differences.
   - `1`: groups first differences into 16 buckets. Bucket `elapsed` is `0` for the first frame; otherwise `min(((cts[i].wrapping_sub(cts[i-1])).saturating_mul(8)) / step, 15)`.
   - `2`: same 16-bucket grouping of residuals after subtracting a rolling linear rate forecast from up to 33 prior frames.
   - `3`: residuals `dseq - (bids + asks)` in 16 buckets conditioned on `count_group(bids + asks)`.
   - `4` (v2): stores the same wrapped residuals as mode 3 in bucket `4 * floor(elapsed / 4) + size`, where `elapsed` is from mode 1 and `size` is `0`, `1`, `2`, or `3` for totals of `1`, `2..=3`, `4..=8`, or `>= 9` respectively.

The reference `Optimal` encoder uses count modes `0..=2` for up to `32,768`
frames; above that it uses mode `3` if any adjacent timestamps repeat, otherwise
mode `2`. It considers sequence mode `4` on longer inputs and always encodes an
all-zero sequence in mode `0`. For multi-mode selection on long inputs it probes
`4,096` frames starting at `floor(F / 6)`. These thresholds guide encoding only;
decoding follows the stored mode tags.

Empty lanes occupy zero bytes. Each non-empty metadata lane starts with a
1-byte encoding tag:
- `0`: constant lane — `zigzag(val)` (single zigzag LEB128 varint; all entries equal `val`).
- `1`: `unit: varint` (`1 <= unit <= i64::MAX`), followed by raw zigzag LEB128 varints (exact lane length), each multiplied by `unit` (checked `i64` overflow).
- `3`: `unit: varint` (`1 <= unit <= i64::MAX`), followed by wrapped `i64` first-difference zigzag LEB128 varints (starting from `prev = 0`), each reconstructed value multiplied by `unit` (checked `i64` overflow).
- `2`: `len: u32 LE`, `unit: i64 LE (>= 1)`, followed by `len` bytes of a standalone Pcodec `i64` stream, each value multiplied by `unit` (checked `i64` overflow).
- Causal length-prefixed buckets prepend `bucket_count: u32 LE` before each bucket's lane; bucket counts MUST sum to `F`.
- Zero trailing bytes may remain in `meta_bytes`.

When `body_flags & BODY_FLAG_SNAPSHOT_DIFF != 0`, `diff_bytes` stores `F` pairs
`(diff_bids, diff_asks)` as two metadata lanes (`diff_bids`, then `diff_asks`,
zero trailing bytes, `sum(diff_bids + diff_asks) <= rows`), where each frame's
snapshot side is reconstructed by applying strictly-increasing slot deltas to
the prior frame's sorted side and truncating the merged tail to the original
`frame.bids` / `frame.asks` length (preserving per-level quantity memory on
truncated tail slots while clearing their `Grid` bits).

### 4.2 Book Seed (`seed_bytes`) and Quantity Vocabulary (`dict_bytes`)

#### Starting Resting Book Seed (`seed_bytes`)

Present when `body_flags & BODY_FLAG_BOOK_SEED != 0` (mutually exclusive with
`BODY_FLAG_SNAPSHOT_DIFF`), prefixed by `seed_len: u32 LE (>= 1)`:

```
seed_flags: u8:
  bit 0 (0x01) = SEED_FLAG_CONTINUES_SNAPSHOT (block starts mid-snapshot)
  bits 1..=7   = reserved, MUST be 0
bid_count:  varint (<= price_span)
ask_count:  varint (<= price_span)
            (1 <= bid_count + ask_count <= MAX_SEED_LEVELS = 65_536)

For bids (if bid_count > 0), then asks (if ask_count > 0):
  first_slot: varint (< price_span; ascending price-grid slot index)
  [If count > 1:]
    slot_gaps: compact_u32_fixed(count - 1)   (slot[i] = slot[i-1] + 1 + gap[i-1] < price_span)
  qtys:        compact_u64_fixed(count)       (every q in 1..10^18)
```

Invariants and semantics:
- Both `bids` and `asks` are stored in strictly ascending grid price-slot order
  `0..price_span` (strictly ascending `price_ticks`), with every resting
  quantity strictly positive (`1 <= q < 10^18`).
- `MAX_SEED_LEVELS = 65_536` (`1 << 16`). Decoders enforce zero trailing bytes
  at the end of `seed_bytes` and pre-validate Tag `0x00` constant lanes before
  reserving memory.
- Before encoding/decoding the block's frames, each seeded bid `(slot, qty)`
  activates bid `Grid` slot `price_span - 1 - slot` and sets bid level
  `last = qty` (`older = 0`, `recent = [0; 12]`, `previous = 0`, and `h = 1`
  in v2, matching a live level created at `qty`), and each seeded ask
  `(slot, qty)` activates ask `Grid` slot `slot` and sets ask level
  `last = qty` (`h = 1` in v2). Quantity dictionary frequency accumulation
  likewise seeds per-level `dict_last` with these resting quantities.
- `SEED_FLAG_CONTINUES_SNAPSHOT` tells a live `BookState` initialized from the
  seed not to clear resting levels on the first snapshot frame of the block.

#### Quantity Vocabulary (`dict_bytes`)

A `compact_u32` stream (empty `0` bytes when `dict_len == 0`, else 1-byte tag
`1` for `len: varint` + `len` `u32` varints, or tag `2` for a standalone Pcodec
`u32` stream covering the remaining `dict_len - 1` bytes, zero trailing bytes),
bounded by `min(2^20, 2 * effective_rows / 16)` (where `effective_rows` is
`diff_rows` under `BODY_FLAG_SNAPSHOT_DIFF`, else `rows`), with entries
strictly in `1..2^20` selected by descending observed frequency (`>= 16` hits)
and sorted ascending within each equal-code-length rank bucket
(`32..40, 40..48, ...`).

Mapping between rank `r` and value `v`:
- If `r < symbols.len()`: `v = symbols[r]`.
- Else: `v = r - symbols.len()`.

### 4.3 Stateful L2 Predictor (`levels.rs`)

Each book maintains the following state (initialized from `seed_bytes` when
`BODY_FLAG_BOOK_SEED` is set):

- Each side has its own active-level bitmap `Grid` over `0..price_span`.
  Bid slots use `span - 1 - price_idx` and ask slots use `price_idx`.
  Each grid tracks `min` (best active slot) and `max` (deepest active slot).
- Each level tracks `last`, `older`, its previous coded row number, up to 12
  reverse deltas (newest first), and in v2 its retained history depth `h`
  (`0..=12`). For a changed positive amount `q`, push `last - q` (including
  the change from zero on creation) and increment `h` capped at `12`. A repeat
  leaves the delta history and `h` intact. A removal (`q == 0`) clears the
  delta history and sets `h = 0`. After every update set `older` to the old
  `last`, then `last` to `q`. Unseeded levels start with all fields at zero;
  seeded levels start with `last = qty` and `h = 1` in v2 (`older = 0`,
  `recent = [0; 12]`, `previous = 0`).
- One 4,096-entry recent lot ring `Lots` is shared by the two sides. On a
  change, append the new amount if both old and new amounts are non-zero, then
  append the absolute change.

For each level update `(side, i)` within a frame:
1. **Price code:**
   - Even code `2 * r`: `r`-th active level at or beyond `start` (`Grid::select(start, r)`).
   - `code == 1`: repeats previous frame's first touched slot `h.first`.
   - `code % 4 == 1 && code <= 29`: signed zigzag offset from `grid.max` (`inv((code - 5) / 4)`).
   - `code % 4 == 3`: `((code - 3) / 4)`-th **inactive** level at or beyond `start` (`Grid::select_inactive(start, (code - 3) / 4)`).
   - Otherwise (`code % 4 == 1 && code > 29`): signed zigzag offset from `start` (`inv((code - 31) / 2)`).
2. **Quantity command `tag` (`0..=7`) and optional argument:**
   - `0`: remove (`q = 0`)
   - `1`: restore previous (`q = level.older`)
   - `2`: unchanged (`q = level.last`)
   - `3`: absolute vocabulary/literal amount (`q = dict.value(arg)`)
   - `4`: signed delta via vocabulary (`mag = dict.value(arg / 2)`; subtracts `mag` if `arg & 1 == 1`, adds `mag` if `arg & 1 == 0`)
   - `5`: recent lot ring (`q = lots.get(arg)`)
   - `6`: signed delta via recent lot ring (`mag = lots.get(arg / 2)`; subtracts `mag` if `arg & 1 == 1`, adds `mag` if `arg & 1 == 0`)
   - `7` with argument `0..=11`: adds the selected reverse delta to
     `level.last`. Unfilled delta slots contain zero.
   - `7` with argument `12..=22` (v2 only): restores the absolute quantity from
     `arg - 10` changes ago at that price (equivalently, adding the first
     `arg - 10` reverse deltas to `level.last`). Requires a positive historical
     quantity; rejected on v1. Repeated values do not advance this history; an
     update to zero clears it.

Every decoded quantity MUST satisfy `q < 10^18` (`MAX_TICKS`) with checked
arithmetic on deltas and lifetime lookups.

### 4.4 Symbol Tokenization, Context Lattice, and Clustered Frequency Tables

Each version assigns contiguous context IDs in family order. Ranges exclude
the upper bound. The family offsets apply to every book in the part.

| Version | Price IDs | Command IDs | Argument IDs | Total |
|---|---|---|---|---:|
| v1 | `0..2688` | `2688..14976` | `14976..17376` | 17,376 |
| v2 | `0..2688` | `2688..20352` | `20352..22752` | 22,752 |

Use the state before updating the current level. Let `count` be the number
of coded updates on this side of the frame (the diff count in snapshot-diff
mode) and `i` the zero-based index within that side. Set `place` to 0 for
a single update, 1 for the first of several, 2 for the last, or 3 for an
interior update. Let `width(x)` be the binary width of `x` with `width(0) = 0`.
The following inputs to the context indices in `src/model.rs` depend on the
version.

- **Price.** Compute `density = floor(log2(count))`. For v2 at `place = 3`,
  use `floor(log2(count - i))`, including the current update. The packed
  input to `index_price` is `density + 16 * previous_tag` for this side.
- **Command.** Let `h` be the number of retained reverse deltas, capped at
  12. For a zero `last`, use state 0 if `older` is zero or 1 otherwise.
  For a positive `last`, set `w = min(floor(width(last) / 3), 6)`.
  In v1, use `2 + w + 7 * (last < older)`. In v2, use `2 + w` for a new
  level (`h <= 1`) and `9 + w + 7 * (last < older)` otherwise. This gives
  16 states in v1 and 23 in v2, with 768 command contexts per state.
- **Argument.** Use `place` except for tag 7 in v2. For that tag compute
  `available = max(0, h - (last != older))`. A changed amount lets tag 1
  restore the preceding amount, whereas a repeat makes that first slot
  useful again. Replace `place` with 0, 1, 2 or 3 for `available` in
  `0..=1`, `2`, `3..=5` or `6..=12` respectively.

**Price-code tokenization (`v < 2^30`, `SMALL_PRICE = 64`, `b = 2`, `m = 1`):**
- If `v < 64`: `symbol = v`, `0` tail bits.
- If `v >= 64`: let `exp = floor(log2(v))` (`6..=29`), `n = exp - 3` (`3..=26`):
  - `low = v & 3`, `high = (v >> (n + 2)) & 1`
  - `symbol = 64 + ((n - 3) << 3) + (high << 2) + low` (`64..=255`)
  - `mid = (v >> 2) & ((1 << n) - 1)` written least-significant-bit first into `tail_bytes`.

**Quantity-argument tokenization (`v < 2^61`, `SMALL = 32`):**
Using `b = 1` for delta-argument contexts (`tag in {4, 6}`) and `b = 0` otherwise:
- If `v < 32`: `symbol = v`, `0` tail bits.
- If `v >= 32`: let `exp = floor(log2(v))` (`5..=60`), `n = exp - 2` (`3..=58`):
  - `low = v & ((1 << b) - 1)`
  - `high = (v >> (n + b)) & ((1 << (2 - b)) - 1)`
  - `symbol = 32 + ((exp - 5) << 2) + (high << b) + low` (`32..=255`)
  - `mid = (v >> b) & ((1 << n) - 1)` written least-significant-bit first into `tail_bytes`.

**Clustered frequency section (`freq_bytes`):**
Contexts are partitioned into `n_clusters` shared sparse probability tables (at most the version's context count),
per-family default mappings (`default_clusters: [u16; 3]` for price, command, and
argument families so default-mapped contexts take zero exception bytes), plus
zero-bit constant mappings for single-symbol contexts:
- `n_clusters: u16 LE` (`<=` the version's context count: `17,376` in v1, `22,752` in v2)
- `default_clusters: [u16 LE; 3]`: for each family, `u16::MAX` means no default;
  `< n_clusters` selects default cluster ID; `n_clusters..n_clusters+256` selects
  default constant symbol `m - n_clusters`.
- Five `compact_u16` sub-tables (each prefixed by a 1-byte tag: `0` = empty,
  `1` = `len: varint` + `len` `u16` varints, `2` = `pco_len: u32 LE` + standalone
  Pcodec `u16` stream; zero trailing bytes):
  1. `active_deltas`: gap-1 delta-coded exception context IDs below the version's context count (`0..17376` in v1, `0..22752` in v2).
  2. `active_map` (same length as `active_deltas`): `m < n_clusters` selects
     cluster `m`; `m in n_clusters..n_clusters+256` maps to constant symbol
     `m - n_clusters` (consumes no symbols from the rANS stream).
  3. `cl_k` (`n_clusters` entries): active symbol count `k` (`2..=256`) per cluster.
  4. `cl_sym_deltas` (`sum(cl_k)` entries): per cluster, `k` gap-1 delta-coded
     strictly increasing symbol values in `0..=255`.
  5. `cl_freqs` (`sum(cl_k) - n_clusters` entries): per cluster, `k - 1`
     strictly positive `u16` frequencies summing to `< 4096`; the final active
     symbol receives `4096 - sum`.

#### Optional decimal tails (v2)

The v1 frequency section MUST end after the fifth table. In v2 the writer can
append byte `0xd1` followed by zero or more strictly increasing
`u32 LE` exception indices, bounded by the section length. An index of zero
or `u32::MAX` is invalid. All indices must be consumed. A single index
sequence spans all books sharing the entropy streams, in coding order.

For tags 3 and 4 with a nonempty tail let `b` be the number of protected bits,
`r = v >> b` the rank and `D` the dictionary length. The ordinary symbol fixes
the range `[L, L+W)` of ranks where `W = 2^n`. Only ranges with `L >= D`
participate. Starting at zero, count just these tails. All other symbols
and their tails retain their original meaning.

For a participating tail without an exception, write the index of the
multiple of ten in the range. Let `a = ceil((L-D)/10)` and
`m = ceil((L-D+W)/10) - a`. Require `m > 0`. The rank is
`D + 10*(a+j)` where `j` is the index. The sign of tag 4 remains in its symbol.
Let `k = floor(log2(m))`, `s = 2^(k+1) - m`. If `j < s`, write `j` in
`k` low-bit-first bits. Otherwise write `(j+s) >> 1` in that many bits,
then bit `(j+s) & 1`. A single possible index takes no bits.

An exception uses the original full-width tail. Immediately after each
exception, if `3 * participating_count < 35 * exception_count` including
the current tail, ordinary coding resumes for the rest of the part. Each
aligned tail saves at least three bits and each exception address costs 32.
If the first participating value misses the grid the writer omits this
extension completely.

### 4.5 Three-Stream 4-Way Interleaved 12-Bit Sparse Alias-Table rANS (`price_ans`, `cmd_ans`, `arg_ans`)

Non-constant symbols are split into three independent rANS streams by family
(price codes, quantity commands, and quantity arguments), each carrying four
interleaved state registers (`states[0..4]`) cycling `lane = i & 3` so
renormalization and multiply latency stay off the critical path on both encode
and decode. Constant contexts bypass the rANS stream completely; when an entire
family has zero non-constant symbols, its lane length is `0` bytes.

- Probability scale: `SCALE = 4096` (`SCALE_BITS = 12`).
- Lower state bound / sentinel: `RANS_L = 65536` (`1 << 16`).
- **Deterministic sparse alias slot bijection (Vose/Walker alias method, `ryg_rans`):**
  For an active cluster with `N` (`2..=256`) strictly increasing active symbols
  `syms[0..N]` and quantized frequencies `freq[0..N]` summing to `4096`:
  - Let `K = N.next_power_of_two()` (`2..=256`), `shift = 12 - log2(K)` (`4..=11`),
    and `bucket_size = 1 << shift`.
  - Initialize `rem[j] = freq[j]` for `j < N` and `rem[j] = 0` for `N <= j < K`.
  - Push `j = 0..K` onto stack `small` if `rem[j] < bucket_size`, else onto `large`.
  - While `small` is non-empty, pop `s` from `small` and `l` from `large`:
    - Bucket `s` holds `divider[s] = rem[s]` primary slots `(syms[s], 0..rem[s])`
      and `need = bucket_size - rem[s]` alias slots mapped to `alias_sym[s] = syms[l]`
      with `alias_bias[s] = rem[l] - bucket_size` (non-negative since
      `rem[l] >= bucket_size`), covering cumulative-within-symbol offsets
      `rem[l] - need .. rem[l]`.
    - Decrement `rem[l] -= need`; push `l` onto `small` if `rem[l] < bucket_size`,
      else onto `large`.
  - Every remaining `l` on `large` has `divider[l] = bucket_size` (pure primary
    bucket for `syms[l]` with offsets `0..bucket_size`).
  - Let `slot(sym, r)` be the unique 12-bit slot `((b << shift) | pos)` assigned
    to `(sym, r)` for `0 <= r < freq[sym]`.
- **Encoding** (4-way interleaved lanes `states[0..4]`, reverse symbol order per stream, starting from `states = [RANS_L; 4]`):
  For symbol `i` from `M - 1` down to `0`, let `lane = i & 3` and `state = states[lane]`:
  ```
  if state >= (freq << 20):
      emit_u16_le(state & 0xFFFF)
      state >>= 16
  states[lane] = ((state / freq) << 12) + slot(sym, state % freq)
  ```
  After encoding symbol `0`, append `states[0], states[1], states[2], states[3]` as four `u32 LE` values (16 bytes).
- **Decoding** (forward symbol order per stream, cycling `lane = i & 3`):
  - Read initial `states[0..4]` from the final 16 bytes (`4 × u32 LE`); every lane MUST be `>= RANS_L`.
  - Cursor points to the preceding bytes (consumed backwards 2 bytes at a time).
  - For symbol `i`, let `lane = i & 3` and `state = states[lane]`:
    ```
    slot   = state & 0xFFF
    bucket = slot >> shift
    pos    = slot & ((1 << shift) - 1)
    if pos < divider[bucket]:
        s   = primary_sym[bucket]
        f   = primary_freq[bucket]
        rem = pos
    else:
        s   = alias_sym[bucket]
        f   = alias_freq[bucket]
        rem = pos + alias_bias[bucket]
    state = f * (state >> 12) + rem
    if state < RANS_L:
        word = pop_back_u16_le()
        state = (state << 16) | word
    states[lane] = state
    ```
  - At end-of-stream, cursor MUST be `0`, all four lanes MUST equal `RANS_L`
    for all three streams (or untouched for a `0`-byte empty lane), all
    `tail_bits` MUST have been consumed, and zero trailing bytes may remain.

### 4.6 Multi-Book Core Payload (`multi_body`)

Present in `LOBP` parts when `flags & PART_FLAG_MULTI_BOOK != 0`
(`num_books >= 2`):

```
total_frames:      u32 LE (num_books <= total_frames <= rows)
order_len:         u32 LE
order_bytes:       [u8; order_len]  (frame-to-book order, length = total_frames,
                                     values in 0..num_books, every book present >= 1 time:
                                       tag 0 = RLE: run_count: varint (1..=total_frames),
                                               then run_count × (book_id: varint, run_len: varint >= 1),
                                       tag 1 = raw varints: total_frames × book_id: varint,
                                       tag 2 = standalone Pcodec u32 stream of length total_frames;
                                     zero trailing bytes)
For b in 0..num_books:
  book_rows:       u32 LE (>= 1; sum across all books == rows)
  body_flags:      u8 (bit 0 = SNAPSHOT_DIFF, bit 1 = BOOK_SEED, bit 2 = PRICE_TABLE;
                       bits 0 & 1 mutually exclusive; bits 3..=7 MUST be 0)
  price_scale:     u8 (0..=18)
  qty_scale:       u8 (0..=18)
  price_lo:        i64 LE (|price_lo| < 10^18; >= 0 when PRICE_TABLE == 0)
  price_step:      u64 LE (>= 1; == 1 when PRICE_TABLE != 0)
  price_span:      u32 LE (1..=2^20; tightened when PRICE_TABLE != 0)
  [If body_flags & BODY_FLAG_PRICE_TABLE != 0:]
    ptable_len:    u32 LE (0 iff price_span == 1)
    ptable_bytes:  [u8; ptable_len] (sorted distinct-price table for book b)
  meta_len:        u32 LE
  meta_bytes:      [u8; meta_len]   (Section 4.1; frame count == occurrences of b in order_bytes;
                                     sum(bids + asks) == book_rows)
  [If body_flags & BODY_FLAG_SNAPSHOT_DIFF != 0:]
    diff_len:      u32 LE
    diff_bytes:    [u8; diff_len]
  [If body_flags & BODY_FLAG_BOOK_SEED != 0:]
    seed_len:      u32 LE (>= 1)
    seed_bytes:    [u8; seed_len]   (Section 4.2; starting resting state for book b)
dict_len:          u32 LE
dict_bytes:        [u8; dict_len]   (one shared vocabulary across all books;
                                     budget = sum over books of effective_rows)
model_bytes:       freq_bytes + tail_bits/tail_bytes + price_ans + cmd_ans + arg_ans
                   (one shared clustered rANS model encoding books 0..num_books
                    sequentially, resetting L2 predictor state and applying each
                    book's optional seed between books; when symbol-filtering,
                    unselected books still advance predictor and rANS state with
                    their seeds applied so the shared streams remain synchronized)
```

---

## 5. Conformance Fixtures

Binary conformance vectors committed in `tests/fixtures/` and verified by
`tests/conformance.rs` pin **both** wire versions (v1 `Fast` and v2 `Optimal`,
plus the `LOBZ` v1 container) bit-for-bit across platforms:

| Fixture | Layer | Size | Coverage |
| --- | --- | ---: | --- |
| `tests/fixtures/golden_core.lobc` | `LOBC` v1 (`Fast`) | 278 B | Standalone Arrow-free core block (64 rows, 16 frames; pins `Fast` v1 output & v1 reader) |
| `tests/fixtures/golden_core_v2.lobc` | `LOBC` v2 (`Optimal`) | 278 B | Same canonical 64-row core block encoded by default `Optimal` v2 (`[2, 0x80, 0, 0]`) |
| `tests/fixtures/history_v1.lobc` | `LOBC` v1 (`Fast`) | 958 B | Integer ticks/lots with interior prices, repeats, returns, removals & varying lot steps (1,536 rows; produced by `Fast` at `cfd1f4a`) |
| `tests/fixtures/history_v2.lobc` | `LOBC` v2 (`Optimal`) | 880 B | Same 1,536-row sequence encoded by `Optimal` v2 exercising history-aware contexts & `0xd1` decimal tails |
| `tests/fixtures/golden_snapshot_diff.lobc` | `LOBC` v2 (`Optimal`) | 441 B | Periodic Top-10 snapshots (`BODY_FLAG_SNAPSHOT_DIFF`, 320 rows, 16 frames; also cross-verified against `Fast` v1) |
| `tests/fixtures/golden_wide_signed.lobc` | `LOBC` v2 (`Optimal`) | 349 B | Negative calendar-spread prices and wide outlier span `> 2^20` ticks (`BODY_FLAG_PRICE_TABLE`, signed `i64` ticks; also cross-verified against `Fast` v1) |
| `tests/fixtures/golden_single.lobp` | `LOBP` v1 (`Fast`) | 867 B | Standalone Arrow part with `Timestamp(Millisecond, UTC)`, constant `exchange` book key, `Utf8` `side`, `Float64` `price`/`qty` (pins `Fast` v1) |
| `tests/fixtures/golden_single_v2.lobp` | `LOBP` v2 (`Optimal`) | 867 B | Same standalone Arrow part encoded by default `Optimal` v2 (`[2, 0x80, 0, 0]`) |
| `tests/fixtures/golden_blocked.lobz` | `LOBZ` v1 + `LOBP` v1 | 1,774 B | Multi-part seekable container (2 × 32-row `LOBP` v1 parts, `LOBX` time index, whole-file CRC-32; pins `Fast` v1) |
| `tests/fixtures/golden_blocked_v2.lobz` | `LOBZ` v1 + `LOBP` v2 | 1,774 B | Same seekable `LOBZ` v1 container with `LOBP` v2 parts encoded by default `Optimal` |
| `tests/fixtures/golden_seeded.lobz` | `LOBZ` v1 + `LOBP` v2 | 2,083 B | Seeded multi-part container (`CONTAINER_FLAG_SEEDED` + `BODY_FLAG_BOOK_SEED`, 3 × 32-row parts, `decode_seed_filtered`, exact mid-file `decode_events_with_bbo_filtered`; also cross-verified in `Fast` v1) |
| `tests/fixtures/golden_multi_side.lobz` | `LOBZ` v1 + `LOBP` v2 | 3,463 B | Multi-symbol container with typed/nullable side columns (`0x83 = EXTENDED_CONTEXTS \| MULTI_BOOK \| SIDE_COLUMNS` + `LOBX_EXT_SYMBOLS`, nullable `cts`, `Int64`/`UInt32`/`Float64` with `-0.0`/`Decimal128(18, 6)`/nullable `Utf8`/`Binary`, filtered reads, `salvage`; also cross-verified in `Fast` v1) |

`tests/conformance.rs` additionally executes negative fail-closed mutation
conformance tests across mutated copies of these golden fixtures (bad magic,
unsupported version `3`, untagged version `2` without `EXTENDED_CONTEXTS`,
`version = 1` with `0x80`, unsupported `LOBZ` version `2`/`3`, reserved
header/body/seed/null-mask flag bits, `PART_FLAG_SIDE_COLUMNS` on a schema
without side or nullable core columns, mutually exclusive
`SNAPSHOT_DIFF | BOOK_SEED`, corrupted CRC-32, trailing bytes, non-`RANS_L`
EOF sentinel, and `LOBX` symbol-set mismatch), asserting every case returns
`Error::CorruptData` without panicking.
