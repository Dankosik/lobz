# lobz Binary Format Specification (Draft v1)

> **Draft status:** `lobz` is currently a source-only pre-release. Wire layouts
> may evolve before a tagged release; any breaking change increments the format
> version byte.

This document specifies the exact wire representation for **LOBZ v1** seekable
multi-part containers (with the **LOBX** time-range footer index), **LOBP v1**
standalone Arrow parts, and **LOBC v1** standalone Arrow-free core blocks.

All multi-byte integers are **little-endian** unless explicitly stated
otherwise. All checksums use **CRC-32 (IEEE 802.3 / `crc32fast`)**.

A compliant decoder MUST fail closed (return an error without panicking) on
any truncated stream, checksum mismatch, reserved non-zero flag, out-of-range
count, non-canonical padding, or unconsumed trailing byte.

---

## 1. Container Layer: `LOBZ` v1 (`Format::Blocked`, `.lobz`)

A `LOBZ` v1 file stores one or more independent `LOBP` v1 parts sequentially,
followed by a `LOBX` seekable footer index and a whole-file CRC-32 checksum.
Encoders write the file in a single forward streaming pass without seeking.

```
+-------------------------------------------------------------+
| Magic: "LOBZ" (4 B)                                         |
| Version: 1 (u8) | Flags: 0 (u8) | Reserved: 0 (u16 LE)      |
+-------------------------------------------------------------+
| Part 0:                                                     |
|   part_len: u32 LE                                          |
|   part_bytes: [u8; part_len]    (complete LOBP v1 part)     |
+-------------------------------------------------------------+
| ...                                                         |
| Part K-1:                                                   |
|   part_len: u32 LE                                          |
|   part_bytes: [u8; part_len]                                |
+-------------------------------------------------------------+
| LOBX Footer Index (footer_len = 4 + 32 * K bytes):          |
|   part_count: u32 LE (K >= 1)                               |
|   For i in 0..K (32 bytes each):                            |
|     offset: u64 LE   (byte offset of part_bytes from 0)     |
|     len:    u32 LE   (== part_len, > 0)                     |
|     rows:   u32 LE   (== part header rows, > 0)             |
|     min_ts: i64 LE   (== part header min_ts)                |
|     max_ts: i64 LE   (== part header max_ts, >= min_ts)     |
+-------------------------------------------------------------+
| Footer Trailer (12 bytes):                                  |
|   footer_len:   u32 LE  (== 4 + 32 * K, <= 64 MiB)          |
|   footer_magic: "LOBX" (4 B)                                |
|   file_crc32:   u32 LE  (CRC-32 over bytes [0..file_len-4]) |
+-------------------------------------------------------------+
```

### Container Invariants

1. `version` MUST equal `1`; `flags` and `reserved` MUST be `0`.
2. `part_count >= 1`.
3. Entries MUST contiguously cover `[8 .. footer_start]`:
   - For part `0`: `offset == 8 + 4 = 12`.
   - For part `i > 0`: `offset[i] == offset[i-1] + len[i-1] + 4`.
   - After part `K-1`: `offset[K-1] + len[K-1] == footer_start`.
4. The inline `u32` `part_len` stored at `offset - 4` MUST equal `len`.
5. Every part's decoded `rows`, `min_ts`, and `max_ts` MUST equal its footer
   index entry, and all parts MUST share the identical Arrow schema.
6. **Whole-file read / `verify`:** MUST validate `file_crc32` over the entire
   file before emitting batches, in addition to each part's own CRC-32.
7. **Range read (`decode_range`):** Seeks to the trailer to load the `LOBX`
   index in O(1), selects only parts where `max_ts >= lo && min_ts <= hi`,
   verifies each selected part's inline length prefix and part CRC-32, and
   filters decoded rows to `[lo, hi]` inclusive.

---

## 2. Arrow Part Layer: `LOBP` v1 (`Format::Single`, `.lobp`)

Each `LOBP` v1 part is completely self-contained (no cross-part dictionary or
order-book state).

```
[0..4]     magic:      "LOBP" (4 B)
[4]        version:    1 (u8)
[5]        flags:      0 (u8, reserved)
[6..8]     reserved:   0 (u16 LE)
[8..12]    rows:       u32 LE (1..=i32::MAX)
[12..20]   min_ts:     i64 LE (minimum primary timestamp in this part)
[20..28]   max_ts:     i64 LE (maximum primary timestamp in this part, >= min_ts)
[28..32]   schema_len: u32 LE
[32..]     schema_ipc: [u8; schema_len]   (Arrow IPC MetadataV5 Schema message)
           constants:  For each constant Utf8 column in schema field order:
                         len: u32 LE
                         utf8_bytes: [u8; len]
           core_body:  See Section 4
[end-4..]  part_crc32: u32 LE (CRC-32 over all preceding bytes of the part)
```

### Supported Arrow Column Roles

A valid `LOBP` v1 Arrow schema contains unique column names, zero nulls, and:

- **Primary timestamp (required):** `ts` or `timestamp` (`Int64` or `Timestamp`).
- **Side (required):** `side` (`Utf8`, values `"bid"` or `"ask"`) or `side_is_bid` (`Boolean`).
- **Price (required):** `price` (`Float64`).
- **Quantity (required):** `qty`, `size`, or `amount` (`Float64`).
- **Optional roles:**
  - Secondary timestamp: `cts`, `local_timestamp`, or `receipt_timestamp` (`Int64` or `Timestamp`); defaults to primary timestamp when absent.
  - Update ID: `u` or `update_id` (`Int64` or `Timestamp`); defaults to `0`.
  - Sequence number: `seq` or `sequence_number` (`Int64` or `Timestamp`); defaults to `0`.
  - Snapshot indicator: `is_snapshot` (`Boolean`); defaults to `false`.
- **Additional columns:** Allowed only as `Utf8` columns whose value is constant
  across all rows in the part (for example, `exchange` and `symbol`).

---

## 3. Standalone Core Envelope: `LOBC` v1 (Arrow-Free, `.lobc`)

For callers using `--no-default-features` (`lobz::core::encode_book` / `decode_book`):

```
[0..4]     magic:      "LOBC" (4 B)
[4]        version:    1 (u8)
[5]        flags:      0 (u8, reserved)
[6..8]     reserved:   0 (u16 LE)
[8..12]    rows:       u32 LE (1..=i32::MAX)
[12..]     core_body:  See Section 4
[end-4..]  crc32:      u32 LE (CRC-32 over all preceding bytes)
```

---

## 4. Core Binary Payload (`core_body`)

The core payload encodes `rows` ordered L2 updates (grouped into frames of
consecutive rows sharing `(ts, cts, u, seq, snap)` with `bids` bid rows followed
by `asks` ask rows).

```
price_scale: u8 (0..=9, exact base-10 decimal places for prices)
qty_scale:   u8 (0..=9, exact base-10 decimal places for quantities)
price_lo:    u64 LE (minimum scaled integer price)
price_step:  u64 LE (GCD tick step >= 1)
price_span:  u32 LE (number of grid slots: (hi - lo)/step + 1, 1..=2^20)
meta_len:    u32 LE
meta_bytes:  [u8; meta_len]      (Section 4.1)
dict_len:    u32 LE
dict_pco:    [u8; dict_len]      (Pcodec standalone u32 vocabulary, Section 4.2)
freq_len:    u32 LE
freq_pco:    [u8; freq_len]      (Pcodec standalone u16 rANS tables, Section 4.4)
tail_bits:   u64 LE              (exact count of raw literal bits)
tail_bytes:  [u8; ceil(tail_bits / 8)]  (unused high bits of last byte MUST be 0)
price_ans_len: u32 LE            (even, >= 16)
price_ans:     [u8; price_ans_len] (4-way interleaved 12-bit rANS stream for price codes, Section 4.5)
cmd_ans_len:   u32 LE            (even, >= 16)
cmd_ans:       [u8; cmd_ans_len]   (4-way interleaved 12-bit rANS stream for quantity commands, Section 4.5)
arg_ans_len:   u32 LE            (even, >= 16)
arg_ans:       [u8; arg_ans_len]   (4-way interleaved 12-bit rANS stream for quantity arguments, Section 4.5)
```

### Decimal Integrity Bounds

- `price_lo + price_step * (price_span - 1) < 10^17` (checked overflow).
- Every decoded scaled integer quantity `q < 10^17`.
- Restored IEEE-754 `f64` values are computed as
  `(price_lo + price_step * idx) as f64 / 10^price_scale` and
  `q as f64 / 10^qty_scale`. Encoders reject inputs where this does not match
  `x.to_bits()` (including `-0.0`, `NaN`, `±inf`, or negative values).

### 4.1 Frame Metadata (`meta_bytes`)

Encodes `F` frames (`0 <= F <= rows`, sum of `bids + asks == rows`):

1. `frame_count: u32 LE`, `step: u64 LE` (dominant positive timestamp period, `>= 1`).
2. **Primary timestamp `ts`:** 1-byte mode tag:
   - `0`: Pcodec lane of wrapped `i64` first differences (`ts[i] - ts[i-1]`).
   - `1`: `origin: u64 LE`, followed by Pcodec lane of tick delta `(tick[i] - tick[i-1])` where `tick = (ts - origin) / step`, plus Pcodec lane of phase `(ts - origin) % step` (each phase MUST be `< step`).
   - `2`: centered grid PLL: `origin: u64 LE`, followed by Pcodec lane of rounded tick delta (`dtick`), plus delta-coded Pcodec lane of signed centered residuals `rem` such that `ts = origin + tick * step + rem` (`u64` range checked).
   - `3`: step-PLL: `origin: u64 LE`, followed by Pcodec lane of step multiples `k` and Pcodec lane of signed centered residuals `err` such that `ts[i] = ts[i-1] + (k * step + err)`.
3. **Side counts & snapshot flag:** 1-byte mode tag:
   - `0`: lane of `bids | (snap << 32)`, followed by 16-bucket grouped lanes of `asks` conditioned on `min(bids, 2)`.
   - `1`: separate `snap` lane (`0` or `1`), followed by 16 causal length-prefixed buckets of `total - 1` conditioned on `count_group(prev_total)`, followed by 16-bucket grouped lanes of `bids` conditioned on `count_group(total)`.
   - `2`: separate `snap` lane (`0` or `1`), followed by 8 causal length-prefixed buckets of `bids` conditioned on `min(prev_bids, 3) + 4 * (prev_asks > 0)`, followed by 9 causal length-prefixed buckets of `asks` conditioned on `min(bids, 2) + 3 * min(prev_asks, 2)`.
   - Every decoded frame MUST satisfy `snap <= 1` and `bids + asks >= 1`.
4. **Latency `cts - ts`:** 1-byte mode tag:
   - `0`: single lane (`delta=true`).
   - `1`: 16-bucket grouped by `floor(log2(bids + asks)).min(7)` (`delta=true`).
   - `2`: first differences `lag[i] - lag[i-1]` in 16 buckets conditioned on `dt_group(ts[i] - ts[i-1])` (`0` if `dt == 0`, else `(1 + floor(log2(dt))).min(15)`).
5. **Update ID `u`:** single Pcodec lane of first differences `u[i] - u[i-1]`.
6. **Sequence `seq`:** 1-byte mode tag:
   - `0`: single lane of first differences.
   - `1`: 16-bucket grouped by `((cts[i] - cts[i-1]) * 8 / step).min(15)`.
   - `2`: same 16-bucket grouping of residuals after subtracting a rolling linear rate forecast from the past up to 33 frames.
   - `3`: residuals `dseq - (bids + asks)` in 16 buckets conditioned on `count_group(bids + asks)`.

Each Pcodec lane is encoded as `len: u32 LE`, `unit: i64 LE (>= 1)`:
- If `len == 0`, all values in the lane equal `unit` (constant lane).
- Otherwise, `len` bytes hold a Pcodec standalone `i64` stream multiplied by `unit` on decode.
- Causal length-prefixed buckets prepend `bucket_count: u32 LE` before each bucket's lane; bucket counts MUST sum to `F`.

### 4.2 Quantity Vocabulary (`dict_pco`)

A Pcodec standalone stream of `u32` entries (bounded by `min(2^20, 2 * rows / 16)`),
each strictly in `1..2^20`, selected by descending observed frequency of absolute
quantities and change magnitudes occurring at least 16 times, then sorted
ascending within each equal-code-length rank bucket (`32..40, 40..48, 48..56, 56..64, 64..80, ...`)
so delta-coded Pcodec storage shrinks without altering symbol code lengths.

Mapping between rank `r` and value `v`:
- If `r < symbols.len()`: `v = symbols[r]`.
- Else: `v = r - symbols.len()`.

### 4.3 Stateful L2 Predictor (`levels.rs`)

Maintains per side (`bid`, `ask`):
- An active-level bitmap `Grid` over `0..price_span` (bids are indexed in reverse from best bid `span - 1 - price_idx`, asks from `price_idx`), tracking `min` (best active slot) and `max` (deepest active slot).
- Per-level state: `last` quantity, `older` quantity, 12-entry FIFO `recent` of signed quantity deltas (`last - next`, reset on `v == 0`), and `previous` row index.
- Shared 4,096-entry recent lot ring `Lots` observing every non-zero changed quantity and change magnitude.

For each level update `(side, i)` within a frame:
1. **Price code:**
   - Even code `2 * r`: `r`-th active level at or beyond `start` (`Grid::select(start, r)`).
   - `code == 1`: repeats previous frame's first touched slot `h.first`.
   - `code % 4 == 1 && code <= 29`: signed zigzag offset from `grid.max` (`(code - 5) / 4`).
   - `code % 4 == 3`: `((code - 3) / 4)`-th **inactive** level at or beyond `start` (`Grid::select_inactive(start, (code - 3) / 4)`).
   - Otherwise (`code % 4 == 1 && code > 29`): negative signed zigzag offset from `start` (`inv((code - 31) / 2)`).
2. **Quantity command `tag` (`0..=7`) and optional argument:**
   - `0`: remove (`q = 0`)
   - `1`: restore previous (`q = level.older`)
   - `2`: unchanged (`q = level.last`)
   - `3`: absolute vocabulary/literal amount (`q = dict.value(arg)`)
   - `4`: signed delta via vocabulary (`mag = dict.value(arg / 2)`, sign = `arg & 1`)
   - `5`: recent lot ring (`q = lots.get(arg)`)
   - `6`: signed delta via recent lot ring (`mag = lots.get(arg / 2)`, sign = `arg & 1`)
   - `7`: close an opposite lifetime move (`q = level.last + level.recent[arg]`)

### 4.4 Symbol Tokenization, Context Lattice, and Clustered Frequency Tables

There are `17,376` fixed contexts (`2,688` price + `12,288` command + `2,400` argument).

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

**Clustered frequency section (`freq_pco`):**
Contexts are partitioned into `n_clusters` shared sparse probability tables (`<= 17,376`)
plus zero-bit constant mappings for single-symbol contexts:
- `n_clusters: u16 LE`
- Five length-prefixed (`u32 LE`) Pcodec standalone `u16` streams (no trailing bytes):
  1. `active_deltas`: gap-1 delta-coded active context IDs in `0..17376`.
  2. `active_map` (same length as `active_deltas`): `m < n_clusters` selects cluster `m`; `m in n_clusters..n_clusters+256` maps to constant symbol `m - n_clusters` (consumes no symbols from the rANS stream).
  3. `cl_k` (`n_clusters` entries): active symbol count `k` (`2..=256`) per cluster.
  4. `cl_sym_deltas` (`sum(cl_k)` entries): per cluster, `k` gap-1 delta-coded strictly increasing symbol values in `0..=255`.
  5. `cl_freqs` (`sum(cl_k) - n_clusters` entries): per cluster, `k - 1` strictly positive `u16` frequencies summing to `< 4096`; the final active symbol receives `4096 - sum`.

### 4.5 Three-Stream 4-Way Interleaved 12-Bit Sparse Alias-Table rANS (`price_ans`, `cmd_ans`, `arg_ans`)

Non-constant symbols are split into three independent rANS streams by family
(price codes, quantity commands, and quantity arguments), each carrying four
interleaved state registers (`states[0..4]`) cycling `lane = i & 3` so
renormalization and multiply latency stay off the critical path on both encode
and decode. Constant contexts bypass the rANS stream completely.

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
  - At end-of-stream, cursor MUST be `0` and all four lanes MUST equal `RANS_L` for all three streams.

---

## 5. Conformance Fixtures

Binary conformance fixtures in `tests/fixtures/` (`golden_core.lobc`,
`golden_single.lobp`, `golden_blocked.lobz`) pin the exact wire layout of Draft
v1 across platforms.
