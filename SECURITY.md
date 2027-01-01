# Security Policy

## Decoder Hardening

Because `lobz` parses binary archive files that may originate from untrusted
storage or third-party data feeds, the decoder enforces the following invariants:

1. **Zero `unsafe` code** (`#![forbid(unsafe_code)]` across the crate and CLI).
2. **Pre-allocation bounds:** Every part decode enforces caller-configured
   `Options::rows` and `Options::max_bytes` (covering both encoded payload size
   and logical expanded Arrow column bytes, including expanded constant strings)
   before allocating output arrays.
3. **Price grid ceiling:** Decoded price spans are strictly capped at
   `MAX_PRICE_SPAN` (`2^20` tick slots).
4. **End-to-end integrity:** Every `LOBC` block, `LOBP` part, and `LOBZ`
   container is protected by IEEE CRC-32; the rANS decoder additionally enforces
   exact termination at the sentinel state `RANS_L = 65536` with zero unconsumed
   bytes or literal padding bits.
5. **Property-based & fuzz testing:** Decoder paths are tested against mutated,
   truncated, and arbitrary byte inputs via `proptest` and `cargo-fuzz` targets
   under `fuzz/`.

## Reporting a Vulnerability

If you discover a panic, unbounded allocation (decompression bomb), integer
overflow, or silent data corruption bug when decoding crafted input, please
report it privately with a minimal reproducing byte sequence before opening a
public issue.
