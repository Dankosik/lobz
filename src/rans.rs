//! Self-contained 4-way interleaved 12-bit sparse alias-table rANS entropy
//! coder with deterministic pure-integer KL quantization and branchless
//! renormalization.
//!
//! Wire parameters:
//! - Probability scale: `SCALE = 1 << 12 = 4096`.
//! - Renormalization lower bound: `RANS_L = 1 << 16 = 65536`.
//! - Renormalization unit: 16-bit unsigned integer written little-endian.
//! - Interleaving: `LANES = 4` independent state registers per symbol family
//!   stream (`price`, `command`, `argument`) cycling `lane = i & 3`.
//! - Active clusters carry `2..=256` distinct symbols in strictly increasing
//!   order, each with strictly positive quantized frequency `>= 1` summing to
//!   `4096`. Single-symbol contexts bypass the rANS stream completely via
//!   zero-bit constant tables.
//! - Slot mapping: deterministic Vose/Walker alias table (Fabian Giesen's
//!   `ryg_rans` alias method) with `K = n_active.next_power_of_two()` buckets
//!   of size `4096 / K`. Every decoder bucket packs into a single 8-byte `u64`
//!   (carrying both `primary_sym` and `alias_sym`) inside one contiguous
//!   reusable arena, giving O(1) branchless decoding with one memory load per
//!   symbol and zero per-context heap allocations.
//! - Encoder starts at `states = [RANS_L; 4]`, encodes symbols in reverse order
//!   in parallel 4-symbol quads (exposing 4x ILP and MLP), and appends the four
//!   final 32-bit states as 16 little-endian bytes.
//! - Decoder initializes `states` from the final 16 bytes, consumes 16-bit
//!   words backwards branchlessly, and requires `states == [RANS_L; 4]` with
//!   zero remaining words at end-of-stream.

use crate::error::{Error, Result};

/// Precision of quantized symbol probabilities in bits (`1 << 12 = 4096`).
pub(crate) const SCALE_BITS: u32 = 12;
/// Total quantized probability mass per active cluster.
pub(crate) const SCALE: u32 = 1 << SCALE_BITS;
const SCALE_MASK: u32 = SCALE - 1;
/// Normalization lower bound and required initial/final sentinel state.
pub(crate) const RANS_L: u32 = 1 << 16;
/// Number of interleaved rANS lanes per symbol family stream.
pub(crate) const LANES: usize = 4;
/// Minimum total hits in a cluster before building a direct 4096-entry O(1)
/// remap slice in [`EncodeArena::remap`].
pub(crate) const ENCODE_REMAP_HITS: u64 = 1024;
/// Sentinel `shift` marking a zero-bit constant symbol in [`DecodeTable`].
const CONST_SHIFT: u8 = u8::MAX;
/// Maximum `spans` offset representable in cold [`EncEntry::meta`] (20 bits).
const MAX_COLD_SPANS: usize = 1 << 20;

/// Compares marginal KL gains `c_a * ln((f_a + 1) / f_a)` vs
/// `c_b * ln((f_b + 1) / f_b)` using exact 128-bit integer 2-term Padé ratios
/// `c * (3 * (2f + 1)^2 + 1) / (2f + 1)^3` (platform-independent, zero libm,
/// relative accuracy < 0.14% at `f = 1` and < 1e-7 for `f >= 10`).
#[inline]
fn kl_step_gt(c_a: u32, f_a: u16, c_b: u32, f_b: u16) -> bool {
    let da = 2 * u64::from(f_a) + 1;
    let db = 2 * u64::from(f_b) + 1;
    let num_a = u128::from(c_a) * u128::from(3 * da * da + 1);
    let den_a = u128::from(da) * u128::from(da) * u128::from(da);
    let num_b = u128::from(c_b) * u128::from(3 * db * db + 1);
    let den_b = u128::from(db) * u128::from(db) * u128::from(db);
    num_a * den_b > num_b * den_a
}

/// Quantizes raw symbol counts (`>= 2` non-zero entries among `<= 256` symbols)
/// into strictly positive 12-bit frequencies summing to [`SCALE`], omitting
/// zero-count symbols and minimizing KL divergence via deterministic pure-integer
/// marginal-gain allocation.
///
/// Writes strictly increasing active symbols into `syms_out`, their matching
/// frequencies into `freqs_out`, and returns the total raw symbol count.
pub(crate) fn quantize_kl_into(
    counts: &[u32],
    syms_out: &mut Vec<u8>,
    freqs_out: &mut Vec<u16>,
) -> Result<u64> {
    if counts.len() > 256 {
        return Err(Error::invalid_input("rANS alphabet exceeds 256 symbols"));
    }
    syms_out.clear();
    freqs_out.clear();
    let mut nz_counts = [0u32; 256];
    let mut n = 0usize;
    let mut total = 0u64;
    for (sym, &c) in counts.iter().enumerate() {
        if c > 0 {
            syms_out.push(sym as u8);
            nz_counts[n] = c;
            n += 1;
            total += u64::from(c);
        }
    }
    if n < 2 || total == 0 {
        return Err(Error::invalid_input(
            "rANS cluster must contain at least 2 active symbols",
        ));
    }

    let mut sum = 0u32;
    let total128 = u128::from(total);
    let scale128 = u128::from(SCALE);
    for &c in &nz_counts[..n] {
        let f = ((u128::from(c) * scale128) / total128).max(1) as u16;
        freqs_out.push(f);
        sum += u32::from(f);
    }

    while sum < SCALE {
        let mut best = 0usize;
        for i in 1..n {
            if kl_step_gt(nz_counts[i], freqs_out[i], nz_counts[best], freqs_out[best]) {
                best = i;
            }
        }
        freqs_out[best] += 1;
        sum += 1;
    }

    while sum > SCALE {
        let mut worst = usize::MAX;
        for i in 0..n {
            if freqs_out[i] <= 1 {
                continue;
            }
            if worst == usize::MAX
                || kl_step_gt(
                    nz_counts[worst],
                    freqs_out[worst] - 1,
                    nz_counts[i],
                    freqs_out[i] - 1,
                )
            {
                worst = i;
            }
        }
        if worst == usize::MAX {
            return Err(Error::invalid_input("rANS quantization sum overflow"));
        }
        freqs_out[worst] -= 1;
        sum -= 1;
    }

    debug_assert_eq!(freqs_out.iter().map(|&f| u32::from(f)).sum::<u32>(), SCALE);
    Ok(total)
}

#[derive(Clone, Copy)]
struct EncSpan {
    end_r: u16,
    slot_add: u16,
}

/// Compact 16-byte per-symbol alias encoder entry (4 entries per cache line).
///
/// `meta` bit layout:
/// - `bits 0..12`:  `freq` (`1..=4095`; `0` marks an unseen symbol)
/// - `bits 12..24`: `own_limit` (`0..=2048`)
/// - `bits 24..28`: `shift` (`0` = hot O(1) `remap` lookup; `4..=11` = cold `spans` path)
/// - `bits 28..36`: `span_len` (`0..=255`, cold path only)
/// - hot (`shift == 0`): `bits 36..64`: `remap` base offset (28 bits)
/// - cold (`shift != 0`): `bits 36..56`: `spans` base offset (20 bits),
///   `bits 56..64`: compacted bucket index `own_bucket` (`0..=255`)
#[derive(Clone, Copy, Default)]
struct EncEntry {
    /// Exact 64-bit reciprocal `ceil(2^63 / freq)` for every `freq in 1..=4095`.
    /// For every `state < freq << 20`, `((state as u128 * rcp as u128) >> 63) as u32 == state / freq`.
    rcp: u64,
    meta: u64,
}

impl EncEntry {
    #[inline]
    const fn pack_hot(freq: u16, offset: u32) -> u64 {
        (freq as u64) | ((offset as u64) << 36)
    }

    #[inline]
    const fn pack_cold(
        freq: u16,
        own_limit: u16,
        shift: u8,
        span_len: u8,
        offset: u32,
        own_bucket: u8,
    ) -> u64 {
        (freq as u64)
            | ((own_limit as u64) << 12)
            | ((shift as u64) << 24)
            | ((span_len as u64) << 28)
            | (((offset & 0xF_FFFF) as u64) << 36)
            | ((own_bucket as u64) << 56)
    }

    #[inline]
    const fn freq(self) -> u32 {
        (self.meta & 0xFFF) as u32
    }
}

/// Handle to one active cluster's encoder entries inside [`EncodeArena`].
#[derive(Clone, Copy, Default)]
pub(crate) struct EncodeTable {
    entry_start: u32,
    alphabet: u16,
}

impl EncodeTable {
    #[inline]
    pub(crate) const fn constant() -> Self {
        Self {
            entry_start: u32::MAX,
            alphabet: 0,
        }
    }

    #[inline]
    pub(crate) const fn is_const(self) -> bool {
        self.alphabet == 0 && self.entry_start == u32::MAX
    }
}

/// Hybrid flat arena holding all active sparse alias encoder tables.
#[derive(Default)]
pub(crate) struct EncodeArena {
    entries: Vec<EncEntry>,
    remap: Vec<u16>,
    spans: Vec<EncSpan>,
    rem_freq: Vec<u32>,
    own_limits: Vec<u16>,
    small: Vec<u8>,
    large: Vec<u8>,
    per_sym_counts: Vec<u16>,
    per_sym_cursor: Vec<u32>,
    temp_donors: Vec<(u8, EncSpan)>,
}

impl EncodeArena {
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.remap.clear();
        self.spans.clear();
    }

    /// Builds a compacted sparse alias encoder table for strictly increasing
    /// `syms` (`2..=256`) with strictly positive `freqs` summing to [`SCALE`].
    pub(crate) fn build_sparse(
        &mut self,
        syms: &[u8],
        freqs: &[u16],
        hot: bool,
    ) -> Result<EncodeTable> {
        let n = syms.len();
        if n != freqs.len() || !(2..=256).contains(&n) {
            return Err(Error::corrupt("invalid sparse rANS alphabet size"));
        }
        let mut sum = 0u32;
        for i in 0..n {
            if i > 0 && syms[i] <= syms[i - 1] {
                return Err(Error::corrupt("non-increasing sparse rANS symbols"));
            }
            let f = freqs[i];
            if f == 0 {
                return Err(Error::corrupt("zero rANS symbol frequency"));
            }
            sum += u32::from(f);
        }
        if sum != SCALE {
            return Err(Error::corrupt("rANS frequencies do not sum to 4096"));
        }

        let k = n.next_power_of_two();
        let k_bits = k.trailing_zeros();
        let shift = (SCALE_BITS - k_bits) as u8;
        let bucket_size = 1u32 << shift;
        let alphabet = usize::from(syms[n - 1]) + 1;

        self.rem_freq.clear();
        self.rem_freq.resize(k, 0);
        for (j, &f) in freqs.iter().enumerate() {
            self.rem_freq[j] = u32::from(f);
        }

        let entry_start = self.entries.len() as u32;
        self.entries
            .resize(self.entries.len() + alphabet, EncEntry::default());

        self.small.clear();
        self.large.clear();
        for s in 0..k {
            if self.rem_freq[s] < bucket_size {
                self.small.push(s as u8);
            } else {
                self.large.push(s as u8);
            }
        }

        let use_hot = hot || self.spans.len() + k >= MAX_COLD_SPANS;
        if use_hot {
            let remap_base = self.remap.len() as u32;
            self.remap.resize(self.remap.len() + SCALE as usize, 0);
            let mut sym_offset = remap_base;
            for (&sym, &f) in syms.iter().zip(freqs) {
                self.entries[entry_start as usize + usize::from(sym)] = EncEntry {
                    rcp: (1u64 << 63).div_ceil(u64::from(f)),
                    meta: EncEntry::pack_hot(f, sym_offset),
                };
                sym_offset += u32::from(f);
            }

            while let Some(s) = self.small.pop() {
                let s_idx = usize::from(s);
                let d = self.rem_freq[s_idx];
                let slot_base = (s_idx as u16) << shift;
                if s_idx < n && d > 0 {
                    let s_sym = usize::from(syms[s_idx]);
                    let dst = (self.entries[entry_start as usize + s_sym].meta >> 36) as usize;
                    for r in 0..d as usize {
                        self.remap[dst + r] = slot_base + r as u16;
                    }
                }
                let l = self
                    .large
                    .pop()
                    .ok_or_else(|| Error::corrupt("invalid rANS alias frequency sum"))?;
                let l_idx = usize::from(l);
                let need = bucket_size - d;
                let new_rem = self.rem_freq[l_idx]
                    .checked_sub(need)
                    .ok_or_else(|| Error::corrupt("invalid rANS alias underflow"))?;
                self.rem_freq[l_idx] = new_rem;

                let l_sym = usize::from(syms[l_idx]);
                let dst = (self.entries[entry_start as usize + l_sym].meta >> 36) as usize
                    + new_rem as usize;
                let tail_slot_base = slot_base + d as u16;
                for i in 0..need as usize {
                    self.remap[dst + i] = tail_slot_base + i as u16;
                }

                if new_rem < bucket_size {
                    self.small.push(l);
                } else {
                    self.large.push(l);
                }
            }
            for &l in &self.large {
                let l_idx = usize::from(l);
                let slot_base = (l_idx as u16) << shift;
                if l_idx < n {
                    let l_sym = usize::from(syms[l_idx]);
                    let dst = (self.entries[entry_start as usize + l_sym].meta >> 36) as usize;
                    for r in 0..bucket_size as usize {
                        self.remap[dst + r] = slot_base + r as u16;
                    }
                }
            }
        } else {
            self.own_limits.clear();
            self.own_limits.resize(n, 0);
            self.per_sym_counts.clear();
            self.per_sym_counts.resize(n, 0);
            self.temp_donors.clear();

            while let Some(s) = self.small.pop() {
                let s_idx = usize::from(s);
                let d = self.rem_freq[s_idx];
                if s_idx < n {
                    self.own_limits[s_idx] = d as u16;
                }
                let l = self
                    .large
                    .pop()
                    .ok_or_else(|| Error::corrupt("invalid rANS alias frequency sum"))?;
                let need = bucket_size - d;
                let l_idx = usize::from(l);
                let end_r = self.rem_freq[l_idx] as u16;
                let new_rem = self.rem_freq[l_idx]
                    .checked_sub(need)
                    .ok_or_else(|| Error::corrupt("invalid rANS alias underflow"))?;
                self.rem_freq[l_idx] = new_rem;
                let alias_bias = new_rem - d;
                let slot_add = ((u16::from(s)) << shift).wrapping_sub(alias_bias as u16);
                self.temp_donors.push((l, EncSpan { end_r, slot_add }));
                self.per_sym_counts[l_idx] += 1;

                if new_rem < bucket_size {
                    self.small.push(l);
                } else {
                    self.large.push(l);
                }
            }
            for &l in &self.large {
                let l_idx = usize::from(l);
                if l_idx < n {
                    self.own_limits[l_idx] = bucket_size as u16;
                }
            }

            let base_span = self.spans.len() as u32;
            let total_spans = self.temp_donors.len();
            if total_spans > 0 {
                self.spans.resize(
                    self.spans.len() + total_spans,
                    EncSpan {
                        end_r: 0,
                        slot_add: 0,
                    },
                );
                self.per_sym_cursor.clear();
                self.per_sym_cursor.resize(n, 0);
            }
            let mut cursor = base_span;
            for (j, (&sym, &f)) in syms.iter().zip(freqs).enumerate() {
                let cnt = self.per_sym_counts[j];
                let off = if cnt > 0 { cursor } else { 0 };
                self.entries[entry_start as usize + usize::from(sym)] = EncEntry {
                    rcp: (1u64 << 63).div_ceil(u64::from(f)),
                    meta: EncEntry::pack_cold(
                        f,
                        self.own_limits[j],
                        shift,
                        cnt as u8,
                        off,
                        j as u8,
                    ),
                };
                if cnt > 0 {
                    cursor += u32::from(cnt);
                    self.per_sym_cursor[j] = cursor;
                }
            }
            for &(bucket, span) in &self.temp_donors {
                let idx = usize::from(bucket);
                self.per_sym_cursor[idx] -= 1;
                self.spans[self.per_sym_cursor[idx] as usize] = span;
            }
        }

        Ok(EncodeTable {
            entry_start,
            alphabet: alphabet as u16,
        })
    }

    #[cold]
    #[inline(never)]
    fn resolve_cold(&self, meta: u64, r: u32, shift: u32) -> u32 {
        let own_limit = ((meta >> 12) & 0xFFF) as u32;
        if r < own_limit {
            let own_bucket = (meta >> 56) as u32;
            (own_bucket << shift) + r
        } else {
            let r16 = r as u16;
            let start = ((meta >> 36) & 0xF_FFFF) as usize;
            let len = ((meta >> 28) & 0xFF) as usize;
            let spans = &self.spans[start..start + len];
            let idx = if len <= 8 {
                let mut k = 0usize;
                for &sp in spans {
                    k += usize::from(sp.end_r <= r16);
                }
                k
            } else {
                spans.partition_point(|sp| sp.end_r <= r16)
            };
            u32::from(r16.wrapping_add(spans[idx].slot_add))
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn resolve_slot(&self, meta: u64, r: u32) -> u32 {
        let shift = ((meta >> 24) & 0xF) as u32;
        if shift == 0 {
            u32::from(self.remap[(meta >> 36) as usize + r as usize])
        } else {
            self.resolve_cold(meta, r, shift)
        }
    }
}

/// Packed 8-byte sparse alias-table bucket layout:
/// - `bits 0..12`:  `divider` (`0..=2048`)
/// - `bits 12..20`: `alias_sym` (`0..=255`)
/// - `bits 20..32`: `primary_freq` (`0..=4095`)
/// - `bits 32..44`: `alias_freq` (`1..=4095`)
/// - `bits 44..56`: `alias_bias` (`alias_offset - divider`, `0..=4095`)
/// - `bits 56..64`: `primary_sym` (`0..=255`)
#[inline]
const fn pack_bucket(
    divider: u32,
    primary_sym: u8,
    alias_sym: u8,
    primary_freq: u16,
    alias_freq: u16,
    alias_bias: u32,
) -> u64 {
    (divider as u64)
        | ((alias_sym as u64) << 12)
        | ((primary_freq as u64) << 20)
        | ((alias_freq as u64) << 32)
        | ((alias_bias as u64) << 44)
        | ((primary_sym as u64) << 56)
}

/// Compact 8-byte handle to one context's decode behavior:
/// - `shift == 0`: inactive context
/// - `shift == u8::MAX`: zero-bit constant symbol stored in `base as u8`
/// - `shift in 4..=11`: sparse alias table at `DecodeArena::buckets[base..]`
#[derive(Clone, Copy, Default)]
pub(crate) struct DecodeTable {
    base: u32,
    shift: u8,
}

impl DecodeTable {
    #[inline]
    pub(crate) const fn constant(sym: u8) -> Self {
        Self {
            base: sym as u32,
            shift: CONST_SHIFT,
        }
    }

    #[inline]
    pub(crate) const fn is_active(self) -> bool {
        self.shift != 0
    }

    #[inline]
    pub(crate) const fn is_const(self) -> bool {
        self.shift == CONST_SHIFT
    }

    #[inline]
    pub(crate) const fn const_sym(self) -> u8 {
        self.base as u8
    }
}

/// Flat reusable arena holding all active clusters' 8-byte sparse alias buckets.
#[derive(Default)]
pub(crate) struct DecodeArena {
    buckets: Vec<u64>,
    rem_freq: Vec<u32>,
    small: Vec<u8>,
    large: Vec<u8>,
}

impl DecodeArena {
    pub(crate) fn clear(&mut self) {
        self.buckets.clear();
    }

    /// Builds a compacted sparse alias decode table from strictly increasing
    /// `syms` (`2..=256`) and strictly positive `freqs` summing to [`SCALE`].
    pub(crate) fn build_sparse(&mut self, syms: &[u8], freqs: &[u16]) -> Result<DecodeTable> {
        let n = syms.len();
        if n != freqs.len() || !(2..=256).contains(&n) {
            return Err(Error::corrupt("invalid sparse rANS alphabet size"));
        }
        let mut sum = 0u32;
        for i in 0..n {
            if i > 0 && syms[i] <= syms[i - 1] {
                return Err(Error::corrupt("non-increasing sparse rANS symbols"));
            }
            let freq = freqs[i];
            if freq == 0 {
                return Err(Error::corrupt("invalid rANS symbol frequency"));
            }
            sum += u32::from(freq);
        }
        if sum != SCALE {
            return Err(Error::corrupt("rANS frequencies do not sum to 4096"));
        }

        let k = n.next_power_of_two();
        let k_bits = k.trailing_zeros();
        let shift = (SCALE_BITS - k_bits) as u8;
        let bucket_size = 1u32 << shift;

        self.rem_freq.clear();
        self.rem_freq.resize(k, 0);
        for (j, &freq) in freqs.iter().enumerate() {
            self.rem_freq[j] = u32::from(freq);
        }

        self.small.clear();
        self.large.clear();
        for s in 0..k {
            if self.rem_freq[s] < bucket_size {
                self.small.push(s as u8);
            } else {
                self.large.push(s as u8);
            }
        }

        let base = self.buckets.len() as u32;
        self.buckets.resize(self.buckets.len() + k, 0);
        let out = &mut self.buckets[base as usize..base as usize + k];

        while let Some(s) = self.small.pop() {
            let s_idx = usize::from(s);
            let d = self.rem_freq[s_idx];
            let l = self
                .large
                .pop()
                .ok_or_else(|| Error::corrupt("invalid rANS alias frequency sum"))?;
            let l_idx = usize::from(l);
            let need = bucket_size - d;
            let new_rem = self.rem_freq[l_idx]
                .checked_sub(need)
                .ok_or_else(|| Error::corrupt("invalid rANS alias underflow"))?;
            self.rem_freq[l_idx] = new_rem;
            let alias_bias = new_rem - d;
            let (primary_sym, primary_freq) = if s_idx < n {
                (syms[s_idx], freqs[s_idx])
            } else {
                (0, 0)
            };
            out[s_idx] = pack_bucket(
                d,
                primary_sym,
                syms[l_idx],
                primary_freq,
                freqs[l_idx],
                alias_bias,
            );

            if new_rem < bucket_size {
                self.small.push(l);
            } else {
                self.large.push(l);
            }
        }
        for &l in &self.large {
            let l_idx = usize::from(l);
            let f = freqs[l_idx];
            let sym = syms[l_idx];
            out[l_idx] = pack_bucket(bucket_size, sym, sym, f, f, 0);
        }

        Ok(DecodeTable { base, shift })
    }
}

/// 4-way interleaved 12-bit rANS encoder streaming little-endian 16-bit words
/// and four final 32-bit states directly into a caller-owned byte buffer.
pub(crate) struct Encoder<'a> {
    states: [u32; LANES],
    dst: &'a mut Vec<u8>,
    start_len: usize,
}

impl<'a> Encoder<'a> {
    pub(crate) fn new(dst: &'a mut Vec<u8>, expected_symbols: usize) -> Self {
        let start_len = dst.len();
        dst.reserve((expected_symbols * 3 / 4).max(64));
        Self {
            states: [RANS_L; LANES],
            dst,
            start_len,
        }
    }

    #[inline]
    fn lookup_entry(arena: &EncodeArena, table: EncodeTable, symbol: u8) -> Result<EncEntry> {
        let sym_idx = usize::from(symbol);
        if sym_idx >= usize::from(table.alphabet) {
            return Err(Error::corrupt("rANS symbol out of context alphabet"));
        }
        let entry = arena.entries[table.entry_start as usize + sym_idx];
        if entry.freq() == 0 {
            return Err(Error::corrupt("rANS symbol has zero frequency"));
        }
        Ok(entry)
    }

    #[inline]
    pub(crate) fn encode_lane_sym(
        &mut self,
        lane: usize,
        arena: &EncodeArena,
        table: EncodeTable,
        symbol: u8,
    ) -> Result<()> {
        let entry = Self::lookup_entry(arena, table, symbol)?;
        let freq = entry.freq();
        let mut state = self.states[lane];
        if (state >> 20) >= freq {
            self.dst.extend_from_slice(&(state as u16).to_le_bytes());
            state >>= 16;
        }
        let q = ((u128::from(state) * u128::from(entry.rcp)) >> 63) as u32;
        let r = state - q * freq;
        let slot = arena.resolve_slot(entry.meta, r);
        self.states[lane] = (q << SCALE_BITS) + slot;
        Ok(())
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn encode_quad(
        &mut self,
        arena: &EncodeArena,
        tables: [EncodeTable; LANES],
        syms: [u8; LANES],
    ) -> Result<()> {
        let e3 = Self::lookup_entry(arena, tables[3], syms[3])?;
        let e2 = Self::lookup_entry(arena, tables[2], syms[2])?;
        let e1 = Self::lookup_entry(arena, tables[1], syms[1])?;
        let e0 = Self::lookup_entry(arena, tables[0], syms[0])?;

        let f3 = e3.freq();
        let f2 = e2.freq();
        let f1 = e1.freq();
        let f0 = e0.freq();

        let mut s3 = self.states[3];
        let mut s2 = self.states[2];
        let mut s1 = self.states[1];
        let mut s0 = self.states[0];

        // Prepend lanes 1..3 so the retained words are in reverse lane order.
        // When lane 0 emits nothing its bits sit above the retained prefix.
        let b0 = (s0 >> 20) >= f0;
        let b1 = (s1 >> 20) >= f1;
        let b2 = (s2 >> 20) >= f2;
        let b3 = (s3 >> 20) >= f3;
        let mut packed = u64::from(s0 as u16);
        if b1 {
            packed = packed << 16 | u64::from(s1 as u16);
        }
        if b2 {
            packed = packed << 16 | u64::from(s2 as u16);
        }
        if b3 {
            packed = packed << 16 | u64::from(s3 as u16);
        }
        let count = usize::from(b0) + usize::from(b1) + usize::from(b2) + usize::from(b3);
        s0 = if b0 { s0 >> 16 } else { s0 };
        s1 = if b1 { s1 >> 16 } else { s1 };
        s2 = if b2 { s2 >> 16 } else { s2 };
        s3 = if b3 { s3 >> 16 } else { s3 };
        let used = self.dst.len() + 2 * count;
        self.dst.extend_from_slice(&packed.to_le_bytes());
        self.dst.truncate(used);

        let q3 = ((u128::from(s3) * u128::from(e3.rcp)) >> 63) as u32;
        let q2 = ((u128::from(s2) * u128::from(e2.rcp)) >> 63) as u32;
        let q1 = ((u128::from(s1) * u128::from(e1.rcp)) >> 63) as u32;
        let q0 = ((u128::from(s0) * u128::from(e0.rcp)) >> 63) as u32;

        let r3 = s3 - q3 * f3;
        let r2 = s2 - q2 * f2;
        let r1 = s1 - q1 * f1;
        let r0 = s0 - q0 * f0;

        let slot3 = arena.resolve_slot(e3.meta, r3);
        let slot2 = arena.resolve_slot(e2.meta, r2);
        let slot1 = arena.resolve_slot(e1.meta, r1);
        let slot0 = arena.resolve_slot(e0.meta, r0);

        self.states = [
            (q0 << SCALE_BITS) + slot0,
            (q1 << SCALE_BITS) + slot1,
            (q2 << SCALE_BITS) + slot2,
            (q3 << SCALE_BITS) + slot3,
        ];
        Ok(())
    }

    pub(crate) fn encode_packed_symbols(
        &mut self,
        arena: &EncodeArena,
        models: &[EncodeTable],
        symbols: &[u32],
    ) -> Result<()> {
        let rem = symbols.len() & 3;
        let aligned = symbols.len() - rem;
        for idx in (aligned..symbols.len()).rev() {
            let entry = symbols[idx];
            self.encode_lane_sym(
                idx & 3,
                arena,
                models[(entry >> 8) as usize],
                (entry & 255) as u8,
            )?;
        }
        let (quads, _) = symbols[..aligned].as_chunks::<LANES>();
        for &q in quads.iter().rev() {
            let tables = [
                models[(q[0] >> 8) as usize],
                models[(q[1] >> 8) as usize],
                models[(q[2] >> 8) as usize],
                models[(q[3] >> 8) as usize],
            ];
            let syms = [
                (q[0] & 255) as u8,
                (q[1] & 255) as u8,
                (q[2] & 255) as u8,
                (q[3] & 255) as u8,
            ];
            self.encode_quad(arena, tables, syms)?;
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> usize {
        for s in self.states {
            self.dst.extend_from_slice(&s.to_le_bytes());
        }
        self.dst.len() - self.start_len
    }
}

/// Zero-copy 4-way interleaved 12-bit sparse alias-table rANS decoder with
/// branchless O(1) lookup and branchless renormalization.
pub(crate) struct Decoder<'a> {
    words: &'a [[u8; 2]],
    cursor: usize,
    states: [u32; LANES],
    lane: usize,
}

impl<'a> Decoder<'a> {
    pub(crate) fn new(payload: &'a [u8]) -> Result<Self> {
        if payload.is_empty() {
            return Ok(Self {
                words: &[],
                cursor: 0,
                states: [0; LANES],
                lane: 0,
            });
        }
        if payload.len() < 4 * LANES || !payload.len().is_multiple_of(2) {
            return Err(Error::corrupt("invalid rANS payload length"));
        }
        let (head, tail) = payload
            .split_last_chunk::<16>()
            .ok_or_else(|| Error::corrupt("truncated rANS state"))?;
        let mut states = [0u32; LANES];
        for (i, chunk) in tail.as_chunks::<4>().0.iter().enumerate() {
            let state = u32::from_le_bytes(*chunk);
            if state < RANS_L {
                return Err(Error::corrupt("initial rANS state below lower bound"));
            }
            states[i] = state;
        }
        let (words, rem) = head.as_chunks::<2>();
        if !rem.is_empty() {
            return Err(Error::corrupt("odd rANS payload length"));
        }
        Ok(Self {
            cursor: words.len(),
            words,
            states,
            lane: 0,
        })
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn decode(&mut self, arena: &DecodeArena, table: DecodeTable) -> Result<u8> {
        let lane = self.lane;
        self.lane = (lane + 1) & 3;
        let state = self.states[lane];
        let slot = state & SCALE_MASK;
        let shift = table.shift;
        let bucket = (slot >> shift) as usize;
        let pos = slot & ((1u32 << shift) - 1);
        let entry = arena.buckets[table.base as usize + bucket];
        let divider = (entry & 0xFFF) as u32;
        let is_alias = pos >= divider;
        let sym = if is_alias {
            ((entry >> 12) & 0xFF) as u8
        } else {
            (entry >> 56) as u8
        };
        let freq = if is_alias {
            ((entry >> 32) & 0xFFF) as u32
        } else {
            ((entry >> 20) & 0xFFF) as u32
        };
        let bias = if is_alias {
            ((entry >> 44) & 0xFFF) as u32
        } else {
            0
        };
        let next = freq * (state >> SCALE_BITS) + pos + bias;
        if self.cursor > 0 {
            let word = u32::from(u16::from_le_bytes(self.words[self.cursor - 1]));
            let need = next < RANS_L;
            let renormed = (next << 16) | word;
            self.states[lane] = if need { renormed } else { next };
            self.cursor -= usize::from(need);
        } else {
            if next < RANS_L {
                return Err(Error::corrupt("truncated rANS stream"));
            }
            self.states[lane] = next;
        }
        Ok(sym)
    }

    pub(crate) fn finish(self) -> Result<()> {
        if self.cursor != 0
            || (self.states != [RANS_L; LANES]
                && !(self.words.is_empty() && self.states == [0; LANES]))
        {
            return Err(Error::corrupt(
                "rANS stream did not terminate cleanly at sentinel state",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quantize_sparse(counts: &[u32]) -> Result<(Vec<u8>, Vec<u16>)> {
        let mut syms = Vec::new();
        let mut freqs = Vec::new();
        let _ = quantize_kl_into(counts, &mut syms, &mut freqs)?;
        Ok((syms, freqs))
    }

    #[test]
    fn reciprocal_division_is_exact_for_all_12bit_frequencies() {
        for freq in 1u32..=4095 {
            let rcp = (1u64 << 63).div_ceil(u64::from(freq));
            let x_max = freq << 20;
            for x in [
                0u32,
                1,
                freq.saturating_sub(1),
                freq,
                freq + 1,
                RANS_L,
                x_max.saturating_sub(freq),
                x_max - 1,
            ] {
                let q = ((u128::from(x) * u128::from(rcp)) >> 63) as u32;
                assert_eq!(q, x / freq, "mismatch for x={x}, freq={freq}");
            }
        }
    }

    #[test]
    fn sparse_alias_table_bijects_every_quantile_with_gaps_and_full_alphabets() -> Result<()> {
        let mut enc_arena = EncodeArena::default();
        let mut dec_arena = DecodeArena::default();

        // Test dense alphabets plus sparse alphabets with wide gaps up to symbol 255.
        let mut cases: Vec<Vec<u32>> = Vec::new();
        for alphabet in [2usize, 3, 5, 8, 15, 16, 17, 31, 32, 64, 128, 255, 256] {
            let counts: Vec<u32> = (0..alphabet)
                .map(|i| {
                    if i == 0 {
                        50_000
                    } else {
                        ((i * 37) % 19 + 1) as u32
                    }
                })
                .collect();
            cases.push(counts);
        }
        let mut sparse = vec![0u32; 256];
        for (sym, cnt) in [
            (0usize, 10_000u32),
            (7, 500),
            (13, 120),
            (199, 17),
            (255, 1),
        ] {
            sparse[sym] = cnt;
        }
        cases.push(sparse);

        for counts in &cases {
            let (syms, freqs) = quantize_sparse(counts)?;
            for hot in [true, false] {
                enc_arena.clear();
                dec_arena.clear();
                let enc_tbl = enc_arena.build_sparse(&syms, &freqs, hot)?;
                let dec_tbl = dec_arena.build_sparse(&syms, &freqs)?;

                let mut seen_slot = [false; SCALE as usize];
                for (&sym, &f) in syms.iter().zip(&freqs) {
                    let entry = enc_arena.entries[enc_tbl.entry_start as usize + usize::from(sym)];
                    for r in 0..f {
                        let slot = enc_arena.resolve_slot(entry.meta, u32::from(r));
                        assert!(slot < SCALE);
                        assert!(!seen_slot[slot as usize], "duplicate slot {slot}");
                        seen_slot[slot as usize] = true;

                        let shift = dec_tbl.shift;
                        let bucket = (slot >> shift) as usize;
                        let pos = slot & ((1u32 << shift) - 1);
                        let packed = dec_arena.buckets[dec_tbl.base as usize + bucket];
                        let divider = (packed & 0xFFF) as u32;
                        let is_alias = pos >= divider;
                        let d_sym = if is_alias {
                            ((packed >> 12) & 0xFF) as u8
                        } else {
                            (packed >> 56) as u8
                        };
                        let d_freq = if is_alias {
                            ((packed >> 32) & 0xFFF) as u16
                        } else {
                            ((packed >> 20) & 0xFFF) as u16
                        };
                        let d_bias = if is_alias {
                            ((packed >> 44) & 0xFFF) as u32
                        } else {
                            0
                        };
                        let d_rem = (pos + d_bias) as u16;
                        assert_eq!((d_sym, d_freq, d_rem), (sym, f, r));
                    }
                }
                assert!(seen_slot.iter().all(|&x| x));
            }
        }
        Ok(())
    }

    #[test]
    fn quad_output_matches_scalar_for_every_renormalization_mask() -> Result<()> {
        let mut arena = EncodeArena::default();
        let table = arena.build_sparse(&[0, 1], &[2, 4094], true)?;
        for mask in 0u32..16 {
            let states = std::array::from_fn(|lane| {
                let high = 1 + ((mask >> lane) & 1);
                (high << 20) | (0x1234 + lane as u32)
            });
            let mut reference = vec![0x42];
            let mut scalar = Encoder::new(&mut reference, 4);
            scalar.states = states;
            for lane in (0..4).rev() {
                scalar.encode_lane_sym(lane, &arena, table, 0)?;
            }
            scalar.finish();
            let mut actual = vec![0x42];
            let mut quad = Encoder::new(&mut actual, 4);
            quad.states = states;
            quad.encode_quad(&arena, [table; 4], [0; 4])?;
            quad.finish();
            assert_eq!(actual, reference, "mask {mask:04b}");
        }
        Ok(())
    }

    #[test]
    fn roundtrip_sparse_multi_context_skewed_and_uniform() -> Result<()> {
        let c0 = [1000u32, 0, 100, 0, 10, 1, 0, 50];
        let c1 = [1u32; 256];
        let (s0, f0) = quantize_sparse(&c0)?;
        let (s1, f1) = quantize_sparse(&c1)?;
        assert_eq!(s0, vec![0, 2, 4, 5, 7]);
        let mut enc_arena = EncodeArena::default();
        let mut dec_arena = DecodeArena::default();
        let e0 = enc_arena.build_sparse(&s0, &f0, true)?;
        let e1 = enc_arena.build_sparse(&s1, &f1, false)?;
        let d0 = dec_arena.build_sparse(&s0, &f0)?;
        let d1 = dec_arena.build_sparse(&s1, &f1)?;

        let mut seq = Vec::new();
        let mut packed = Vec::new();
        let mut x = 0x1234_5678_9abc_def0_u64;
        for i in 0..5003 {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let (ctx, sym) = if i % 3 == 0 {
                (0usize, s0[((x >> 40) % s0.len() as u64) as usize])
            } else {
                (1usize, (x >> 56) as u8)
            };
            seq.push((ctx, sym));
            packed.push(((ctx as u32) << 8) | u32::from(sym));
        }

        let models = [e0, e1];
        let mut bytes = Vec::new();
        let mut enc = Encoder::new(&mut bytes, packed.len());
        enc.encode_packed_symbols(&enc_arena, &models, &packed)?;
        enc.finish();

        // Zero-frequency symbol in sparse context must be rejected on encode.
        let mut err_buf = Vec::new();
        let mut err_enc = Encoder::new(&mut err_buf, 1);
        assert!(err_enc.encode_lane_sym(0, &enc_arena, e0, 1).is_err());

        let mut dec = Decoder::new(&bytes)?;
        for &(ctx, expected) in &seq {
            let got = dec.decode(&dec_arena, if ctx == 0 { d0 } else { d1 })?;
            assert_eq!(got, expected);
        }
        dec.finish()?;

        assert!(Decoder::new(&bytes[..bytes.len() - 1]).is_err());
        assert!(Decoder::new(&[0; 16]).is_err());
        Ok(())
    }

    #[test]
    fn reject_invalid_sparse_frequency_tables() {
        let mut dec_arena = DecodeArena::default();
        assert!(dec_arena.build_sparse(&[], &[]).is_err());
        assert!(dec_arena.build_sparse(&[0], &[4096]).is_err());
        assert!(dec_arena.build_sparse(&[0, 1], &[4096, 0]).is_err());
        assert!(dec_arena.build_sparse(&[1, 1], &[2048, 2048]).is_err());
        assert!(dec_arena.build_sparse(&[2, 1], &[2048, 2048]).is_err());
        assert!(dec_arena.build_sparse(&[0, 1], &[2048, 2047]).is_err());
        assert!(quantize_sparse(&[5, 0, 0]).is_err());
    }
}
