//! Contextual 3-stream 12-bit sparse alias-table rANS model with deterministic
//! MDL context clustering and split literal-bit stream for lobz.
//!
//! Each symbol belongs to one of 17,376 (v1) or 22,752 (v2) sparse contexts
//! spanning price, command and argument families, partitioned into clusters plus
//! zero-bit constant contexts and coded into three independent rANS streams so
//! renormalization of one family runs off the critical path of the others.
//! Small values (`< 64` for price codes, `< 32` for quantity arguments) map
//! directly to single symbols; larger values split into a coarse log-bucket
//! symbol (preserving protected low flag bits and leading mantissa bits) plus
//! lossless tails written to a separate packed bit tape.

use crate::{
    cluster::{cluster_histograms, finish_cluster_result},
    codec::{read_compact_u16, take, write_compact_u16},
    error::{Error, Result},
    rans::{self, DecodeArena, DecodeTable, EncodeArena, EncodeTable},
};

#[derive(Clone, Copy)]
pub(crate) struct Ctx(pub(crate) u32, pub(crate) u32, pub(crate) u32);

pub(crate) trait Stream {
    const WRITE: bool;
    const OPTIMIZE: bool = false;
    const TRAIN_ONLY: bool = false;
    fn is_v2(&self) -> bool;
    fn init_quantities(&mut self, _values: &[u64], _dictionary: usize) {}
    fn record_matches(&mut self, _pos: usize, _slots: (u8, u8)) {}
    fn matches_at(&self, _pos: usize) -> (u8, u8) {
        (0, 0)
    }
    fn prepare_price_plan(&mut self, _rows: usize) {}
    fn record_price_plan(&mut self, _pos: usize, _plan: u32) {}
    fn price_plan(&self, _pos: usize) -> u32 {
        0
    }
    fn price_at(&self, _: usize, _: u32, _: u64) -> u32 {
        0
    }
    fn cmd_costs_at(&self, _: usize) -> [u16; 8] {
        [0; 8]
    }
    fn min_arg_cost_at(&self, _: usize) -> u32 {
        0
    }
    fn price_code(&mut self, ctx: Ctx, input: u64) -> Result<u64>;
    fn command(&mut self, ctx: Ctx, input: u64) -> Result<u64>;
    fn command_at(&mut self, cid: usize, input: u64) -> Result<u64> {
        let _ = cid;
        Ok(input)
    }
    fn argument(&mut self, ctx: Ctx, input: u64) -> Result<u64>;
    fn argument_at(&mut self, aid: usize, b: u32, input: u64) -> Result<u64> {
        let _ = (aid, b);
        Ok(input)
    }
}

const PRICE: usize = 8 * 7 * 3 * 4 * 4;
const COMMAND_STRIDE: usize = 4 * 4 * 4 * 4 * 3;
const COMMAND: usize = 23 * COMMAND_STRIDE;
const ARGUMENT: usize = 10 * 5 * 4 * 3 * 4;
const CONTEXTS: usize = PRICE + COMMAND + ARGUMENT;

// Both versions reuse the larger allocation. The wire IDs of arguments
// immediately follow the version's own command family.
fn family_ranges(v2: bool) -> [std::ops::Range<usize>; 3] {
    let args = PRICE + if v2 { COMMAND } else { 16 * COMMAND_STRIDE };
    [0..PRICE, PRICE..args, args..args + ARGUMENT]
}

const SMALL: u64 = 32;
const SMALL_PRICE: u64 = 64;
const MAX_PRICE_VALUE: u64 = 1u64 << 30;
const MAX_VALUE: u64 = 1u64 << 61;
const DEFAULT_COST: u16 = 8 * 64;
const MDL_C0_BITS: u32 = 16;
const MDL_C1_BITS: u32 = 10;
const MDL_MAP_BITS: u32 = 18;
const MAX_FAMILY_CLUSTERS: usize = 256;

const _: () = assert!(CONTEXTS < u16::MAX as usize);

#[inline]
fn index_price(Ctx(a, b, d): Ctx) -> usize {
    let (a, b, d) = (a as usize, b as usize, d as usize);
    let depth = (d >> 8) & 3;
    let d = d & 255;
    let n = (b & 15).min(6);
    let tag = match b >> 4 {
        0 => 0,
        1 | 2 => 1,
        _ => 2,
    };
    let gap = if d >= 128 {
        0
    } else if d == 0 {
        1
    } else if d <= 3 {
        2
    } else {
        3
    };
    (((a * 7 + n) * 3 + tag) * 4 + gap) * 4 + depth
}

#[inline]
pub(crate) fn index_command(Ctx(a, b, d): Ctx) -> usize {
    let (a, b, d) = (a as usize, b as usize, d as usize);
    let place = b & 3;
    let prev = match b >> 2 {
        0 => 0,
        1 | 2 => 1,
        3 | 5 => 2,
        _ => 3,
    };
    let gap = match d & 63 {
        0 => 0,
        1..=3 => 1,
        4..=7 => 2,
        _ => 3,
    };
    let depth = (d >> 6) & 3;
    let age = (d >> 8).min(2);
    (((((a - 8) * 4 + place) * 4 + prev) * 4 + gap) * 4 + depth) * 3 + age
}

#[inline]
pub(crate) fn arg_context_base(
    is_zero: u32,
    width_old: u32,
    place: u32,
    gap: u32,
    depth: u32,
) -> usize {
    let w = ((width_old / 3) as usize).min(4);
    let g = match gap & 63 {
        0 => 0,
        1..=4 => 1,
        _ => 2,
    };
    ((((is_zero as usize) * 5 + w) * 4 + place as usize) * 3 + g) * 4 + (depth as usize & 3)
}

pub(crate) const ARG_TAG_STRIDE: usize = 2 * 5 * 4 * 3 * 4;

#[inline]
fn index_argument(Ctx(a, b, d): Ctx) -> usize {
    let (a, b, d) = (a as usize, b as usize, d as usize);
    let w = (b & 31).min(4);
    let place = b >> 5;
    let depth = (d >> 10) & 3;
    let gap = match (d >> 4) & 63 {
        0 => 0,
        1..=4 => 1,
        _ => 2,
    };
    ((((a - 30) * 5 + w) * 4 + place) * 3 + gap) * 4 + depth
}

// Argument contexts with signed delta tags (4 and 6 -> a in {32, 33, 36, 37})
// keep their sign bit in the entropy-coded symbol.
#[inline]
fn arg_protected_bits(Ctx(a, _, _): Ctx) -> u32 {
    u32::from(matches!(a, 32 | 33 | 36 | 37))
}

// Fixed-point log2 approximation in 1/64-bit units (deterministic integer math
// for encoder cost estimation; never affects wire compatibility).
#[inline]
fn log2q6(x: u32) -> i32 {
    let bits = x.ilog2();
    let frac = ((x << (31 - bits)) >> 25) as i32 - 64;
    64 * bits as i32 + frac + ((frac * (64 - frac) * 22 + 2048) >> 12)
}

#[inline]
fn token_with_bits(v: u64, b: u32) -> (usize, u32) {
    if v < SMALL {
        return (v as usize, 0);
    }
    let exp = v.ilog2();
    let n = exp - 2;
    let low = (v & ((1 << b) - 1)) as u32;
    let high = ((v >> (n + b)) & ((1 << (2 - b)) - 1)) as u32;
    (
        (SMALL as u32 + ((exp - 5) << 2) + (high << b) + low) as usize,
        n,
    )
}

/// Price-code tokenization: direct symbols `0..64`, then 8 symbols per octave
/// protecting 2 low flag bits (`b = 2`) plus 1 high mantissa bit (`m = 1`).
/// Covers all values `< MAX_PRICE_VALUE = 2^30` in symbols `0..=255`.
#[inline]
fn token_price_s64(v: u64) -> (usize, u32) {
    if v < SMALL_PRICE {
        return (v as usize, 0);
    }
    let exp = v.ilog2();
    let n = exp - 3;
    let high = ((v >> (n + 2)) & 1) as u32;
    let low = (v & 3) as u32;
    (
        (SMALL_PRICE as u32 + ((n - 3) << 3) + (high << 2) + low) as usize,
        n,
    )
}

/// Reusable direct family-split encoder scratch buffers owned by [`crate::Scratch`].
pub(crate) struct EncodeBuffers {
    price_counts: Vec<[u32; 256]>,
    price_lens: Vec<u16>,
    price_touched: Vec<u16>,

    cmd_counts: Vec<[u32; 8]>,
    cmd_lens: Vec<u8>,
    cmd_totals: Vec<u32>,
    cmd_touched: Vec<u16>,
    cmd_costs: Vec<[u16; 8]>,
    cmd_cost_touched: Vec<u16>,

    arg_counts: Vec<[u32; 256]>,
    arg_lens: Vec<u16>,
    arg_totals: Vec<u32>,
    arg_touched: Vec<u16>,
    arg_costs: Vec<[u16; 256]>,
    arg_cost_touched: Vec<u16>,
    min_arg: Vec<u16>,

    price_symbols: Vec<u32>,
    matches: Vec<(u8, u8)>,
    cmd_symbols: Vec<u32>,
    arg_symbols: Vec<u32>,
    writer_tails: Vec<u8>,
    quant_syms: Vec<u8>,
    quant_freqs: Vec<u16>,
    models: Vec<EncodeTable>,
    enc_arena: EncodeArena,
}

impl EncodeBuffers {
    pub(crate) fn new() -> Self {
        Self {
            price_counts: vec![[0; 256]; PRICE],
            price_lens: vec![0; PRICE],
            price_touched: Vec::new(),

            cmd_counts: vec![[0; 8]; COMMAND],
            cmd_lens: vec![0; COMMAND],
            cmd_totals: vec![0; COMMAND],
            cmd_touched: Vec::new(),
            cmd_costs: Vec::new(),
            cmd_cost_touched: Vec::new(),

            arg_counts: vec![[0; 256]; ARGUMENT],
            arg_lens: vec![0; ARGUMENT],
            arg_totals: vec![0; ARGUMENT],
            arg_touched: Vec::new(),
            arg_costs: Vec::new(),
            arg_cost_touched: Vec::new(),
            min_arg: Vec::new(),

            price_symbols: Vec::new(),
            matches: Vec::new(),
            cmd_symbols: Vec::new(),
            arg_symbols: Vec::new(),
            writer_tails: Vec::new(),
            quant_syms: Vec::with_capacity(256),
            quant_freqs: Vec::with_capacity(256),
            models: vec![EncodeTable::default(); CONTEXTS],
            enc_arena: EncodeArena::default(),
        }
    }

    fn clear_touched_counts(&mut self) {
        for pid in self.price_touched.drain(..) {
            let p = usize::from(pid);
            let len = usize::from(self.price_lens[p]);
            self.price_counts[p][..len].fill(0);
            self.price_lens[p] = 0;
        }
        for cid in self.cmd_touched.drain(..) {
            let c = usize::from(cid);
            self.cmd_counts[c] = [0; 8];
            self.cmd_lens[c] = 0;
            self.cmd_totals[c] = 0;
        }
        for aid in self.arg_touched.drain(..) {
            let a = usize::from(aid);
            let len = usize::from(self.arg_lens[a]);
            self.arg_counts[a][..len].fill(0);
            self.arg_lens[a] = 0;
            self.arg_totals[a] = 0;
        }
    }

    /// Resets all touched encoder state (including any leftover dirty entries
    /// from an earlier errored pass) and returns a Pass-1 [`Trainer`].
    pub(crate) fn trainer(&mut self) -> Trainer<'_> {
        self.clear_touched_counts();
        if self.cmd_costs.is_empty() {
            self.cmd_costs = vec![[DEFAULT_COST; 8]; COMMAND];
            self.arg_costs = vec![[DEFAULT_COST; 256]; ARGUMENT];
            self.min_arg = vec![DEFAULT_COST; ARGUMENT];
        } else {
            for cid in self.cmd_cost_touched.drain(..) {
                self.cmd_costs[usize::from(cid)] = [DEFAULT_COST; 8];
            }
            for aid in self.arg_cost_touched.drain(..) {
                let a = usize::from(aid);
                self.arg_costs[a] = [DEFAULT_COST; 256];
                self.min_arg[a] = DEFAULT_COST;
            }
        }
        self.price_symbols.clear();
        Trainer {
            buf: self,
            plan_base: 0,
        }
    }

    /// Resets any leftover dirty count state and returns a single-pass fast
    /// [`Writer`] (`OPTIMIZE = false`) that skips Pass-1 training and Pass-2
    /// candidate cost search.
    pub(crate) fn fast_writer(&mut self, rows: usize) -> Writer<'_, false> {
        self.clear_touched_counts();
        self.price_symbols.clear();
        self.price_symbols.reserve(rows);
        self.cmd_symbols.clear();
        self.cmd_symbols.reserve(rows);
        self.arg_symbols.clear();
        self.arg_symbols.reserve(rows / 2);
        self.writer_tails.clear();
        Writer {
            buf: self,
            grid: DecimalGrid::default(),
            price_pos: 0,
            tails_bits: 0,
            tails_partial: 0,
        }
    }
}

pub(crate) struct Trainer<'a> {
    buf: &'a mut EncodeBuffers,
    plan_base: usize,
}

impl<'a> Trainer<'a> {
    /// Converts Pass-1 histograms into fixed-point cost tables + per-argument
    /// lower bounds, zeros the reused histogram arrays in place, and transitions
    /// directly into the Pass-2 [`Writer`].
    pub(crate) fn into_writer(self, rows: usize) -> Writer<'a, true> {
        let log_one = log2q6(1);
        for cid in self.buf.cmd_touched.drain(..) {
            let c = usize::from(cid);
            let total = self.buf.cmd_totals[c];
            self.buf.cmd_totals[c] = 0;
            self.buf.cmd_lens[c] = 0;
            let ceiling = log2q6(total.saturating_mul(2).saturating_add(2));
            let hist = &mut self.buf.cmd_counts[c];
            let row = &mut self.buf.cmd_costs[c];
            for (dst_cost, count) in row.iter_mut().zip(hist.iter_mut()) {
                *dst_cost = (ceiling - log2q6((*count).saturating_mul(2).saturating_add(1))) as u16;
                *count = 0;
            }
            self.buf.cmd_cost_touched.push(cid);
        }

        for aid in self.buf.arg_touched.drain(..) {
            let a = usize::from(aid);
            let total = self.buf.arg_totals[a];
            let len = usize::from(self.buf.arg_lens[a]);
            self.buf.arg_totals[a] = 0;
            self.buf.arg_lens[a] = 0;
            let ceiling = log2q6(total.saturating_mul(2).saturating_add(2));
            let unseen = (ceiling - log_one) as u16;
            let row = &mut self.buf.arg_costs[a];
            let hist = &mut self.buf.arg_counts[a];
            let mut min_cost = unseen;
            for (dst_cost, count) in row[..len].iter_mut().zip(&mut hist[..len]) {
                let cost = (ceiling - log2q6((*count).saturating_mul(2).saturating_add(1))) as u16;
                *dst_cost = cost;
                min_cost = min_cost.min(cost);
                *count = 0;
            }
            row[len..].fill(unseen);
            self.buf.min_arg[a] = min_cost;
            self.buf.arg_cost_touched.push(aid);
        }

        if self.buf.price_symbols.len() != rows {
            self.buf.price_symbols.clear();
            self.buf.price_symbols.reserve(rows);
        }
        self.buf.cmd_symbols.clear();
        self.buf.cmd_symbols.reserve(rows);
        self.buf.arg_symbols.clear();
        self.buf.arg_symbols.reserve(rows / 2);
        self.buf.writer_tails.clear();
        Writer {
            buf: self.buf,
            grid: DecimalGrid::default(),
            price_pos: 0,
            tails_bits: 0,
            tails_partial: 0,
        }
    }
}

impl Stream for Trainer<'_> {
    const WRITE: bool = true;
    const TRAIN_ONLY: bool = true;

    fn is_v2(&self) -> bool {
        true
    }

    #[inline]
    fn prepare_price_plan(&mut self, rows: usize) {
        self.plan_base = self.buf.price_symbols.len();
        self.buf.price_symbols.resize(self.plan_base + rows, 0);
        self.buf.matches.resize(self.plan_base + rows, (0, 0));
    }

    #[inline]
    fn record_matches(&mut self, pos: usize, slots: (u8, u8)) {
        self.buf.matches[self.plan_base + pos] = slots;
    }

    #[inline]
    fn record_price_plan(&mut self, pos: usize, plan: u32) {
        self.buf.price_symbols[self.plan_base + pos] = plan;
    }

    #[inline]
    fn price_code(&mut self, _ctx: Ctx, val: u64) -> Result<u64> {
        if val >= MAX_PRICE_VALUE {
            return Err(Error::invalid_input(
                "price code exceeds lobz symbol domain",
            ));
        }
        Ok(val)
    }

    #[inline]
    fn command(&mut self, ctx: Ctx, val: u64) -> Result<u64> {
        if val > 7 {
            return Err(Error::invalid_input("invalid quantity command tag"));
        }
        let cid = index_command(ctx);
        let sym = val as usize;
        if self.buf.cmd_totals[cid] == 0 {
            self.buf.cmd_touched.push(cid as u16);
        }
        self.buf.cmd_counts[cid][sym] += 1;
        self.buf.cmd_totals[cid] += 1;
        Ok(val)
    }

    #[inline]
    fn argument(&mut self, ctx: Ctx, val: u64) -> Result<u64> {
        if val >= MAX_VALUE {
            return Err(Error::invalid_input("value exceeds lobz symbol domain"));
        }
        let aid = index_argument(ctx);
        let sym = token_with_bits(val, arg_protected_bits(ctx)).0;
        if self.buf.arg_totals[aid] == 0 {
            self.buf.arg_touched.push(aid as u16);
        }
        self.buf.arg_counts[aid][sym] += 1;
        self.buf.arg_totals[aid] += 1;
        self.buf.arg_lens[aid] = self.buf.arg_lens[aid].max(sym as u16 + 1);
        Ok(val)
    }
}

const GRID_MARKER: u8 = 0xd1;

// Each aligned tail saves at least three bits. Each exception takes its
// normal tail and a 32-bit address. Stop at the first deficit, including
// when another instrument in a shared part has a different quantity step.
fn grid_deficit(seen: u32, misses: u32) -> bool {
    u64::from(seen) * 3 < u64::from(misses) * 35
}

#[derive(Default)]
struct DecimalGrid {
    dictionary: Option<u64>,
    ordinal: u32,
    exceptions: Vec<u32>,
}

pub(crate) struct Writer<'a, const OPTIMIZE: bool> {
    grid: DecimalGrid,
    buf: &'a mut EncodeBuffers,
    price_pos: usize,
    tails_bits: u64,
    tails_partial: u64,
}

impl<const OPTIMIZE: bool> Writer<'_, OPTIMIZE> {
    // The bucket already fixes the magnitude range and any sign bit. Index
    // only multiples of ten inside that range, with a shorter code for its head.
    fn decimal_tail(&mut self, rank: u64, mid: u64, n: u32, dictionary: u64) {
        if (rank - dictionary).is_multiple_of(10) {
            let start = rank - mid - dictionary;
            let first = start.div_ceil(10);
            let count = (start + (1 << n)).div_ceil(10) - first;
            let index = (rank - dictionary) / 10 - first;
            let k = count.ilog2();
            let short = (2 << k) - count;
            if index < short {
                self.push_tail(index, k);
            } else {
                let pair = index + short;
                self.push_tail((pair >> 1) | ((pair & 1) << k), k + 1);
            }
        } else {
            if self.grid.ordinal != 0 {
                self.grid.exceptions.push(self.grid.ordinal);
            }
            if self.grid.ordinal == 0
                || grid_deficit(self.grid.ordinal + 1, self.grid.exceptions.len() as u32)
            {
                self.grid.dictionary = None;
            }
            self.push_tail(mid, n);
        }
        self.grid.ordinal += 1;
    }

    #[inline]
    fn push_tail(&mut self, value: u64, n: u32) {
        let offset = (self.tails_bits as u32) & 63;
        self.tails_partial |= value << offset;
        self.tails_bits += u64::from(n);
        if offset + n >= 64 {
            self.buf
                .writer_tails
                .extend_from_slice(&self.tails_partial.to_le_bytes());
            self.tails_partial = value >> (64 - offset);
        }
    }

    fn encode_lane(
        dst: &mut Vec<u8>,
        arena: &EncodeArena,
        models: &[EncodeTable],
        symbols: &[u32],
    ) -> Result<()> {
        if symbols.is_empty() {
            dst.extend_from_slice(&0u32.to_le_bytes());
            return Ok(());
        }
        let len_pos = dst.len();
        dst.extend_from_slice(&0u32.to_le_bytes());
        let mut ans = rans::Encoder::new(dst, symbols.len());
        ans.encode_packed_symbols(arena, models, symbols)?;
        let ans_bytes = ans.finish();
        let ans_len = u32::try_from(ans_bytes)
            .map_err(|_| Error::LimitExceeded("rANS payload exceeds u32 length"))?;
        dst[len_pos..len_pos + 4].copy_from_slice(&ans_len.to_le_bytes());
        Ok(())
    }

    pub(crate) fn finish(self, dst: &mut Vec<u8>) -> Result<()> {
        self.buf.enc_arena.clear();
        let ranges = family_ranges(OPTIMIZE);

        let mut price_sparse = Vec::with_capacity(self.buf.price_touched.len());
        for pid in self.buf.price_touched.drain(..) {
            let p = usize::from(pid);
            let len = usize::from(self.buf.price_lens[p]);
            let mut entries = Vec::new();
            for (s, &cnt) in self.buf.price_counts[p][..len].iter().enumerate() {
                if cnt > 0 {
                    entries.push((s as u8, cnt));
                }
            }
            self.buf.price_counts[p][..len].fill(0);
            self.buf.price_lens[p] = 0;
            if !entries.is_empty() {
                price_sparse.push((p, entries));
            }
        }

        let mut cmd_sparse = Vec::with_capacity(self.buf.cmd_touched.len());
        for cid in self.buf.cmd_touched.drain(..) {
            let c = usize::from(cid);
            let len = usize::from(self.buf.cmd_lens[c]);
            let mut entries = Vec::new();
            for (s, &cnt) in self.buf.cmd_counts[c][..len].iter().enumerate() {
                if cnt > 0 {
                    entries.push((s as u8, cnt));
                }
            }
            self.buf.cmd_counts[c] = [0; 8];
            self.buf.cmd_lens[c] = 0;
            if !entries.is_empty() {
                cmd_sparse.push((PRICE + c, entries));
            }
        }

        let mut arg_sparse = Vec::with_capacity(self.buf.arg_touched.len());
        for aid in self.buf.arg_touched.drain(..) {
            let a = usize::from(aid);
            let len = usize::from(self.buf.arg_lens[a]);
            let mut entries = Vec::new();
            for (s, &cnt) in self.buf.arg_counts[a][..len].iter().enumerate() {
                if cnt > 0 {
                    entries.push((s as u8, cnt));
                }
            }
            self.buf.arg_counts[a][..len].fill(0);
            self.buf.arg_lens[a] = 0;
            if !entries.is_empty() {
                arg_sparse.push((ranges[2].start + a, entries));
            }
        }

        let fam1 = cluster_histograms(
            price_sparse,
            256,
            MAX_FAMILY_CLUSTERS,
            MDL_C0_BITS,
            MDL_C1_BITS,
            MDL_MAP_BITS,
            0,
        );
        let base2 = fam1.clusters.len();
        let fam2 = cluster_histograms(
            cmd_sparse,
            8,
            MAX_FAMILY_CLUSTERS,
            MDL_C0_BITS,
            MDL_C1_BITS,
            MDL_MAP_BITS,
            base2,
        );
        let base3 = base2 + fam2.clusters.len();
        let fam3 = cluster_histograms(
            arg_sparse,
            256,
            MAX_FAMILY_CLUSTERS,
            MDL_C0_BITS,
            MDL_C1_BITS,
            MDL_MAP_BITS,
            base3,
        );

        let res = finish_cluster_result([fam1, fam2, fam3]);
        let n_clusters = u16::try_from(res.cluster_counts.len())
            .map_err(|_| Error::LimitExceeded("cluster count exceeds u16"))?;

        let mut cluster_tables = Vec::with_capacity(res.cluster_counts.len());
        let mut cl_k = Vec::<u16>::with_capacity(res.cluster_counts.len());
        let mut cl_sym_deltas = Vec::<u16>::new();
        let mut cl_freqs = Vec::<u16>::new();

        for counts in &res.cluster_counts {
            let total = rans::quantize_kl_into(
                counts,
                &mut self.buf.quant_syms,
                &mut self.buf.quant_freqs,
            )?;
            let tbl = self.buf.enc_arena.build_sparse(
                &self.buf.quant_syms,
                &self.buf.quant_freqs,
                total >= rans::ENCODE_REMAP_HITS,
            )?;
            cluster_tables.push(tbl);

            let k = self.buf.quant_syms.len();
            cl_k.push(k as u16);
            let mut prev_sym = 0u16;
            for (j, (&sym, &freq)) in self
                .buf
                .quant_syms
                .iter()
                .zip(&self.buf.quant_freqs)
                .enumerate()
            {
                let s = u16::from(sym);
                cl_sym_deltas.push(if j == 0 { s } else { s - prev_sym - 1 });
                prev_sym = s;
                if j + 1 < k {
                    cl_freqs.push(freq);
                }
            }
        }

        for (range, &def) in ranges.iter().cloned().zip(&res.default_clusters) {
            let tbl = if def == u16::MAX {
                EncodeTable::default()
            } else if def < n_clusters {
                cluster_tables[usize::from(def)]
            } else {
                EncodeTable::constant()
            };
            self.buf.models[range].fill(tbl);
        }

        let mut active_deltas = Vec::<u16>::with_capacity(res.exceptions.len());
        let mut active_map = Vec::<u16>::with_capacity(res.exceptions.len());
        let mut prev_id = 0usize;
        for (id, val) in res.exceptions {
            active_deltas.push((id - prev_id) as u16);
            prev_id = id + 1;
            active_map.push(val);
            self.buf.models[id] = if val < n_clusters {
                cluster_tables[usize::from(val)]
            } else {
                EncodeTable::constant()
            };
        }

        let mut packed = Vec::new();
        packed.extend_from_slice(&n_clusters.to_le_bytes());
        for d in res.default_clusters {
            packed.extend_from_slice(&d.to_le_bytes());
        }
        for arr in [
            &active_deltas,
            &active_map,
            &cl_k,
            &cl_sym_deltas,
            &cl_freqs,
        ] {
            write_compact_u16(&mut packed, arr)?;
        }
        if OPTIMIZE
            && self.grid.ordinal != 0
            && (self.grid.dictionary.is_some() || !self.grid.exceptions.is_empty())
        {
            packed.push(GRID_MARKER);
            for idx in self.grid.exceptions {
                packed.extend_from_slice(&idx.to_le_bytes());
            }
        }
        let packed_len = u32::try_from(packed.len())
            .map_err(|_| Error::LimitExceeded("frequency table exceeds u32 length"))?;
        dst.extend_from_slice(&packed_len.to_le_bytes());
        dst.extend_from_slice(&packed);

        dst.extend_from_slice(&self.tails_bits.to_le_bytes());
        if self.tails_bits & 63 != 0 {
            self.buf
                .writer_tails
                .extend_from_slice(&self.tails_partial.to_le_bytes());
        }
        let byte_len = self.tails_bits.div_ceil(8) as usize;
        dst.extend_from_slice(&self.buf.writer_tails[..byte_len]);

        let [price, command, argument] = ranges;
        let price_models = &self.buf.models[price];
        self.buf.price_symbols.truncate(self.price_pos);
        self.buf
            .price_symbols
            .retain(|&e| !price_models[(e >> 8) as usize].is_const());
        Self::encode_lane(
            dst,
            &self.buf.enc_arena,
            price_models,
            &self.buf.price_symbols,
        )?;

        let cmd_models = &self.buf.models[command];
        self.buf
            .cmd_symbols
            .retain(|&e| !cmd_models[(e >> 8) as usize].is_const());
        Self::encode_lane(dst, &self.buf.enc_arena, cmd_models, &self.buf.cmd_symbols)?;

        let arg_models = &self.buf.models[argument];
        self.buf
            .arg_symbols
            .retain(|&e| !arg_models[(e >> 8) as usize].is_const());
        Self::encode_lane(dst, &self.buf.enc_arena, arg_models, &self.buf.arg_symbols)?;
        Ok(())
    }
}

impl<const OPTIMIZE: bool> Stream for Writer<'_, OPTIMIZE> {
    const WRITE: bool = true;
    const OPTIMIZE: bool = OPTIMIZE;

    fn is_v2(&self) -> bool {
        OPTIMIZE
    }

    fn init_quantities(&mut self, values: &[u64], dict: usize) {
        // All books in a part share the frequency tables and the literal stream.
        if !OPTIMIZE || self.price_pos != 0 {
            return;
        }
        let mut good = 0;
        let mut count = 0;
        for &q in values.iter().take(4096) {
            good += usize::from(q != 0 && q.is_multiple_of(10));
            count += usize::from(q != 0);
        }
        if good * 35 > count * 32 {
            self.grid.dictionary = Some(dict as u64);
        }
    }

    #[inline]
    fn matches_at(&self, _pos: usize) -> (u8, u8) {
        self.buf.matches[self.price_pos - 1]
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn price_plan(&self, _pos: usize) -> u32 {
        debug_assert!(OPTIMIZE);
        self.buf.price_symbols[self.price_pos]
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn price_at(&self, aid: usize, b: u32, v: u64) -> u32 {
        debug_assert!(OPTIMIZE);
        if v >= MAX_VALUE {
            return u32::MAX / 4;
        }
        let (sym, n) = token_with_bits(v, b);
        u32::from(self.buf.arg_costs[aid][sym]) + n * 64
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn cmd_costs_at(&self, cid: usize) -> [u16; 8] {
        debug_assert!(OPTIMIZE);
        self.buf.cmd_costs[cid]
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn min_arg_cost_at(&self, aid: usize) -> u32 {
        debug_assert!(OPTIMIZE);
        u32::from(self.buf.min_arg[aid])
    }

    #[inline]
    fn price_code(&mut self, ctx: Ctx, v: u64) -> Result<u64> {
        if v >= MAX_PRICE_VALUE {
            return Err(Error::invalid_input(
                "price code exceeds lobz symbol domain",
            ));
        }
        let pid = index_price(ctx);
        let (symbol, n) = token_price_s64(v);
        if n > 0 {
            self.push_tail((v >> 2) & ((1 << n) - 1), n);
        }
        if self.buf.price_lens[pid] == 0 {
            self.buf.price_touched.push(pid as u16);
        }
        self.buf.price_counts[pid][symbol] += 1;
        self.buf.price_lens[pid] = self.buf.price_lens[pid].max(symbol as u16 + 1);
        let packed = ((pid as u32) << 8) | symbol as u32;
        if self.price_pos < self.buf.price_symbols.len() {
            self.buf.price_symbols[self.price_pos] = packed;
        } else {
            self.buf.price_symbols.push(packed);
        }
        self.price_pos += 1;
        Ok(v)
    }

    #[inline]
    fn command(&mut self, ctx: Ctx, v: u64) -> Result<u64> {
        self.command_at(index_command(ctx), v)
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn command_at(&mut self, cid: usize, v: u64) -> Result<u64> {
        if v > 7 {
            return Err(Error::invalid_input("invalid quantity command tag"));
        }
        let symbol = v as usize;
        if self.buf.cmd_lens[cid] == 0 {
            self.buf.cmd_touched.push(cid as u16);
        }
        self.buf.cmd_counts[cid][symbol] += 1;
        self.buf.cmd_lens[cid] = self.buf.cmd_lens[cid].max(symbol as u8 + 1);
        self.buf
            .cmd_symbols
            .push(((cid as u32) << 8) | symbol as u32);
        Ok(v)
    }

    #[inline]
    fn argument(&mut self, ctx: Ctx, v: u64) -> Result<u64> {
        self.argument_at(index_argument(ctx), arg_protected_bits(ctx), v)
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn argument_at(&mut self, aid: usize, b: u32, v: u64) -> Result<u64> {
        if v >= MAX_VALUE {
            return Err(Error::invalid_input("value exceeds lobz symbol domain"));
        }
        let (symbol, n) = token_with_bits(v, b);
        if n > 0 {
            let rank = v >> b;
            let mid = rank & ((1 << n) - 1);
            if OPTIMIZE
                && let Some(len) = self.grid.dictionary
                && aid < 2 * ARG_TAG_STRIDE
                && rank - mid >= len
            {
                self.decimal_tail(rank, mid, n, len);
            } else {
                self.push_tail(mid, n);
            }
        }
        if self.buf.arg_lens[aid] == 0 {
            self.buf.arg_touched.push(aid as u16);
        }
        self.buf.arg_counts[aid][symbol] += 1;
        self.buf.arg_lens[aid] = self.buf.arg_lens[aid].max(symbol as u16 + 1);
        self.buf
            .arg_symbols
            .push(((aid as u32) << 8) | symbol as u32);
        Ok(v)
    }
}

/// Validates the structural framing of an encoded model section (`freq_len`,
/// `tails_bits`, literal padding bits, and all three 4-way rANS streams' length
/// prefixes, initial states, and exact EOF) in O(1) without decompressing
/// frequency tables or decoding symbols.
pub(crate) fn validate_stream_envelope(mut bytes: &[u8]) -> Result<()> {
    let n = u32::from_le_bytes(take(&mut bytes)?) as usize;
    let (_, mut bytes) = bytes
        .split_at_checked(n)
        .ok_or_else(|| Error::corrupt("truncated frequency table"))?;
    let bits_u64 = u64::from_le_bytes(take(&mut bytes)?);
    let bits =
        usize::try_from(bits_u64).map_err(|_| Error::corrupt("literal bit length overflow"))?;
    let tail_bytes = bits.div_ceil(8);
    let (tails, mut bytes) = bytes
        .split_at_checked(tail_bytes)
        .ok_or_else(|| Error::corrupt("truncated literal stream"))?;
    if bits % 8 != 0 && tails[tail_bytes - 1] >> (bits % 8) != 0 {
        return Err(Error::corrupt("non-zero literal padding bits"));
    }
    for _ in 0..3 {
        let ans_len = u32::from_le_bytes(take(&mut bytes)?) as usize;
        let (payload, tail) = bytes
            .split_at_checked(ans_len)
            .ok_or_else(|| Error::corrupt("truncated rANS stream"))?;
        bytes = tail;
        let _ = rans::Decoder::new(payload)?;
    }
    if !bytes.is_empty() {
        return Err(Error::corrupt("trailing bytes after rANS stream"));
    }
    Ok(())
}

/// Reusable decoder context table and contiguous alias-bucket arena owned by
/// [`crate::Scratch`].
pub(crate) struct DecodeBuffers {
    models: Vec<DecodeTable>,
    active: Vec<u16>,
    default_ranges: [std::ops::Range<usize>; 3],
    arena: DecodeArena,
}

impl DecodeBuffers {
    pub(crate) fn new() -> Self {
        Self {
            models: vec![DecodeTable::default(); CONTEXTS],
            active: Vec::new(),
            default_ranges: Default::default(),
            arena: DecodeArena::default(),
        }
    }
}

pub(crate) struct Reader<'a, 'b> {
    dictionary: Option<u64>,
    ordinal: u32,
    next_exception: u32,
    misses: u32,
    exceptions: &'a [u8],
    price_models: &'b [DecodeTable],
    cmd_models: &'b [DecodeTable],
    arg_models: &'b [DecodeTable],
    arena: &'b DecodeArena,
    price_ans: rans::Decoder<'a>,
    cmd_ans: rans::Decoder<'a>,
    arg_ans: rans::Decoder<'a>,
    tails: &'a [u8],
    offset: usize,
    bits: usize,
}

impl<'a, 'b> Reader<'a, 'b> {
    fn read_decimal(&mut self, symbol: u64, b: u32, dict: u64) -> Result<u64> {
        let token = symbol - SMALL;
        let n = (token >> 2) as u32 + 3;
        if n > 58 {
            return Err(Error::corrupt("decimal tail too wide"));
        }
        let lo = ((4 | (token & 3)) >> b) << n;
        if lo < dict {
            return self.decode_symbol_tail(symbol, b);
        }
        let ord = self.ordinal;
        self.ordinal += 1;
        let mid = if ord == self.next_exception {
            self.misses += 1;
            if grid_deficit(self.ordinal, self.misses) {
                self.dictionary = None;
            }
            self.next_exception = if self.exceptions.is_empty() {
                u32::MAX
            } else {
                let next = u32::from_le_bytes(take(&mut self.exceptions)?);
                if next <= ord || next == u32::MAX {
                    return Err(Error::corrupt("invalid decimal exception index"));
                }
                next
            };
            self.literal(n as usize)?
        } else {
            let start = lo - dict;
            let first = start.div_ceil(10);
            let count = (start + (1 << n)).div_ceil(10) - first;
            if count == 0 {
                return Err(Error::corrupt("empty decimal range"));
            }
            let k = count.ilog2();
            let short = (2 << k) - count;
            let head = self.literal(k as usize)?;
            let idx = if head < short {
                head
            } else {
                (head << 1) + self.literal(1)? - short
            };
            (first + idx) * 10 - start
        };
        Ok(((lo + mid) << b) | (token & ((1 << b) - 1)))
    }

    pub(crate) fn new_with(
        buf: &'b mut DecodeBuffers,
        mut bytes: &'a [u8],
        version: u8,
    ) -> Result<Self> {
        let ranges = family_ranges(version == 2);
        let contexts = ranges[2].end;
        // Clear precisely the ranges filled by the previous block, even if it
        // used a different layout or decoding failed after setting defaults.
        for range in &mut buf.default_ranges {
            buf.models[std::mem::take(range)].fill(DecodeTable::default());
        }
        for id in buf.active.drain(..) {
            buf.models[usize::from(id)] = DecodeTable::default();
        }
        buf.arena.clear();

        let freq_len = u32::from_le_bytes(take(&mut bytes)?) as usize;
        let (packed, mut bytes) = bytes
            .split_at_checked(freq_len)
            .ok_or_else(|| Error::corrupt("truncated frequency table"))?;
        let mut cursor = packed;
        let n_clusters = u16::from_le_bytes(take(&mut cursor)?);
        let n_clusters_usize = usize::from(n_clusters);
        if n_clusters_usize > contexts {
            return Err(Error::corrupt("cluster count exceeds context count"));
        }
        let default_clusters = [
            u16::from_le_bytes(take(&mut cursor)?),
            u16::from_le_bytes(take(&mut cursor)?),
            u16::from_le_bytes(take(&mut cursor)?),
        ];
        let active_deltas = read_compact_u16(&mut cursor, contexts)?;
        let active_map = read_compact_u16(&mut cursor, contexts)?;
        if active_deltas.len() != active_map.len() {
            return Err(Error::corrupt("mismatched active context map lengths"));
        }
        let cl_k = read_compact_u16(&mut cursor, n_clusters_usize)?;
        if cl_k.len() != n_clusters_usize {
            return Err(Error::corrupt("mismatched cluster alphabet count table"));
        }
        let mut total_syms = 0usize;
        for &alpha_len in &cl_k {
            if !(2..=256).contains(&alpha_len) {
                return Err(Error::corrupt("invalid cluster alphabet size"));
            }
            total_syms += usize::from(alpha_len);
        }
        let total_freqs = total_syms - n_clusters_usize;
        let cl_sym_deltas = read_compact_u16(&mut cursor, total_syms)?;
        let cl_freqs = read_compact_u16(&mut cursor, total_freqs)?;
        if cl_sym_deltas.len() != total_syms || cl_freqs.len() != total_freqs {
            return Err(Error::corrupt("clustered frequency table length mismatch"));
        }
        let dictionary = if cursor.is_empty() {
            None
        } else {
            if version != 2
                || take::<1>(&mut cursor)?[0] != GRID_MARKER
                || !cursor.len().is_multiple_of(4)
            {
                return Err(Error::corrupt("invalid decimal exceptions"));
            }
            Some(0)
        };
        let next_exception = if cursor.is_empty() {
            u32::MAX
        } else {
            let first = u32::from_le_bytes(take(&mut cursor)?);
            if first == u32::MAX || first == 0 {
                return Err(Error::corrupt("invalid decimal exception index"));
            }
            first
        };

        let mut cluster_tables = Vec::with_capacity(n_clusters_usize);
        let mut syms = Vec::<u8>::with_capacity(256);
        let mut freqs = Vec::<u16>::with_capacity(256);
        let mut si = 0usize;
        let mut fi = 0usize;
        for &alpha_len in &cl_k {
            let alpha_len = usize::from(alpha_len);
            syms.clear();
            freqs.clear();
            let mut sym = 0u32;
            for idx in 0..alpha_len {
                let sd = u32::from(cl_sym_deltas[si]);
                si += 1;
                sym = if idx == 0 { sd } else { sym + 1 + sd };
                if sym > 255 {
                    return Err(Error::corrupt("cluster symbol delta exceeds 255"));
                }
                syms.push(sym as u8);
            }
            let mut sum = 0u32;
            for _ in 0..alpha_len - 1 {
                let freq = cl_freqs[fi];
                fi += 1;
                if freq == 0 || sum + u32::from(freq) >= rans::SCALE {
                    return Err(Error::corrupt("invalid clustered rANS symbol frequency"));
                }
                sum += u32::from(freq);
                freqs.push(freq);
            }
            freqs.push((rans::SCALE - sum) as u16);
            cluster_tables.push(buf.arena.build_sparse(&syms, &freqs)?);
        }

        let decode_mapping = |mapped: u16| -> Result<DecodeTable> {
            if mapped < n_clusters {
                Ok(cluster_tables[usize::from(mapped)])
            } else {
                let sym = mapped - n_clusters;
                if sym > 255 {
                    return Err(Error::corrupt("invalid constant context symbol"));
                }
                Ok(DecodeTable::constant(sym as u8))
            }
        };

        for (fam_idx, (range, &def)) in ranges.iter().zip(&default_clusters).enumerate() {
            if def != u16::MAX {
                let tbl = decode_mapping(def)?;
                buf.models[range.clone()].fill(tbl);
                buf.default_ranges[fam_idx] = range.clone();
            }
        }

        let mut id = 0usize;
        for (&delta, &mapped) in active_deltas.iter().zip(&active_map) {
            id = id
                .checked_add(usize::from(delta))
                .filter(|&x| x < contexts)
                .ok_or_else(|| Error::corrupt("active context id out of bounds"))?;
            buf.models[id] = decode_mapping(mapped)?;
            let fam = if id < PRICE {
                0
            } else if id < ranges[2].start {
                1
            } else {
                2
            };
            if buf.default_ranges[fam].is_empty() {
                buf.active.push(id as u16);
            }
            id += 1;
        }

        let bits_u64 = u64::from_le_bytes(take(&mut bytes)?);
        let bits =
            usize::try_from(bits_u64).map_err(|_| Error::corrupt("literal bit length overflow"))?;
        let tail_bytes = bits.div_ceil(8);
        let (tails, mut bytes) = bytes
            .split_at_checked(tail_bytes)
            .ok_or_else(|| Error::corrupt("truncated literal stream"))?;
        if bits % 8 != 0 && tails[tail_bytes - 1] >> (bits % 8) != 0 {
            return Err(Error::corrupt("non-zero literal padding bits"));
        }

        let take_lane = |src: &mut &'a [u8]| -> Result<rans::Decoder<'a>> {
            let len = u32::from_le_bytes(take(src)?) as usize;
            let (payload, tail) = src
                .split_at_checked(len)
                .ok_or_else(|| Error::corrupt("truncated rANS stream"))?;
            *src = tail;
            rans::Decoder::new(payload)
        };
        let price_ans = take_lane(&mut bytes)?;
        let cmd_ans = take_lane(&mut bytes)?;
        let arg_ans = take_lane(&mut bytes)?;
        if !bytes.is_empty() {
            return Err(Error::corrupt("trailing bytes after rANS stream"));
        }

        let [price, command, argument] = ranges;
        Ok(Self {
            dictionary,
            ordinal: 0,
            misses: 0,
            next_exception,
            exceptions: cursor,
            price_models: &buf.models[price],
            cmd_models: &buf.models[command],
            arg_models: &buf.models[argument],
            arena: &buf.arena,
            price_ans,
            cmd_ans,
            arg_ans,
            tails,
            offset: 0,
            bits,
        })
    }

    #[cold]
    #[inline(never)]
    fn literal_slow(&self, start: usize, shift: usize, n: usize) -> Result<u64> {
        let slice = &self.tails[start..];
        let low = if let Some(word) = slice.first_chunk::<8>() {
            u64::from_le_bytes(*word)
        } else {
            let mut word = [0u8; 8];
            word[..slice.len()].copy_from_slice(slice);
            u64::from_le_bytes(word)
        };
        let mut value = low >> shift;
        if shift + n > 64 {
            let extra = *slice
                .get(8)
                .ok_or_else(|| Error::corrupt("short literal tail byte"))?;
            value |= u64::from(extra) << (64 - shift);
        }
        Ok(value & ((1u64 << n) - 1))
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn literal(&mut self, n: usize) -> Result<u64> {
        if self.bits - self.offset < n {
            return Err(Error::corrupt("short literal stream"));
        }
        let start = self.offset >> 3;
        let shift = self.offset & 7;
        self.offset += n;
        if shift + n <= 64
            && let Some(word) = self.tails.get(start..).and_then(|s| s.first_chunk::<8>())
        {
            return Ok((u64::from_le_bytes(*word) >> shift) & ((1u64 << n) - 1));
        }
        self.literal_slow(start, shift, n)
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn decode_symbol_tail(&mut self, symbol: u64, b: u32) -> Result<u64> {
        if symbol < SMALL {
            return Ok(symbol);
        }
        let literal = symbol - SMALL;
        let n = (literal >> 2) as u32 + 3;
        if n > 58 {
            return Err(Error::corrupt("literal width exceeds 58 bits"));
        }
        let mid = self.literal(n as usize)?;
        let low = literal & ((1 << b) - 1);
        let high = (4 | (literal & 3)) >> b;
        Ok((high << (n + b)) | (mid << b) | low)
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn decode_price_s64(&mut self, symbol: u64) -> Result<u64> {
        if symbol < SMALL_PRICE {
            return Ok(symbol);
        }
        let lit = symbol - SMALL_PRICE;
        let n = (lit >> 3) as u32 + 3;
        let mid = self.literal(n as usize)?;
        let low = lit & 3;
        let high = 2 | ((lit >> 2) & 1);
        Ok((high << (n + 2)) | (mid << 2) | low)
    }

    pub(crate) fn finish(self) -> Result<()> {
        if self.next_exception != u32::MAX || !self.exceptions.is_empty() {
            return Err(Error::corrupt("unused decimal exceptions"));
        }
        if self.offset != self.bits {
            return Err(Error::corrupt("unconsumed literal bits"));
        }
        self.price_ans.finish()?;
        self.cmd_ans.finish()?;
        self.arg_ans.finish()
    }
}

impl Stream for Reader<'_, '_> {
    const WRITE: bool = false;

    fn is_v2(&self) -> bool {
        self.cmd_models.len() == COMMAND
    }

    fn init_quantities(&mut self, _values: &[u64], len: usize) {
        if self.dictionary.is_some() {
            self.dictionary = Some(len as u64);
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn price_code(&mut self, ctx: Ctx, _: u64) -> Result<u64> {
        let table = self.price_models[index_price(ctx)];
        let symbol = if table.is_const() {
            u64::from(table.const_sym())
        } else if table.is_active() {
            u64::from(self.price_ans.decode(self.arena, table)?)
        } else {
            return Err(Error::corrupt("missing rANS context"));
        };
        self.decode_price_s64(symbol)
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn command(&mut self, ctx: Ctx, _: u64) -> Result<u64> {
        let table = self.cmd_models[index_command(ctx)];
        let symbol = if table.is_const() {
            u64::from(table.const_sym())
        } else if table.is_active() {
            u64::from(self.cmd_ans.decode(self.arena, table)?)
        } else {
            return Err(Error::corrupt("missing rANS context"));
        };
        if symbol > 7 {
            return Err(Error::corrupt("invalid quantity command tag"));
        }
        Ok(symbol)
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn argument(&mut self, ctx: Ctx, _: u64) -> Result<u64> {
        let table = self.arg_models[index_argument(ctx)];
        let symbol = if table.is_const() {
            u64::from(table.const_sym())
        } else if table.is_active() {
            u64::from(self.arg_ans.decode(self.arena, table)?)
        } else {
            return Err(Error::corrupt("missing rANS context"));
        };
        let b = arg_protected_bits(ctx);
        if let Some(dict) = self.dictionary
            && ctx.0 < 34
            && symbol >= SMALL
        {
            return self.read_decimal(symbol, b, dict);
        }
        self.decode_symbol_tail(symbol, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_grid_stops_paying_for_exceptions_after_a_lot_step_change() -> Result<()> {
        let mut enc = EncodeBuffers::new();
        let mut dec = DecodeBuffers::new();
        // The first book gives the selector a very strong grid. The next one has
        // the same vocabulary and a completely different lot step.
        let dict = 57;
        let book_a: Vec<_> = (0..128).map(|i| 10_000_000 + 10 * i).collect();
        let book_b: Vec<_> = (0..256).map(|i| 12_000_001 + 10 * i).collect();
        let ctx = Ctx(32, 0, 0);
        let mut w = enc.trainer().into_writer(book_a.len() + book_b.len());
        for book in [&book_a, &book_b] {
            w.init_quantities(book, dict);
            for &q in book {
                w.price_code(Ctx(0, 0, 0), 0)?;
                w.argument(ctx, 2 * (dict as u64 + q) + 1)?;
            }
        }
        // 128 aligned tails pay for twelve addresses. The thirteenth
        // exception ends grid coding for the rest of the part.
        assert_eq!(w.grid.exceptions.len(), 13);
        assert_eq!(w.grid.dictionary, None);
        let mut blob = Vec::new();
        w.finish(&mut blob)?;
        assert!(Reader::new_with(&mut dec, &blob, 1).is_err());
        let mut reader = Reader::new_with(&mut dec, &blob, 2)?;
        for book in [&book_a, &book_b] {
            reader.init_quantities(&[], dict);
            for &q in book {
                assert_eq!(reader.price_code(Ctx(0, 0, 0), 0)?, 0);
                assert_eq!(reader.argument(ctx, 0)?, 2 * (dict as u64 + q) + 1);
            }
        }
        reader.finish()?;
        let end = 4 + u32::from_le_bytes(blob[..4].try_into().unwrap()) as usize;
        blob[end - 13 * 4..end - 12 * 4].fill(0);
        assert!(Reader::new_with(&mut dec, &blob, 2).is_err());
        Ok(())
    }

    #[test]
    fn decimal_grid_recovers_signed_and_unsigned_interval_edges() -> Result<()> {
        let mut enc = EncodeBuffers::new();
        let mut dec = DecodeBuffers::new();
        let dict = 45usize;
        let mut cases = Vec::new();
        for e in 6..59 {
            let center = ((1u64 << e) - dict as u64).div_ceil(10) * 10;
            for raw in [center - 10, center, center + 10] {
                let rank = dict as u64 + raw;
                cases.extend([
                    (Ctx(30, 0, 0), rank),
                    (Ctx(32, 0, 0), 2 * rank),
                    (Ctx(32, 0, 0), 2 * rank + 1),
                ]);
            }
        }
        let mut writer = enc.trainer().into_writer(cases.len());
        writer.init_quantities(&[10; 32], dict);
        for &(c, v) in &cases {
            writer.argument(c, v)?;
        }
        let mut bytes = Vec::new();
        writer.finish(&mut bytes)?;
        let mut reader = Reader::new_with(&mut dec, &bytes, 2)?;
        reader.init_quantities(&[], dict);
        for (c, v) in cases {
            assert_eq!(reader.argument(c, 0)?, v);
        }
        reader.finish()
    }

    fn emit(stream: &mut impl Stream, ctx: Ctx, v: u64) -> Result<u64> {
        if ctx.0 < 8 {
            stream.price_code(ctx, v)
        } else if ctx.0 < 24 {
            stream.command(ctx, v)
        } else {
            stream.argument(ctx, v)
        }
    }

    #[test]
    fn transitions_preserve_signs_and_bit_boundaries() -> Result<()> {
        let value_contexts = [
            Ctx(0, 0, 0),   // price (SMALL_PRICE=64, b=2, m=1)
            Ctx(3, 117, 6), // price
            Ctx(32, 32, 1), // delta argument (b = 1)
            Ctx(39, 66, 2), // plain argument (b = 0)
        ];
        let const_ctx = Ctx(1, 0, 0); // single-symbol constant price context
        let cmd_ctx = Ctx(18, 19, 133);
        // Include an initial 7-bit literal so subsequent 58-bit literals span 9 bytes.
        let mut items = vec![
            (value_contexts[0], 512),
            (value_contexts[0], MAX_PRICE_VALUE - 1),
            (value_contexts[3], MAX_VALUE - 1),
            (const_ctx, 42),
            (const_ctx, 42),
        ];
        for tag in 0..=7u64 {
            items.push((cmd_ctx, tag));
        }
        for &c in &value_contexts {
            let max_bits = if c.0 < 8 { 30 } else { 61 };
            let limit = if c.0 < 8 { MAX_PRICE_VALUE } else { MAX_VALUE };
            for j in 0..max_bits {
                for v in [(1u64 << j) - 1, 1u64 << j, (1u64 << j) + 1] {
                    if v < limit {
                        items.push((c, v));
                    }
                }
            }
        }
        let mut enc_buf = EncodeBuffers::new();
        let mut trainer = enc_buf.trainer();
        for &(c, v) in &items {
            emit(&mut trainer, c, v)?;
        }
        let mut writer = trainer.into_writer(items.len());
        for &(c, v) in &items {
            emit(&mut writer, c, v)?;
        }
        let mut data = Vec::new();
        writer.finish(&mut data)?;

        let mut dec_buf = DecodeBuffers::new();
        let mut reader = Reader::new_with(&mut dec_buf, &data, 2)?;
        for &(c, expected) in &items {
            assert_eq!(emit(&mut reader, c, 0)?, expected);
        }
        reader.finish()?;

        // Reject values >= domain and command tags > 7, and verify clean recovery on reused EncodeBuffers.
        let mut failing_trainer = enc_buf.trainer();
        failing_trainer.command(cmd_ctx, 7)?;
        assert!(failing_trainer.command(cmd_ctx, 8).is_err());
        assert!(
            failing_trainer
                .price_code(value_contexts[0], MAX_PRICE_VALUE)
                .is_err()
        );
        assert!(
            failing_trainer
                .argument(value_contexts[3], MAX_VALUE)
                .is_err()
        );

        let mut trainer2 = enc_buf.trainer();
        for &(c, v) in &items {
            emit(&mut trainer2, c, v)?;
        }
        let mut writer2 = trainer2.into_writer(items.len());
        for &(c, v) in &items {
            emit(&mut writer2, c, v)?;
        }
        let mut data2 = Vec::new();
        writer2.finish(&mut data2)?;
        assert_eq!(data, data2);

        let mut bad = data.clone();
        bad.push(0);
        assert!(Reader::new_with(&mut dec_buf, &bad, 2).is_err());

        // Reused DecodeBuffers must still decode cleanly after a prior error.
        let mut reader2 = Reader::new_with(&mut dec_buf, &data, 2)?;
        for &(c, expected) in &items {
            assert_eq!(emit(&mut reader2, c, 0)?, expected);
        }
        reader2.finish()?;

        // Single-pass fast_writer after an errored trainer must recover cleanly and roundtrip.
        let mut err_trainer = enc_buf.trainer();
        err_trainer.command(cmd_ctx, 3)?;
        assert!(err_trainer.command(cmd_ctx, 9).is_err());

        let mut fast = enc_buf.fast_writer(items.len());
        for &(c, v) in &items {
            emit(&mut fast, c, v)?;
        }
        let mut fast_data = Vec::new();
        fast.finish(&mut fast_data)?;
        validate_stream_envelope(&fast_data)?;
        assert!(validate_stream_envelope(&fast_data[..fast_data.len() - 1]).is_err());
        let mut reader3 = Reader::new_with(&mut dec_buf, &fast_data, 1)?;
        assert!(!reader3.is_v2());
        for &(c, expected) in &items {
            assert_eq!(emit(&mut reader3, c, 0)?, expected);
        }
        reader3.finish()?;

        // Switching back to two-pass trainer after fast_writer must still match exact bytes.
        let mut trainer3 = enc_buf.trainer();
        for &(c, v) in &items {
            emit(&mut trainer3, c, v)?;
        }
        let mut writer3 = trainer3.into_writer(items.len());
        for &(c, v) in &items {
            emit(&mut writer3, c, v)?;
        }
        let mut data3 = Vec::new();
        writer3.finish(&mut data3)?;
        assert_eq!(data, data3);
        let mut reader4 = Reader::new_with(&mut dec_buf, &data3, 2)?;
        assert!(reader4.is_v2());
        for &(c, expected) in &items {
            assert_eq!(emit(&mut reader4, c, 0)?, expected);
        }
        reader4.finish()?;
        Ok(())
    }

    #[test]
    fn reject_malformed_clustered_frequency_headers() -> Result<()> {
        let mut dec_buf = DecodeBuffers::new();
        let pack_freq = |n_clusters: u16,
                         defaults: [u16; 3],
                         arrs: [&[u16]; 5],
                         extra: &[u8]|
         -> Result<Vec<u8>> {
            let mut inner = Vec::new();
            inner.extend_from_slice(&n_clusters.to_le_bytes());
            for d in defaults {
                inner.extend_from_slice(&d.to_le_bytes());
            }
            for a in arrs {
                write_compact_u16(&mut inner, a)?;
            }
            inner.extend_from_slice(extra);
            let mut out = Vec::new();
            out.extend_from_slice(&(inner.len() as u32).to_le_bytes());
            out.extend_from_slice(&inner);
            // Append empty literal tail + three empty rANS streams.
            out.extend_from_slice(&0u64.to_le_bytes());
            for _ in 0..3 {
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            Ok(out)
        };
        let no_def = [u16::MAX; 3];

        // 1. Cluster count exceeding CONTEXTS.
        let bad_nc = pack_freq(
            (CONTEXTS + 1) as u16,
            no_def,
            [&[], &[], &[], &[], &[]],
            &[],
        )?;
        assert!(Reader::new_with(&mut dec_buf, &bad_nc, 2).is_err());

        // 2. Invalid default cluster symbol mapping >= n_clusters + 256.
        let bad_def = pack_freq(0, [256, u16::MAX, u16::MAX], [&[], &[], &[], &[], &[]], &[])?;
        assert!(Reader::new_with(&mut dec_buf, &bad_def, 2).is_err());

        // 3. Cluster alphabet size < 2.
        let bad_k = pack_freq(1, no_def, [&[0], &[0], &[1], &[0], &[]], &[])?;
        assert!(Reader::new_with(&mut dec_buf, &bad_k, 2).is_err());

        // 4. Symbol delta overflowing 255.
        let bad_sym = pack_freq(1, no_def, [&[0], &[0], &[2], &[250, 10], &[2048]], &[])?;
        assert!(Reader::new_with(&mut dec_buf, &bad_sym, 2).is_err());

        // 5. Constant symbol mapping >= n_clusters + 256.
        let bad_const = pack_freq(0, no_def, [&[0], &[256], &[], &[], &[]], &[])?;
        assert!(Reader::new_with(&mut dec_buf, &bad_const, 2).is_err());

        // 6. Active context delta exceeding CONTEXTS.
        let bad_id = pack_freq(0, no_def, [&[CONTEXTS as u16], &[0], &[], &[], &[]], &[])?;
        assert!(Reader::new_with(&mut dec_buf, &bad_id, 2).is_err());
        let v2_only = pack_freq(0, no_def, [&[17_376], &[0], &[], &[], &[]], &[])?;
        assert!(Reader::new_with(&mut dec_buf, &v2_only, 1).is_err());
        Reader::new_with(&mut dec_buf, &v2_only, 2)?.finish()?;

        // 7. Trailing byte inside frequency table blob.
        let trailing = pack_freq(0, no_def, [&[0], &[0], &[], &[], &[]], &[0xAA])?;
        assert!(Reader::new_with(&mut dec_buf, &trailing, 2).is_err());

        // A v2 command default covers wire ID 14,976, the first v1 argument.
        // A rejected part must never supply a missing default to its successor.
        let empty = pack_freq(0, no_def, [&[]; 5], &[])?;
        let mut bad_v2 = pack_freq(0, [u16::MAX, 1, u16::MAX], [&[]; 5], &[])?;
        bad_v2.push(0);
        assert!(Reader::new_with(&mut dec_buf, &bad_v2, 2).is_err());
        let mut v1 = Reader::new_with(&mut dec_buf, &empty, 1)?;
        assert!(v1.argument(Ctx(30, 0, 0), 0).is_err());
        let mut bad_v1 = pack_freq(0, [u16::MAX, u16::MAX, 1], [&[]; 5], &[])?;
        bad_v1.push(0);
        assert!(Reader::new_with(&mut dec_buf, &bad_v1, 1).is_err());
        let mut v2 = Reader::new_with(&mut dec_buf, &empty, 2)?;
        assert!(v2.command(Ctx(24, 0, 0), 0).is_err());

        // 8. Valid zero-cluster constant context succeeds after all errors.
        let valid = pack_freq(0, no_def, [&[0], &[7], &[], &[], &[]], &[])?;
        let mut rdr = Reader::new_with(&mut dec_buf, &valid, 2)?;
        assert_eq!(index_price(Ctx(0, 0, 128)), 0);
        assert_eq!(rdr.price_code(Ctx(0, 0, 128), 0)?, 7);
        rdr.finish()?;
        Ok(())
    }
}
