//! Core Arrow-free L2 order-book codec (`LOBC` envelope + reusable `Scratch`).
//!
//! This module works with plain Rust slices and has no dependency on Apache
//! Arrow. Use [`encode_book`] and [`decode_book`] when integrating lobz into
//! non-Arrow pipelines (Rust, C FFI, or Python bindings).

use crate::{
    error::{Error, Result},
    levels::{self, MAX_QTY},
    meta, model,
};
use fearless_simd::{Level, Simd, dispatch, prelude::*};
use pco::{
    data_types::Number,
    standalone::{DecompressorItem, FileDecompressor},
};

/// Magic header for standalone Arrow-free core blocks produced by [`encode_book`].
pub const CORE_MAGIC: &[u8; 4] = b"LOBC";
/// Default `LOBC` writer version. Fast encoding retains version 1.
pub const CORE_VERSION: u8 = 2;
// Prevent confusing the new context layout with untagged v2 research blocks.
const EXTENDED_CONTEXTS: u8 = 1 << 7;
/// Maximum number of distinct tick slots allowed in one price grid (`2^20`).
pub const MAX_PRICE_SPAN: usize = 1 << 20;
/// Maximum supported base-10 decimal scale (`18`, i.e., `10^-18` resolution).
pub const MAX_SCALE: u8 = 18;
/// Exclusive upper bound on the magnitude of scaled integer prices and quantities (`10^18`).
pub const MAX_TICKS: u64 = MAX_QTY;
/// Maximum number of resting levels (`bids.len() + asks.len()`) allowed in one book seed.
pub const MAX_SEED_LEVELS: usize = 1 << 16;
/// Core payload flag indicating reversible top-N snapshot-diff encoding.
pub(crate) const BODY_FLAG_SNAPSHOT_DIFF: u8 = 1 << 0;
/// Core payload flag indicating an embedded starting resting L2 book state.
pub(crate) const BODY_FLAG_BOOK_SEED: u8 = 1 << 1;
/// Core payload flag indicating a compact sorted distinct-price table (`price_lo < 0`
/// or affine tick span `> MAX_PRICE_SPAN`).
pub(crate) const BODY_FLAG_PRICE_TABLE: u8 = 1 << 2;
pub(crate) const BODY_FLAGS_KNOWN: u8 =
    BODY_FLAG_SNAPSHOT_DIFF | BODY_FLAG_BOOK_SEED | BODY_FLAG_PRICE_TABLE;
/// Seed flag bit indicating the encoded block starts mid-snapshot.
pub(crate) const SEED_FLAG_CONTINUES_SNAPSHOT: u8 = 1 << 0;

pub(crate) const POW10_U64: [u64; 19] = [
    1,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
    10_000_000_000,
    100_000_000_000,
    1_000_000_000_000,
    10_000_000_000_000,
    100_000_000_000_000,
    1_000_000_000_000_000,
    10_000_000_000_000_000,
    100_000_000_000_000_000,
    1_000_000_000_000_000_000,
];

const POW10_F64: [f64; 19] = [
    1.0,
    10.0,
    100.0,
    1_000.0,
    10_000.0,
    100_000.0,
    1_000_000.0,
    10_000_000.0,
    100_000_000.0,
    1_000_000_000.0,
    10_000_000_000.0,
    100_000_000_000.0,
    1_000_000_000_000.0,
    10_000_000_000_000.0,
    100_000_000_000_000.0,
    1_000_000_000_000_000.0,
    10_000_000_000_000_000.0,
    100_000_000_000_000_000.0,
    1_000_000_000_000_000_000.0,
];

#[inline]
pub(crate) fn pow10_f64(scale: u8) -> f64 {
    POW10_F64
        .get(usize::from(scale))
        .copied()
        .unwrap_or_else(|| 10f64.powi(i32::from(scale)))
}

/// Encoding speed/compression trade-off for `LOBC`, `LOBP`, and `LOBZ`.
///
/// Optimal writes v2 blocks and parts. Fast retains the v1 wire format.
/// The seekable container stays at v1 in both modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EncodeMode {
    /// Default 2-pass cost-minimizing encoder (maximum compression ratio).
    #[default]
    Optimal,
    /// Single-pass heuristic encoder skipping Pass-1 training and Pass-2
    /// candidate cost search for higher write throughput.
    Fast,
}

impl EncodeMode {
    pub(crate) fn wire_header(self, flags: u8) -> [u8; 4] {
        match self {
            Self::Fast => [1, flags, 0, 0],
            Self::Optimal => [CORE_VERSION, flags | EXTENDED_CONTEXTS, 0, 0],
        }
    }
}

pub(crate) fn parse_wire_header(
    [version, flags, r0, r1]: [u8; 4],
    allowed: u8,
) -> Result<(u8, u8)> {
    let required = match version {
        1 => 0,
        CORE_VERSION => EXTENDED_CONTEXTS,
        _ => {
            return Err(Error::corrupt(format!(
                "unsupported block version {version}"
            )));
        }
    };
    if flags & !allowed != required || r0 != 0 || r1 != 0 {
        return Err(Error::corrupt("invalid block flags or reserved bytes"));
    }
    Ok((version, flags))
}

/// Keep the validated envelope version with the remaining bytes through
/// metadata, dictionary and entropy decoding, even across mixed-version parts.
#[derive(Clone, Copy)]
pub(crate) struct BlockBody<'a> {
    pub(crate) version: u8,
    pub(crate) bytes: &'a [u8],
}

/// Metadata for one grouped L2 update frame (consecutive rows sharing the same
/// timestamps, counters, and snapshot flag, ordered bids then asks).
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    /// Primary timestamp in caller units.
    pub ts: u64,
    /// Secondary timestamp (matching-engine or receipt time) in caller units.
    pub cts: u64,
    /// Exchange update identifier (0 when unused).
    pub u: u64,
    /// Exchange sequence number (0 when unused).
    pub seq: u64,
    /// Snapshot flag (`0` for delta, `1` for snapshot).
    pub snap: u8,
    /// Number of bid level updates in this frame.
    pub bids: u32,
    /// Number of ask level updates in this frame.
    pub asks: u32,
}

/// Validated block header and fixed-point price-grid metadata of one `LOBC` /
/// `LOBP` block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BookHeader {
    /// Number of L2 update rows stored in the block.
    pub rows: usize,
    /// Base-10 decimal places for prices (`0..=18`).
    pub p_scale: u8,
    /// Base-10 decimal places for quantities (`0..=18`).
    pub q_scale: u8,
    /// Lowest scaled integer price (`price * 10^p_scale`).
    pub price_lo: i64,
    /// Price tick step in scaled integer units (`>= 1`; always `1` when `has_price_table`).
    pub price_step: u64,
    /// Number of tick slots in the price grid (`1..=MAX_PRICE_SPAN`).
    pub price_span: usize,
    /// `true` when the block carries an embedded starting resting L2 book state.
    pub has_seed: bool,
    /// `true` when prices are stored via a compact sorted distinct-price table.
    pub has_price_table: bool,
}

impl BookHeader {
    /// Converts a scaled integer price (`price_ticks`) to the bit-exact `f64` value.
    #[inline]
    #[must_use]
    pub fn price_f64(self, price_ticks: i64) -> f64 {
        price_ticks as f64 / pow10_f64(self.p_scale)
    }

    /// Converts a scaled integer quantity (`qty_lots`) to the bit-exact `f64` value.
    #[inline]
    #[must_use]
    pub fn qty_f64(self, qty_lots: u64) -> f64 {
        qty_lots as f64 / pow10_f64(self.q_scale)
    }
}

/// One decoded L2 order-book update streamed directly from the predictor without
/// allocating output arrays or performing per-row `f64` divisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BookEvent {
    /// Primary timestamp in caller units.
    pub ts: i64,
    /// Secondary timestamp (matching-engine or receipt time) in caller units.
    pub cts: i64,
    /// Exchange update identifier (`0` when unused).
    pub u: i64,
    /// Exchange sequence number (`0` when unused).
    pub seq: i64,
    /// Snapshot flag (`true` for snapshot rows, `false` for deltas).
    pub is_snapshot: bool,
    /// Side indicator (`true` for bid, `false` for ask).
    pub is_bid: bool,
    /// Base-10 decimal places for [`Self::price_ticks`] (`0..=18`).
    pub p_scale: u8,
    /// Base-10 decimal places for [`Self::qty_lots`] (`0..=18`).
    pub q_scale: u8,
    /// Exact signed integer price in `10^-p_scale` units (`|price_ticks| < MAX_TICKS`).
    pub price_ticks: i64,
    /// Exact integer quantity in `10^-q_scale` units (`0` removes the level).
    pub qty_lots: u64,
}

const _: () = assert!(std::mem::size_of::<BookEvent>() == 56);

impl BookEvent {
    /// Converts [`Self::price_ticks`] back to the bit-exact IEEE-754 `f64` price.
    #[inline]
    #[must_use]
    pub fn price_f64(self) -> f64 {
        self.price_ticks as f64 / pow10_f64(self.p_scale)
    }

    /// Converts [`Self::qty_lots`] back to the bit-exact IEEE-754 `f64` quantity.
    #[inline]
    #[must_use]
    pub fn qty_f64(self) -> f64 {
        self.qty_lots as f64 / pow10_f64(self.q_scale)
    }
}

/// Live best bid and best ask tracked by the codec's block-local active-level
/// grid immediately after applying a [`BookEvent`].
///
/// Reflects active (`qty_lots > 0`) levels observed since the start of the
/// current `LOBC` block (including any embedded [`BookSeed`] resting levels).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BookBbo {
    /// Highest active bid price in `10^-p_scale` integer ticks, or `None` if no bid is active.
    pub best_bid_ticks: Option<i64>,
    /// Lowest active ask price in `10^-p_scale` integer ticks, or `None` if no ask is active.
    pub best_ask_ticks: Option<i64>,
}

impl BookBbo {
    /// Best bid converted to `f64` using `p_scale` (`0..=18`).
    #[inline]
    #[must_use]
    pub fn best_bid_f64(self, p_scale: u8) -> Option<f64> {
        self.best_bid_ticks.map(|t| t as f64 / pow10_f64(p_scale))
    }

    /// Best ask converted to `f64` using `p_scale` (`0..=18`).
    #[inline]
    #[must_use]
    pub fn best_ask_f64(self, p_scale: u8) -> Option<f64> {
        self.best_ask_ticks.map(|t| t as f64 / pow10_f64(p_scale))
    }

    /// Signed top-of-book spread in integer ticks (`best_ask_ticks - best_bid_ticks`),
    /// or `None` when either side is empty.
    #[inline]
    #[must_use]
    pub fn spread_ticks(self) -> Option<i64> {
        let bid = self.best_bid_ticks?;
        let ask = self.best_ask_ticks?;
        ask.checked_sub(bid)
    }
}

/// Metadata-only decode result returned by [`decode_meta`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedMeta {
    /// Number of L2 update rows stored in the block.
    pub rows: usize,
    /// Base-10 decimal places for prices (`0..=18`).
    pub p_scale: u8,
    /// Base-10 decimal places for quantities (`0..=18`).
    pub q_scale: u8,
    /// Lowest scaled integer price (`price * 10^p_scale`).
    pub price_lo: i64,
    /// Price tick step in scaled integer units (`>= 1`; always `1` when `has_price_table`).
    pub price_step: u64,
    /// Number of tick slots in the price grid (`1..=MAX_PRICE_SPAN`).
    pub price_span: usize,
    /// `true` when the block carries an embedded starting resting L2 book state.
    pub has_seed: bool,
    /// `true` when prices are stored via a compact sorted distinct-price table.
    pub has_price_table: bool,
    /// Decoded L2 frame headers (`ts`, `cts`, `u`, `seq`, `snap`, `bids`, `asks`).
    pub frames: Vec<Frame>,
}

impl DecodedMeta {
    /// Returns the block header and price-grid bounds as a [`BookHeader`].
    #[inline]
    #[must_use]
    pub fn header(&self) -> BookHeader {
        BookHeader {
            rows: self.rows,
            p_scale: self.p_scale,
            q_scale: self.q_scale,
            price_lo: self.price_lo,
            price_step: self.price_step,
            price_span: self.price_span,
            has_seed: self.has_seed,
            has_price_table: self.has_price_table,
        }
    }
}

/// One resting price level in an initial L2 order-book seed (`BODY_FLAG_BOOK_SEED`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BookSeedLevel {
    /// Exact signed integer price in `10^-p_scale` units (`|price_ticks| < MAX_TICKS`).
    pub price_ticks: i64,
    /// Exact positive integer quantity in `10^-q_scale` units (`1 <= qty_lots < MAX_TICKS`).
    pub qty_lots: u64,
}

impl BookSeedLevel {
    /// Converts [`Self::price_ticks`] to the bit-exact IEEE-754 `f64` price.
    #[inline]
    #[must_use]
    pub fn price_f64(self, p_scale: u8) -> f64 {
        self.price_ticks as f64 / pow10_f64(p_scale)
    }

    /// Converts [`Self::qty_lots`] to the bit-exact IEEE-754 `f64` quantity.
    #[inline]
    #[must_use]
    pub fn qty_f64(self, q_scale: u8) -> f64 {
        self.qty_lots as f64 / pow10_f64(q_scale)
    }
}

/// Borrowed starting resting L2 order-book state for seeded block encoding.
///
/// Both `bids` and `asks` must be sorted in strictly ascending order of
/// `price_ticks`, with `|price_ticks| < MAX_TICKS`, `1 <= qty_lots < MAX_TICKS`,
/// and `bids.len() + asks.len() <= MAX_SEED_LEVELS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BookSeedSlice<'a> {
    /// Base-10 decimal places for `price_ticks` (`0..=MAX_SCALE`).
    pub p_scale: u8,
    /// Base-10 decimal places for `qty_lots` (`0..=MAX_SCALE`).
    pub q_scale: u8,
    /// `true` when this block starts mid-snapshot continuing from a preceding block.
    pub continues_snapshot: bool,
    /// Resting bid levels sorted strictly ascending by `price_ticks`.
    pub bids: &'a [BookSeedLevel],
    /// Resting ask levels sorted strictly ascending by `price_ticks`.
    pub asks: &'a [BookSeedLevel],
}

/// Owned starting resting L2 order-book state decoded from a seeded block.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BookSeed {
    /// Base-10 decimal places for `price_ticks` (`0..=MAX_SCALE`).
    pub p_scale: u8,
    /// Base-10 decimal places for `qty_lots` (`0..=MAX_SCALE`).
    pub q_scale: u8,
    /// `true` when this block starts mid-snapshot continuing from a preceding block.
    pub continues_snapshot: bool,
    /// Resting bid levels sorted strictly ascending by `price_ticks`.
    pub bids: Vec<BookSeedLevel>,
    /// Resting ask levels sorted strictly ascending by `price_ticks`.
    pub asks: Vec<BookSeedLevel>,
}

impl BookSeed {
    /// Returns a borrowed [`BookSeedSlice`] view of this resting book state.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> BookSeedSlice<'_> {
        BookSeedSlice {
            p_scale: self.p_scale,
            q_scale: self.q_scale,
            continues_snapshot: self.continues_snapshot,
            bids: &self.bids,
            asks: &self.asks,
        }
    }

    /// Returns `true` when both resting bid and ask sides are empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bids.is_empty() && self.asks.is_empty()
    }

    /// Returns the top-of-book [`BookBbo`] implied by this resting seed state.
    #[inline]
    #[must_use]
    pub fn best_bbo(&self) -> BookBbo {
        BookBbo {
            best_bid_ticks: self.bids.last().map(|l| l.price_ticks),
            best_ask_ticks: self.asks.first().map(|l| l.price_ticks),
        }
    }
}

/// Borrowed columnar view of an ordered L2 book slice for [`encode_book`].
///
/// All supplied slices must have identical non-zero length. Prices must be
/// finite (signed allowed, `-0.0` rejected), quantities must be finite and
/// non-negative (`-0.0` rejected), and both must admit an exact base-10 decimal
/// scale (`0..=18` decimal places) with magnitude strictly below `10^18`.
#[derive(Clone, Copy, Debug)]
pub struct BookSlice<'a> {
    /// Primary timestamps (required, non-empty).
    pub ts: &'a [i64],
    /// Secondary timestamps; defaults to `ts` when `None`.
    pub cts: Option<&'a [i64]>,
    /// Optional update identifiers (0 when `None`).
    pub u: Option<&'a [i64]>,
    /// Optional sequence numbers (0 when `None`).
    pub seq: Option<&'a [i64]>,
    /// Optional snapshot flags (`false` when `None`).
    pub is_snapshot: Option<&'a [bool]>,
    /// Side indicator per row: `true` for bid, `false` for ask.
    pub is_bid: &'a [bool],
    /// Exact price values per row (signed allowed; `-0.0` rejected).
    pub price: &'a [f64],
    /// Exact quantity values per row (`0.0` removes a level).
    pub qty: &'a [f64],
}

/// Borrowed columnar view of an ordered L2 book slice using exact scaled integer
/// ticks and lots for [`encode_ticks`].
///
/// Avoids floating-point rounding and preserves full 18-digit exact integer
/// precision (`0..=MAX_SCALE` decimal places, magnitudes strictly below `MAX_TICKS`).
#[derive(Clone, Copy, Debug)]
pub struct TicksBookSlice<'a> {
    /// Primary timestamps (required, non-empty).
    pub ts: &'a [i64],
    /// Secondary timestamps; defaults to `ts` when `None`.
    pub cts: Option<&'a [i64]>,
    /// Optional update identifiers (0 when `None`).
    pub u: Option<&'a [i64]>,
    /// Optional sequence numbers (0 when `None`).
    pub seq: Option<&'a [i64]>,
    /// Optional snapshot flags (`false` when `None`).
    pub is_snapshot: Option<&'a [bool]>,
    /// Side indicator per row: `true` for bid, `false` for ask.
    pub is_bid: &'a [bool],
    /// Base-10 decimal places for `price_ticks` (`0..=MAX_SCALE`).
    pub p_scale: u8,
    /// Base-10 decimal places for `qty_lots` (`0..=MAX_SCALE`).
    pub q_scale: u8,
    /// Exact signed integer prices in `10^-p_scale` units (`|price_ticks| < MAX_TICKS`).
    pub price_ticks: &'a [i64],
    /// Exact integer quantities in `10^-q_scale` units (`0` removes a level; `< MAX_TICKS`).
    pub qty_lots: &'a [u64],
}

/// Owned columnar result returned by [`decode_book`].
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedBook {
    pub ts: Vec<i64>,
    pub cts: Vec<i64>,
    pub u: Vec<i64>,
    pub seq: Vec<i64>,
    pub is_snapshot: Vec<bool>,
    pub is_bid: Vec<bool>,
    pub price: Vec<f64>,
    pub qty: Vec<f64>,
}

/// Owned columnar exact-integer result returned by [`decode_ticks`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedTicksBook {
    pub ts: Vec<i64>,
    pub cts: Vec<i64>,
    pub u: Vec<i64>,
    pub seq: Vec<i64>,
    pub is_snapshot: Vec<bool>,
    pub is_bid: Vec<bool>,
    /// Base-10 decimal places for [`Self::price_ticks`] (`0..=MAX_SCALE`).
    pub p_scale: u8,
    /// Base-10 decimal places for [`Self::qty_lots`] (`0..=MAX_SCALE`).
    pub q_scale: u8,
    /// Exact signed integer prices in `10^-p_scale` units.
    pub price_ticks: Vec<i64>,
    /// Exact integer quantities in `10^-q_scale` units (`0` removes a level).
    pub qty_lots: Vec<u64>,
}

/// Reusable working buffers for encoding and decoding lobz core payloads.
#[derive(Default)]
pub struct Scratch {
    prices: Vec<u32>,
    quantities: Vec<u64>,
    price_ticks_buf: Vec<i64>,
    price_table: Vec<i64>,
    seed_bids: Vec<(u32, u64)>,
    seed_asks: Vec<(u32, u64)>,
    levels: levels::State,
    encode_model: Option<Box<model::EncodeBuffers>>,
    decode_model: Option<Box<model::DecodeBuffers>>,
}

#[derive(Clone, Copy)]
pub(crate) enum PriceInput<'a> {
    Float64(&'a [f64]),
    Ticks { scale: u8, values: &'a [i64] },
}

#[derive(Clone, Copy)]
pub(crate) enum QtyInput<'a> {
    Float64(&'a [f64]),
    Ticks { scale: u8, values: &'a [u64] },
}

pub(crate) struct RawInput<'a, B, S> {
    pub(crate) ts: &'a [i64],
    pub(crate) cts: &'a [i64],
    pub(crate) u: Option<&'a [i64]>,
    pub(crate) seq: Option<&'a [i64]>,
    pub(crate) snap: Option<S>,
    pub(crate) is_bid: B,
    pub(crate) price: PriceInput<'a>,
    pub(crate) qty: QtyInput<'a>,
}

/// Mapping from compact grid price slot indices `0..price_span` to exact signed
/// scaled integer price ticks.
#[derive(Clone, Copy)]
pub(crate) enum PriceMap<'a> {
    Affine { lo: i64, step: u64 },
    Table(&'a [i64]),
}

impl<'a> PriceMap<'a> {
    #[inline]
    pub(crate) fn from_header(header: BookHeader, table: &'a [i64]) -> Self {
        if header.has_price_table {
            debug_assert_eq!(table.len(), header.price_span);
            Self::Table(table)
        } else {
            Self::Affine {
                lo: header.price_lo,
                step: header.price_step,
            }
        }
    }

    #[inline]
    pub(crate) fn resolve(self, idx: usize) -> i64 {
        match self {
            Self::Affine { lo, step } => (lo as u64 + step * idx as u64) as i64,
            Self::Table(table) => table[idx],
        }
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn scale_and_validate_prices_simd<S: Simd>(
    simd: S,
    items: &[f64],
    factor: f64,
    out: &mut [i64],
) -> bool {
    let vf = S::f64s::splat(simd, factor);
    let vlimit = S::f64s::splat(simd, MAX_QTY as f64);
    let vneg_zero = S::f64s::splat(simd, -0.0).to_bits();
    let all_mask = (1u64 << S::f64s::LEN) - 1;
    let n = S::f64s::LEN;
    let mut in_chunks = items.chunks_exact(n);
    let mut out_chunks = out.chunks_exact_mut(n);
    for (ic, oc) in (&mut in_chunks).zip(&mut out_chunks) {
        let x = S::f64s::from_slice(simd, ic);
        let scaled = x * vf;
        let rounded = scaled.round();
        let ok = x.is_finite()
            & !x.to_bits().simd_eq(vneg_zero)
            & rounded.abs().simd_lt(vlimit)
            & (rounded / vf).to_bits().simd_eq(x.to_bits());
        if ok.to_bitmask() != all_mask {
            return false;
        }
        rounded.to_int::<S::i64s>().store_slice(oc);
    }
    let neg_zero_bits = (-0.0f64).to_bits();
    for (dst, &x) in out_chunks
        .into_remainder()
        .iter_mut()
        .zip(in_chunks.remainder())
    {
        let scaled = x * factor;
        let rounded = scaled.round();
        if !(x.is_finite()
            && x.to_bits() != neg_zero_bits
            && rounded.abs() < MAX_QTY as f64
            && (rounded / factor).to_bits() == x.to_bits())
        {
            return false;
        }
        *dst = rounded as i64;
    }
    true
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn scale_and_validate_simd<S: Simd>(simd: S, items: &[f64], factor: f64, out: &mut [u64]) -> bool {
    let vf = S::f64s::splat(simd, factor);
    let vlimit = S::f64s::splat(simd, MAX_QTY as f64);
    let all_mask = (1u64 << S::f64s::LEN) - 1;
    let n = S::f64s::LEN;
    let mut in_chunks = items.chunks_exact(n);
    let mut out_chunks = out.chunks_exact_mut(n);
    for (ic, oc) in (&mut in_chunks).zip(&mut out_chunks) {
        let x = S::f64s::from_slice(simd, ic);
        let scaled = x * vf;
        let rounded = scaled.round();
        let ok = x.is_finite()
            & !x.is_sign_negative()
            & rounded.simd_lt(vlimit)
            & (rounded / vf).to_bits().simd_eq(x.to_bits());
        if ok.to_bitmask() != all_mask {
            return false;
        }
        rounded.to_int::<S::u64s>().store_slice(oc);
    }
    for (dst, &x) in out_chunks
        .into_remainder()
        .iter_mut()
        .zip(in_chunks.remainder())
    {
        let scaled = x * factor;
        let rounded = scaled.round();
        if !(x.is_finite()
            && !x.is_sign_negative()
            && rounded < MAX_QTY as f64
            && (rounded / factor).to_bits() == x.to_bits())
        {
            return false;
        }
        *dst = rounded as u64;
    }
    true
}

fn scale_price_decimals_into(
    level: Level,
    items: &[f64],
    min_scale: u8,
    out: &mut Vec<i64>,
) -> Result<u8> {
    out.resize(items.len(), 0);
    (min_scale..=MAX_SCALE)
        .find(|&places| {
            let factor = pow10_f64(places);
            dispatch!(level, simd => scale_and_validate_prices_simd(simd, items, factor, out))
        })
        .ok_or_else(|| {
            Error::invalid_input(
                "prices must be finite (no -0.0) and fit an exact 0..=18 decimal scale with |price| < 1e18",
            )
        })
}

fn scale_qty_decimals_into(
    level: Level,
    items: &[f64],
    min_scale: u8,
    out: &mut Vec<u64>,
) -> Result<u8> {
    out.resize(items.len(), 0);
    (min_scale..=MAX_SCALE)
        .find(|&places| {
            let factor = pow10_f64(places);
            dispatch!(level, simd => scale_and_validate_simd(simd, items, factor, out))
        })
        .ok_or_else(|| {
            Error::invalid_input(
                "quantities must be finite, non-negative (no -0.0), and fit an exact 0..=18 decimal scale below 1e18",
            )
        })
}

fn validate_price_ticks(scale: u8, values: &[i64]) -> Result<()> {
    if scale > MAX_SCALE {
        return Err(Error::invalid_input(
            "decimal scale must be in 0..=18 (MAX_SCALE)",
        ));
    }
    if values.iter().any(|&v| v.unsigned_abs() >= MAX_QTY) {
        return Err(Error::invalid_input(
            "integer price ticks must have magnitude strictly below 10^18 (MAX_TICKS)",
        ));
    }
    Ok(())
}

fn validate_qty_ticks(scale: u8, values: &[u64]) -> Result<()> {
    if scale > MAX_SCALE {
        return Err(Error::invalid_input(
            "decimal scale must be in 0..=18 (MAX_SCALE)",
        ));
    }
    if values.iter().any(|&v| v >= MAX_QTY) {
        return Err(Error::invalid_input(
            "integer quantity lots must be strictly below 10^18 (MAX_TICKS)",
        ));
    }
    Ok(())
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn decode_prices_simd<S: Simd>(
    simd: S,
    idxs: &[u32],
    lo: u64,
    step: u64,
    pf: f64,
    out: &mut [f64],
) {
    let vpf = S::f64s::splat(simd, pf);
    let n = S::f64s::LEN;
    let mut in_chunks = idxs.chunks_exact(n);
    let mut out_chunks = out.chunks_exact_mut(n);
    let mut tmp = [0.0f64; 8];
    for (ic, oc) in (&mut in_chunks).zip(&mut out_chunks) {
        for (dst, &idx) in tmp[..n].iter_mut().zip(ic) {
            *dst = (lo + step * u64::from(idx)) as f64;
        }
        (S::f64s::from_slice(simd, &tmp[..n]) / vpf).store_slice(oc);
    }
    for (dst, &idx) in out_chunks
        .into_remainder()
        .iter_mut()
        .zip(in_chunks.remainder())
    {
        *dst = (lo + step * u64::from(idx)) as f64 / pf;
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn decode_price_table_simd<S: Simd>(
    simd: S,
    idxs: &[u32],
    table: &[i64],
    pf: f64,
    out: &mut [f64],
) {
    let vpf = S::f64s::splat(simd, pf);
    let n = S::f64s::LEN;
    let mut in_chunks = idxs.chunks_exact(n);
    let mut out_chunks = out.chunks_exact_mut(n);
    let mut tmp = [0.0f64; 8];
    for (ic, oc) in (&mut in_chunks).zip(&mut out_chunks) {
        for (dst, &idx) in tmp[..n].iter_mut().zip(ic) {
            *dst = table[idx as usize] as f64;
        }
        (S::f64s::from_slice(simd, &tmp[..n]) / vpf).store_slice(oc);
    }
    for (dst, &idx) in out_chunks
        .into_remainder()
        .iter_mut()
        .zip(in_chunks.remainder())
    {
        *dst = table[idx as usize] as f64 / pf;
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn decode_qtys_simd<S: Simd>(simd: S, qtys: &[u64], qf: f64, out: &mut [f64]) {
    let vqf = S::f64s::splat(simd, qf);
    let n = S::f64s::LEN;
    let mut in_chunks = qtys.chunks_exact(n);
    let mut out_chunks = out.chunks_exact_mut(n);
    for (ic, oc) in (&mut in_chunks).zip(&mut out_chunks) {
        (S::u64s::from_slice(simd, ic).to_float::<S::f64s>() / vqf).store_slice(oc);
    }
    for (dst, &q) in out_chunks
        .into_remainder()
        .iter_mut()
        .zip(in_chunks.remainder())
    {
        *dst = q as f64 / qf;
    }
}

pub(crate) fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn build_frames<B, S>(c: &RawInput<'_, B, S>) -> Vec<Frame>
where
    B: Fn(usize) -> bool,
    S: Fn(usize) -> bool,
{
    let n = c.ts.len();
    let mut frames = Vec::new();
    let mut i = 0;
    while i < n {
        let start = i;
        let ts0 = c.ts[i];
        let cts0 = c.cts[i];
        let u0 = c.u.map_or(0, |col| col[i]);
        let seq0 = c.seq.map_or(0, |col| col[i]);
        let snap0 = c.snap.as_ref().is_some_and(|f| f(i));
        let same = |idx: usize| {
            c.ts[idx] == ts0
                && c.cts[idx] == cts0
                && c.u.is_none_or(|col| col[idx] == u0)
                && c.seq.is_none_or(|col| col[idx] == seq0)
                && c.snap.as_ref().is_none_or(|f| f(idx) == snap0)
        };
        let split = if (c.is_bid)(start) {
            i += 1;
            while i < n && same(i) && (c.is_bid)(i) {
                i += 1;
            }
            let sp = i;
            while i < n && same(i) && !(c.is_bid)(i) {
                i += 1;
            }
            sp
        } else {
            i += 1;
            while i < n && same(i) && !(c.is_bid)(i) {
                i += 1;
            }
            start
        };
        frames.push(Frame {
            ts: ts0 as u64,
            cts: cts0 as u64,
            u: u0 as u64,
            seq: seq0 as u64,
            snap: u8::from(snap0),
            bids: (split - start) as u32,
            asks: (i - split) as u32,
        });
    }
    frames
}

pub(crate) fn take<const N: usize>(data: &mut &[u8]) -> Result<[u8; N]> {
    let (&chunk, rest) = data
        .split_first_chunk::<N>()
        .ok_or_else(|| Error::corrupt("unexpected end of lobz payload"))?;
    *data = rest;
    Ok(chunk)
}

#[inline]
pub(crate) fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline]
pub(crate) fn read_varint(src: &mut &[u8]) -> Result<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        let (&b, rest) = src
            .split_first()
            .ok_or_else(|| Error::corrupt("truncated varint"))?;
        *src = rest;
        if shift == 63 && b > 1 {
            return Err(Error::corrupt("varint overflow"));
        }
        val |= u64::from(b & 0x7F) << shift;
        if b < 0x80 {
            return Ok(val);
        }
        shift += 7;
    }
}

#[inline]
pub(crate) fn zig_i64(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
pub(crate) fn unzig_i64(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

/// Encodes a `u16` array using the smallest of:
/// - `0x00`: empty (1 byte total)
/// - `0x01`: LEB128 varint length + elements
/// - `0x02`: `u32` byte length + Pcodec standalone stream
pub(crate) fn write_compact_u16(out: &mut Vec<u8>, vals: &[u16]) -> Result<()> {
    if vals.is_empty() {
        out.push(0);
        return Ok(());
    }
    let mut raw = Vec::with_capacity(vals.len() * 2 + 4);
    write_varint(&mut raw, vals.len() as u64);
    for &v in vals {
        write_varint(&mut raw, u64::from(v));
    }
    if vals.len() >= 16 {
        let pco_bytes = pco::standalone::simple_compress(vals, &pco::ChunkConfig::default())?;
        if 5 + pco_bytes.len() < 1 + raw.len() {
            let len = u32::try_from(pco_bytes.len())
                .map_err(|_| Error::LimitExceeded("compact u16 Pcodec stream exceeds u32"))?;
            out.push(2);
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&pco_bytes);
            return Ok(());
        }
    }
    out.push(1);
    out.extend_from_slice(&raw);
    Ok(())
}

/// Decodes a compact `u16` array written by [`write_compact_u16`], enforcing `max`.
pub(crate) fn read_compact_u16(src: &mut &[u8], max: usize) -> Result<Vec<u16>> {
    let mode = take::<1>(src)?[0];
    match mode {
        0 => Ok(Vec::new()),
        1 => {
            let len = usize::try_from(read_varint(src)?)
                .map_err(|_| Error::corrupt("compact u16 length overflow"))?;
            if len == 0 || len > max {
                return Err(Error::corrupt("compact u16 length out of bounds"));
            }
            if src.len() < len {
                return Err(Error::corrupt("truncated compact u16 stream"));
            }
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                let v = read_varint(src)?;
                let v16 =
                    u16::try_from(v).map_err(|_| Error::corrupt("compact u16 value overflow"))?;
                out.push(v16);
            }
            Ok(out)
        }
        2 => {
            let ln = u32::from_le_bytes(take(src)?) as usize;
            let (sl, rest) = src
                .split_at_checked(ln)
                .ok_or_else(|| Error::corrupt("truncated compact u16 Pcodec stream"))?;
            *src = rest;
            table::<u16>(sl, max)
        }
        _ => Err(Error::corrupt("invalid compact u16 encoding tag")),
    }
}

/// Encodes a non-empty `u32` array into a self-contained byte buffer using the
/// smallest of LEB128 varint (`0x01`) or Pcodec (`0x02`). Empty arrays return `Vec::new()`.
pub(crate) fn encode_compact_u32(vals: &[u32]) -> Result<Vec<u8>> {
    if vals.is_empty() {
        return Ok(Vec::new());
    }
    let mut raw = Vec::with_capacity(vals.len() * 3 + 5);
    raw.push(1);
    write_varint(&mut raw, vals.len() as u64);
    for &v in vals {
        write_varint(&mut raw, u64::from(v));
    }
    if vals.len() >= 16 {
        let pco_bytes = pco::standalone::simple_compress(vals, &pco::ChunkConfig::default())?;
        if 1 + pco_bytes.len() < raw.len() {
            let mut out = Vec::with_capacity(1 + pco_bytes.len());
            out.push(2);
            out.extend_from_slice(&pco_bytes);
            return Ok(out);
        }
    }
    Ok(raw)
}

/// Decodes a compact `u32` slice written by [`encode_compact_u32`], enforcing `max`.
pub(crate) fn decode_compact_u32(mut bytes: &[u8], max: usize) -> Result<Vec<u32>> {
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let mode = take::<1>(&mut bytes)?[0];
    match mode {
        1 => {
            let len = usize::try_from(read_varint(&mut bytes)?)
                .map_err(|_| Error::corrupt("compact u32 length overflow"))?;
            if len == 0 || len > max {
                return Err(Error::corrupt("compact u32 length out of bounds"));
            }
            if bytes.len() < len {
                return Err(Error::corrupt("truncated compact u32 stream"));
            }
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                let v = read_varint(&mut bytes)?;
                let v32 =
                    u32::try_from(v).map_err(|_| Error::corrupt("compact u32 value overflow"))?;
                out.push(v32);
            }
            if !bytes.is_empty() {
                return Err(Error::corrupt("trailing bytes in compact u32 stream"));
            }
            Ok(out)
        }
        2 => table::<u32>(bytes, max),
        _ => Err(Error::corrupt("invalid compact u32 encoding tag")),
    }
}

pub(crate) fn table<T: Number>(bytes: &[u8], max: usize) -> Result<Vec<T>> {
    let (file, body) = FileDecompressor::new(bytes)?;
    if file.n_hint() > max {
        return Err(Error::LimitExceeded("Pcodec table exceeds decoded budget"));
    }
    let mut values = vec![T::default(); file.n_hint()];
    read_pco(&file, body, &mut values)?;
    Ok(values)
}

pub(crate) fn read_pco<T: Number>(
    file: &FileDecompressor,
    mut body: &[u8],
    mut dst: &mut [T],
) -> Result<()> {
    loop {
        match file.chunk_decompressor::<T, _>(body)? {
            DecompressorItem::EndOfData(end) => {
                if !end.is_empty() || !dst.is_empty() {
                    return Err(Error::corrupt("unexpected Pcodec column length"));
                }
                return Ok(());
            }
            DecompressorItem::Chunk(mut chunk) => {
                let n = chunk.n();
                if n == 0 || n > dst.len() {
                    return Err(Error::corrupt("oversized Pcodec chunk"));
                }
                let progress = chunk.read(&mut dst[..n])?;
                if !progress.finished || progress.n_processed != n {
                    return Err(Error::corrupt("truncated Pcodec chunk"));
                }
                body = chunk.into_src();
                dst = &mut dst[n..];
            }
        }
    }
}

enum CompactFixed<T> {
    Const(T),
    Values(Vec<T>),
}

/// Encodes a fixed-length non-empty `u32` sequence (`vals.len() >= 1`) using:
/// - `0x00`: constant — single LEB128 varint
/// - `0x01`: raw LEB128 — `vals.len()` varints (no inner count)
/// - `0x02`: Pcodec — `pco_len: u32 LE` + standalone Pcodec stream (when `len >= 16` and smaller)
fn write_compact_u32_fixed(out: &mut Vec<u8>, vals: &[u32]) -> Result<()> {
    debug_assert_ne!(vals, []);
    let first = vals[0];
    if vals.iter().all(|&v| v == first) {
        out.push(0);
        write_varint(out, u64::from(first));
        return Ok(());
    }
    let mut raw = Vec::with_capacity(vals.len() * 3);
    for &v in vals {
        write_varint(&mut raw, u64::from(v));
    }
    if vals.len() >= 16 {
        let pco_bytes = pco::standalone::simple_compress(vals, &pco::ChunkConfig::default())?;
        if 5 + pco_bytes.len() < 1 + raw.len() {
            let len = u32::try_from(pco_bytes.len())
                .map_err(|_| Error::LimitExceeded("compact u32 fixed Pcodec stream exceeds u32"))?;
            out.push(2);
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&pco_bytes);
            return Ok(());
        }
    }
    out.push(1);
    out.extend_from_slice(&raw);
    Ok(())
}

/// Encodes a fixed-length non-empty `u64` sequence (`vals.len() >= 1`) using:
/// - `0x00`: constant — single LEB128 varint
/// - `0x01`: raw LEB128 — `vals.len()` varints (no inner count)
/// - `0x02`: Pcodec — `pco_len: u32 LE` + standalone Pcodec stream (when `len >= 16` and smaller)
fn write_compact_u64_fixed(out: &mut Vec<u8>, vals: &[u64]) -> Result<()> {
    debug_assert_ne!(vals, []);
    let first = vals[0];
    if vals.iter().all(|&v| v == first) {
        out.push(0);
        write_varint(out, first);
        return Ok(());
    }
    let mut raw = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        write_varint(&mut raw, v);
    }
    if vals.len() >= 16 {
        let pco_bytes = pco::standalone::simple_compress(vals, &pco::ChunkConfig::default())?;
        if 5 + pco_bytes.len() < 1 + raw.len() {
            let len = u32::try_from(pco_bytes.len())
                .map_err(|_| Error::LimitExceeded("compact u64 fixed Pcodec stream exceeds u32"))?;
            out.push(2);
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&pco_bytes);
            return Ok(());
        }
    }
    out.push(1);
    out.extend_from_slice(&raw);
    Ok(())
}

/// Decodes a `compact_u32_fixed` stream of exact length `expected_len >= 1`.
/// Tag `0x00` returns [`CompactFixed::Const`] with zero allocation so callers can
/// validate bounds before expanding.
fn read_compact_u32_fixed_raw(src: &mut &[u8], expected_len: usize) -> Result<CompactFixed<u32>> {
    if expected_len == 0 {
        return Err(Error::corrupt("empty compact_u32_fixed length"));
    }
    let mode = take::<1>(src)?[0];
    match mode {
        0 => {
            let v = u32::try_from(read_varint(src)?)
                .map_err(|_| Error::corrupt("compact u32 fixed constant value overflow"))?;
            Ok(CompactFixed::Const(v))
        }
        1 => {
            if src.len() < expected_len {
                return Err(Error::corrupt("truncated compact u32 fixed varint stream"));
            }
            let mut out = Vec::with_capacity(expected_len);
            for _ in 0..expected_len {
                let v = u32::try_from(read_varint(src)?)
                    .map_err(|_| Error::corrupt("compact u32 fixed value overflow"))?;
                out.push(v);
            }
            Ok(CompactFixed::Values(out))
        }
        2 => {
            let ln = u32::from_le_bytes(take(src)?) as usize;
            let (sl, rest) = src
                .split_at_checked(ln)
                .ok_or_else(|| Error::corrupt("truncated compact u32 fixed Pcodec stream"))?;
            *src = rest;
            let vals = table::<u32>(sl, expected_len)?;
            if vals.len() != expected_len {
                return Err(Error::corrupt("compact u32 fixed Pcodec length mismatch"));
            }
            Ok(CompactFixed::Values(vals))
        }
        _ => Err(Error::corrupt("invalid compact u32 fixed encoding tag")),
    }
}

/// Decodes a `compact_u64_fixed` stream of exact length `expected_len >= 1`.
/// Tag `0x00` returns [`CompactFixed::Const`] with zero allocation so callers can
/// validate bounds before expanding.
fn read_compact_u64_fixed_raw(src: &mut &[u8], expected_len: usize) -> Result<CompactFixed<u64>> {
    if expected_len == 0 {
        return Err(Error::corrupt("empty compact_u64_fixed length"));
    }
    let mode = take::<1>(src)?[0];
    match mode {
        0 => Ok(CompactFixed::Const(read_varint(src)?)),
        1 => {
            if src.len() < expected_len {
                return Err(Error::corrupt("truncated compact u64 fixed varint stream"));
            }
            let mut out = Vec::with_capacity(expected_len);
            for _ in 0..expected_len {
                out.push(read_varint(src)?);
            }
            Ok(CompactFixed::Values(out))
        }
        2 => {
            let ln = u32::from_le_bytes(take(src)?) as usize;
            let (sl, rest) = src
                .split_at_checked(ln)
                .ok_or_else(|| Error::corrupt("truncated compact u64 fixed Pcodec stream"))?;
            *src = rest;
            let vals = table::<u64>(sl, expected_len)?;
            if vals.len() != expected_len {
                return Err(Error::corrupt("compact u64 fixed Pcodec length mismatch"));
            }
            Ok(CompactFixed::Values(vals))
        }
        _ => Err(Error::corrupt("invalid compact u64 fixed encoding tag")),
    }
}

fn encode_price_table_bytes(price_table: &[i64]) -> Result<Vec<u8>> {
    debug_assert_ne!(price_table, []);
    if price_table.len() == 1 {
        return Ok(Vec::new());
    }
    let mut gaps = Vec::with_capacity(price_table.len() - 1);
    for &[prev, next] in price_table.array_windows::<2>() {
        debug_assert!(next > prev);
        gaps.push(next.abs_diff(prev) - 1);
    }
    let mut out = Vec::new();
    write_compact_u64_fixed(&mut out, &gaps)?;
    Ok(out)
}

/// Logical byte cost per price-table entry (`i64`).
const PTABLE_ENTRY_BYTES: usize = 8;
/// Logical byte cost per resting seed level (`(u32, u64)` / `BookSeedLevel`).
const SEED_LEVEL_BYTES: usize = 16;

#[inline]
fn take_aux_bytes(budget: Option<&mut usize>, bytes: usize) -> Result<()> {
    if let Some(left) = budget {
        *left = left.checked_sub(bytes).ok_or(Error::LimitExceeded(
            "decoded metadata, price table, or book seed exceeds max_bytes budget",
        ))?;
    }
    Ok(())
}

#[inline]
fn ptable_logical_bytes(price_span: usize) -> Result<usize> {
    price_span
        .checked_mul(PTABLE_ENTRY_BYTES)
        .ok_or(Error::LimitExceeded(
            "decoded price table exceeds max_bytes budget",
        ))
}

#[inline]
fn seed_logical_bytes(level_count: usize) -> Result<usize> {
    level_count
        .checked_mul(SEED_LEVEL_BYTES)
        .ok_or(Error::LimitExceeded(
            "decoded book seed exceeds max_bytes budget",
        ))
}

fn decode_price_table_into(
    mut ptable_bytes: &[u8],
    price_lo: i64,
    price_span: usize,
    aux_budget: Option<&mut usize>,
    out: &mut Vec<i64>,
) -> Result<()> {
    out.clear();
    if price_span == 1 {
        if !ptable_bytes.is_empty() {
            return Err(Error::corrupt("non-empty price table for price_span == 1"));
        }
        take_aux_bytes(aux_budget, ptable_logical_bytes(price_span)?)?;
        out.push(price_lo);
        return Ok(());
    }
    take_aux_bytes(aux_budget, ptable_logical_bytes(price_span)?)?;
    let gaps = read_compact_u64_fixed_raw(&mut ptable_bytes, price_span - 1)?;
    if !ptable_bytes.is_empty() {
        return Err(Error::corrupt("trailing bytes in price table section"));
    }
    let max_allowed = i128::from((MAX_QTY - 1) as i64);
    match gaps {
        CompactFixed::Const(gap) => {
            let step = i128::from(gap) + 1;
            let last = i128::from(price_lo) + step * i128::from((price_span - 1) as u64);
            if last > max_allowed {
                return Err(Error::corrupt("price table constant gap exceeds MAX_TICKS"));
            }
            out.reserve(price_span);
            let mut cur = i128::from(price_lo);
            out.push(price_lo);
            for _ in 1..price_span {
                cur += step;
                out.push(cur as i64);
            }
        }
        CompactFixed::Values(gaps) => {
            out.reserve(price_span);
            let mut cur = i128::from(price_lo);
            out.push(price_lo);
            for gap in gaps {
                cur = cur + 1 + i128::from(gap);
                if cur > max_allowed {
                    return Err(Error::corrupt("price table entry exceeds MAX_TICKS"));
                }
                out.push(cur as i64);
            }
        }
    }
    Ok(())
}

fn validate_price_table_bytes(
    mut ptable_bytes: &[u8],
    price_lo: i64,
    price_span: usize,
    aux_budget: Option<&mut usize>,
) -> Result<()> {
    if price_span == 1 {
        if !ptable_bytes.is_empty() {
            return Err(Error::corrupt("non-empty price table for price_span == 1"));
        }
        take_aux_bytes(aux_budget, ptable_logical_bytes(price_span)?)?;
        return Ok(());
    }
    take_aux_bytes(aux_budget, ptable_logical_bytes(price_span)?)?;
    let gaps = read_compact_u64_fixed_raw(&mut ptable_bytes, price_span - 1)?;
    if !ptable_bytes.is_empty() {
        return Err(Error::corrupt("trailing bytes in price table section"));
    }
    let max_allowed = i128::from((MAX_QTY - 1) as i64);
    match gaps {
        CompactFixed::Const(gap) => {
            let step = i128::from(gap) + 1;
            let last = i128::from(price_lo) + step * i128::from((price_span - 1) as u64);
            if last > max_allowed {
                return Err(Error::corrupt("price table constant gap exceeds MAX_TICKS"));
            }
        }
        CompactFixed::Values(gaps) => {
            let mut cur = i128::from(price_lo);
            for gap in gaps {
                cur = cur + 1 + i128::from(gap);
                if cur > max_allowed {
                    return Err(Error::corrupt("price table entry exceeds MAX_TICKS"));
                }
            }
        }
    }
    Ok(())
}

fn validate_seed_side(levels: &[BookSeedLevel]) -> Result<()> {
    let mut prev: Option<i64> = None;
    for &lvl in levels {
        if lvl.price_ticks.unsigned_abs() >= MAX_QTY {
            return Err(Error::invalid_input(
                "seed price_ticks magnitude must be strictly below 10^18 (MAX_TICKS)",
            ));
        }
        if lvl.qty_lots == 0 || lvl.qty_lots >= MAX_QTY {
            return Err(Error::invalid_input(
                "seed qty_lots must be in 1..10^18 (1..MAX_TICKS)",
            ));
        }
        if prev.is_some_and(|p| lvl.price_ticks <= p) {
            return Err(Error::invalid_input(
                "seed levels on each side must be strictly increasing in price_ticks",
            ));
        }
        prev = Some(lvl.price_ticks);
    }
    Ok(())
}

/// Validates a caller-supplied [`BookSeedSlice`], returning `Ok(true)` if non-empty
/// or `Ok(false)` when empty (canonicalized to no seed).
fn validate_seed_slice(seed: &BookSeedSlice<'_>) -> Result<bool> {
    if seed.p_scale > MAX_SCALE || seed.q_scale > MAX_SCALE {
        return Err(Error::invalid_input(
            "seed decimal scale must be in 0..=18 (MAX_SCALE)",
        ));
    }
    if seed.bids.is_empty() && seed.asks.is_empty() {
        return Ok(false);
    }
    if seed.bids.len().saturating_add(seed.asks.len()) > MAX_SEED_LEVELS {
        return Err(Error::LimitExceeded(
            "book seed level count exceeds MAX_SEED_LEVELS",
        ));
    }
    validate_seed_side(seed.bids)?;
    validate_seed_side(seed.asks)?;
    Ok(true)
}

fn upscale_seed_side(
    levels: &[BookSeedLevel],
    p_shift: u8,
    q_shift: u8,
) -> Result<Vec<BookSeedLevel>> {
    let p_mult = i128::from(POW10_U64[usize::from(p_shift)]);
    let q_mult = u128::from(POW10_U64[usize::from(q_shift)]);
    let mut out = Vec::with_capacity(levels.len());
    for &lvl in levels {
        let p = i128::from(lvl.price_ticks) * p_mult;
        if p.unsigned_abs() >= u128::from(MAX_QTY) {
            return Err(Error::invalid_input(
                "upscaled seed price_ticks exceeds 10^18 (MAX_TICKS)",
            ));
        }
        let q = u128::from(lvl.qty_lots) * q_mult;
        if q >= u128::from(MAX_QTY) {
            return Err(Error::invalid_input(
                "upscaled seed qty_lots exceeds 10^18 (MAX_TICKS)",
            ));
        }
        out.push(BookSeedLevel {
            price_ticks: p as i64,
            qty_lots: q as u64,
        });
    }
    Ok(out)
}

fn encode_seed_bytes(
    continues_snapshot: bool,
    bids: &[(u32, u64)],
    asks: &[(u32, u64)],
) -> Result<Vec<u8>> {
    debug_assert!(!bids.is_empty() || !asks.is_empty());
    let mut out = Vec::new();
    let seed_flags = if continues_snapshot {
        SEED_FLAG_CONTINUES_SNAPSHOT
    } else {
        0
    };
    out.push(seed_flags);
    write_varint(&mut out, bids.len() as u64);
    write_varint(&mut out, asks.len() as u64);
    let mut gaps = Vec::new();
    let mut qtys = Vec::new();
    for side in [bids, asks] {
        if side.is_empty() {
            continue;
        }
        write_varint(&mut out, u64::from(side[0].0));
        if side.len() > 1 {
            gaps.clear();
            gaps.reserve(side.len() - 1);
            for &[a, b] in side.array_windows::<2>() {
                debug_assert!(b.0 > a.0);
                gaps.push(b.0 - a.0 - 1);
            }
            write_compact_u32_fixed(&mut out, &gaps)?;
        }
        qtys.clear();
        qtys.reserve(side.len());
        qtys.extend(side.iter().map(|&(_, q)| q));
        write_compact_u64_fixed(&mut out, &qtys)?;
    }
    Ok(out)
}

fn decode_seed_slots_into(
    mut src: &[u8],
    price_span: usize,
    max_seed_levels: usize,
    aux_budget: Option<&mut usize>,
    bids_out: &mut Vec<(u32, u64)>,
    asks_out: &mut Vec<(u32, u64)>,
) -> Result<bool> {
    bids_out.clear();
    asks_out.clear();
    let seed_flags = take::<1>(&mut src)?[0];
    if seed_flags & !SEED_FLAG_CONTINUES_SNAPSHOT != 0 {
        return Err(Error::corrupt("non-zero reserved flags in book seed"));
    }
    let continues_snapshot = seed_flags & SEED_FLAG_CONTINUES_SNAPSHOT != 0;
    let bid_count = usize::try_from(read_varint(&mut src)?)
        .map_err(|_| Error::corrupt("seed bid count overflow"))?;
    let ask_count = usize::try_from(read_varint(&mut src)?)
        .map_err(|_| Error::corrupt("seed ask count overflow"))?;
    if bid_count > price_span || ask_count > price_span {
        return Err(Error::corrupt("seed side level count exceeds price span"));
    }
    let total = bid_count
        .checked_add(ask_count)
        .ok_or_else(|| Error::corrupt("seed level count overflow"))?;
    if total == 0 {
        return Err(Error::corrupt("empty book seed with BOOK_SEED flag set"));
    }
    if total > MAX_SEED_LEVELS {
        return Err(Error::corrupt("book seed exceeds MAX_SEED_LEVELS"));
    }
    if total > max_seed_levels {
        return Err(Error::LimitExceeded(
            "book seed exceeds configured max_seed_levels",
        ));
    }
    take_aux_bytes(aux_budget, seed_logical_bytes(total)?)?;

    for (count, out) in [(bid_count, bids_out), (ask_count, asks_out)] {
        if count == 0 {
            continue;
        }
        let first_slot = read_varint(&mut src)?;
        if first_slot >= price_span as u64 {
            return Err(Error::corrupt("seed first slot exceeds price span"));
        }
        let slot_gaps = if count > 1 {
            let gaps = read_compact_u32_fixed_raw(&mut src, count - 1)?;
            if let CompactFixed::Const(gap) = gaps {
                let last =
                    u128::from(first_slot) + (u128::from(gap) + 1) * u128::from((count - 1) as u64);
                if last >= price_span as u128 {
                    return Err(Error::corrupt("seed constant slot gap exceeds price span"));
                }
            }
            Some(gaps)
        } else {
            None
        };
        let qtys = read_compact_u64_fixed_raw(&mut src, count)?;
        if let CompactFixed::Const(q) = qtys
            && (q == 0 || q >= MAX_QTY)
        {
            return Err(Error::corrupt("seed constant quantity out of range"));
        }

        out.reserve(count);
        let mut cur_slot = first_slot;
        let q0 = match &qtys {
            CompactFixed::Const(q) => *q,
            CompactFixed::Values(qs) => qs[0],
        };
        if q0 == 0 || q0 >= MAX_QTY {
            return Err(Error::corrupt("seed quantity out of range"));
        }
        out.push((cur_slot as u32, q0));
        for i in 1..count {
            let gap = match &slot_gaps {
                Some(CompactFixed::Const(g)) => *g,
                Some(CompactFixed::Values(gs)) => gs[i - 1],
                None => unreachable!(),
            };
            cur_slot = cur_slot
                .checked_add(1)
                .and_then(|v| v.checked_add(u64::from(gap)))
                .filter(|&s| s < price_span as u64)
                .ok_or_else(|| Error::corrupt("seed slot exceeds price span"))?;
            let q = match &qtys {
                CompactFixed::Const(q) => *q,
                CompactFixed::Values(qs) => qs[i],
            };
            if q == 0 || q >= MAX_QTY {
                return Err(Error::corrupt("seed quantity out of range"));
            }
            out.push((cur_slot as u32, q));
        }
    }

    if !src.is_empty() {
        return Err(Error::corrupt("trailing bytes in book seed"));
    }
    Ok(continues_snapshot)
}

fn validate_seed_bytes(
    mut src: &[u8],
    price_span: usize,
    max_seed_levels: usize,
    aux_budget: Option<&mut usize>,
) -> Result<(usize, usize)> {
    let seed_flags = take::<1>(&mut src)?[0];
    if seed_flags & !SEED_FLAG_CONTINUES_SNAPSHOT != 0 {
        return Err(Error::corrupt("non-zero reserved flags in book seed"));
    }
    let bid_count = usize::try_from(read_varint(&mut src)?)
        .map_err(|_| Error::corrupt("seed bid count overflow"))?;
    let ask_count = usize::try_from(read_varint(&mut src)?)
        .map_err(|_| Error::corrupt("seed ask count overflow"))?;
    if bid_count > price_span || ask_count > price_span {
        return Err(Error::corrupt("seed side level count exceeds price span"));
    }
    let total = bid_count
        .checked_add(ask_count)
        .ok_or_else(|| Error::corrupt("seed level count overflow"))?;
    if total == 0 {
        return Err(Error::corrupt("empty book seed with BOOK_SEED flag set"));
    }
    if total > MAX_SEED_LEVELS {
        return Err(Error::corrupt("book seed exceeds MAX_SEED_LEVELS"));
    }
    if total > max_seed_levels {
        return Err(Error::LimitExceeded(
            "book seed exceeds configured max_seed_levels",
        ));
    }
    take_aux_bytes(aux_budget, seed_logical_bytes(total)?)?;

    for count in [bid_count, ask_count] {
        if count == 0 {
            continue;
        }
        let first_slot = read_varint(&mut src)?;
        if first_slot >= price_span as u64 {
            return Err(Error::corrupt("seed first slot exceeds price span"));
        }
        if count > 1 {
            match read_compact_u32_fixed_raw(&mut src, count - 1)? {
                CompactFixed::Const(gap) => {
                    let last = u128::from(first_slot)
                        + (u128::from(gap) + 1) * u128::from((count - 1) as u64);
                    if last >= price_span as u128 {
                        return Err(Error::corrupt("seed constant slot gap exceeds price span"));
                    }
                }
                CompactFixed::Values(gaps) => {
                    let mut cur = first_slot;
                    for gap in gaps {
                        cur = cur
                            .checked_add(1)
                            .and_then(|v| v.checked_add(u64::from(gap)))
                            .filter(|&s| s < price_span as u64)
                            .ok_or_else(|| Error::corrupt("seed slot exceeds price span"))?;
                    }
                }
            }
        }
        match read_compact_u64_fixed_raw(&mut src, count)? {
            CompactFixed::Const(q) => {
                if q == 0 || q >= MAX_QTY {
                    return Err(Error::corrupt("seed constant quantity out of range"));
                }
            }
            CompactFixed::Values(qs) => {
                if qs.iter().any(|&q| q == 0 || q >= MAX_QTY) {
                    return Err(Error::corrupt("seed quantity out of range"));
                }
            }
        }
    }

    if !src.is_empty() {
        return Err(Error::corrupt("trailing bytes in book seed"));
    }
    Ok((bid_count, ask_count))
}

fn build_book_seed(
    header: BookHeader,
    price_map: PriceMap<'_>,
    continues_snapshot: bool,
    bids: &[(u32, u64)],
    asks: &[(u32, u64)],
) -> BookSeed {
    BookSeed {
        p_scale: header.p_scale,
        q_scale: header.q_scale,
        continues_snapshot,
        bids: bids
            .iter()
            .map(|&(slot, qty)| BookSeedLevel {
                price_ticks: price_map.resolve(slot as usize),
                qty_lots: qty,
            })
            .collect(),
        asks: asks
            .iter()
            .map(|&(slot, qty)| BookSeedLevel {
                price_ticks: price_map.resolve(slot as usize),
                qty_lots: qty,
            })
            .collect(),
    }
}

/// Decodes and validates a [`BookSeed`] directly from raw `seed_bytes` (plus
/// optional `ptable_bytes` when `header.has_price_table`), enforcing
/// `max_seed_levels`, optional `aux_budget`, and post-seed `price_span` bounds.
pub(crate) fn decode_seed_from_bytes(
    header: BookHeader,
    ptable_bytes: Option<&[u8]>,
    seed_bytes: &[u8],
    max_seed_levels: usize,
    mut aux_budget: Option<&mut usize>,
) -> Result<BookSeed> {
    let mut bid_slots = Vec::new();
    let mut ask_slots = Vec::new();
    let continues_snapshot = decode_seed_slots_into(
        seed_bytes,
        header.price_span,
        max_seed_levels,
        aux_budget.as_deref_mut(),
        &mut bid_slots,
        &mut ask_slots,
    )?;
    if header.has_price_table
        && header.price_span
            > header
                .rows
                .saturating_add(bid_slots.len())
                .saturating_add(ask_slots.len())
    {
        return Err(Error::corrupt(
            "price table span exceeds row and seed level count",
        ));
    }
    let mut price_table = Vec::new();
    if header.has_price_table {
        let pbytes = ptable_bytes.ok_or_else(|| Error::corrupt("missing price table section"))?;
        decode_price_table_into(
            pbytes,
            header.price_lo,
            header.price_span,
            aux_budget,
            &mut price_table,
        )?;
    }
    let price_map = PriceMap::from_header(header, &price_table);
    Ok(build_book_seed(
        header,
        price_map,
        continues_snapshot,
        &bid_slots,
        &ask_slots,
    ))
}

/// Parsed per-book header and zero-copy payload slices returned by [`parse_body_meta`].
pub(crate) struct ParsedBodyMeta<'a> {
    pub(crate) version: u8,
    pub(crate) header: BookHeader,
    pub(crate) frames: Vec<Frame>,
    pub(crate) ptable_bytes: Option<&'a [u8]>,
    pub(crate) diff_bytes: Option<&'a [u8]>,
    pub(crate) seed_bytes: Option<&'a [u8]>,
    pub(crate) rest: &'a [u8],
}

pub(crate) fn parse_body_meta_with_limits<'a>(
    rows: usize,
    body: BlockBody<'a>,
    max_seed_levels: usize,
    expected_frames: Option<usize>,
    aux_budget: Option<&mut usize>,
) -> Result<ParsedBodyMeta<'a>> {
    let mut data = body.bytes;
    let [body_flags, p_scale, q_scale] = take(&mut data)?;
    if body_flags & !BODY_FLAGS_KNOWN != 0 {
        return Err(Error::corrupt("non-zero reserved flags in core payload"));
    }
    let has_diff = body_flags & BODY_FLAG_SNAPSHOT_DIFF != 0;
    let has_seed = body_flags & BODY_FLAG_BOOK_SEED != 0;
    let has_price_table = body_flags & BODY_FLAG_PRICE_TABLE != 0;
    if has_diff && has_seed {
        return Err(Error::corrupt(
            "BODY_FLAG_SNAPSHOT_DIFF and BODY_FLAG_BOOK_SEED are mutually exclusive",
        ));
    }
    if p_scale > MAX_SCALE || q_scale > MAX_SCALE {
        return Err(Error::corrupt("invalid decimal scale"));
    }
    let price_lo = i64::from_le_bytes(take(&mut data)?);
    let price_step = u64::from_le_bytes(take(&mut data)?);
    let price_span = u32::from_le_bytes(take(&mut data)?) as usize;
    if price_span == 0 || price_span > MAX_PRICE_SPAN {
        return Err(Error::corrupt("invalid price grid span"));
    }

    let ptable_bytes = if has_price_table {
        if price_step != 1 || price_lo.unsigned_abs() >= MAX_QTY {
            return Err(Error::corrupt("invalid price table header bounds"));
        }
        if has_seed {
            let wire_max = rows.saturating_add(MAX_SEED_LEVELS).min(MAX_PRICE_SPAN);
            if price_span > wire_max {
                return Err(Error::corrupt(
                    "price table span exceeds maximum row and seed level count",
                ));
            }
            if price_span > rows.saturating_add(max_seed_levels) {
                return Err(Error::LimitExceeded(
                    "price table span exceeds configured max_seed_levels",
                ));
            }
        } else if price_span > rows {
            return Err(Error::corrupt("price table span exceeds block row count"));
        }
        let ptable_len = u32::from_le_bytes(take(&mut data)?) as usize;
        if (price_span == 1) != (ptable_len == 0) {
            return Err(Error::corrupt("invalid price table byte length"));
        }
        let (ptable, after_ptable) = data
            .split_at_checked(ptable_len)
            .ok_or_else(|| Error::corrupt("truncated price table section"))?;
        data = after_ptable;
        Some(ptable)
    } else {
        if price_lo < 0
            || price_step == 0
            || price_step
                .checked_mul(price_span as u64 - 1)
                .and_then(|val| (price_lo as u64).checked_add(val))
                .is_none_or(|value| value >= MAX_QTY)
        {
            return Err(Error::corrupt("invalid price grid bounds"));
        }
        None
    };

    let meta_len = u32::from_le_bytes(take(&mut data)?) as usize;
    let (metadata, mut rest) = data
        .split_at_checked(meta_len)
        .ok_or_else(|| Error::corrupt("truncated metadata section"))?;
    if let Some(frame_count_bytes) = metadata.first_chunk::<4>() {
        let frame_count = u32::from_le_bytes(*frame_count_bytes) as usize;
        if let Some(exp) = expected_frames
            && frame_count != exp
        {
            return Err(Error::corrupt(
                "per-book frame count mismatches multi-book frame order",
            ));
        }
        if frame_count <= rows {
            let frame_bytes = frame_count
                .checked_mul(std::mem::size_of::<Frame>())
                .ok_or(Error::LimitExceeded(
                    "decoded frame metadata exceeds max_bytes budget",
                ))?;
            take_aux_bytes(aux_budget, frame_bytes)?;
        }
    }
    let frames = meta::unpack(metadata, rows, body.version)?;
    let entries = frames.iter().try_fold(0usize, |acc, frame| {
        acc.checked_add(frame.asks as usize)?
            .checked_add(frame.bids as usize)
    });
    if entries != Some(rows) {
        return Err(Error::corrupt(
            "frame row total does not match block row count",
        ));
    }

    let diff_bytes = if has_diff {
        let diff_len = u32::from_le_bytes(take(&mut rest)?) as usize;
        let (diff, after_diff) = rest
            .split_at_checked(diff_len)
            .ok_or_else(|| Error::corrupt("truncated snapshot diff counts section"))?;
        rest = after_diff;
        Some(diff)
    } else {
        None
    };

    let seed_bytes = if has_seed {
        let seed_len = u32::from_le_bytes(take(&mut rest)?) as usize;
        if seed_len == 0 {
            return Err(Error::corrupt(
                "zero-length book seed with BOOK_SEED flag set",
            ));
        }
        let (seed, after_seed) = rest
            .split_at_checked(seed_len)
            .ok_or_else(|| Error::corrupt("truncated book seed section"))?;
        rest = after_seed;
        Some(seed)
    } else {
        None
    };

    let header = BookHeader {
        rows,
        p_scale,
        q_scale,
        price_lo,
        price_step,
        price_span,
        has_seed,
        has_price_table,
    };
    Ok(ParsedBodyMeta {
        version: body.version,
        header,
        frames,
        ptable_bytes,
        diff_bytes,
        seed_bytes,
        rest,
    })
}

pub(crate) fn parse_body_meta(rows: usize, body: BlockBody<'_>) -> Result<ParsedBodyMeta<'_>> {
    parse_body_meta_with_limits(rows, body, MAX_SEED_LEVELS, None, None)
}

pub(crate) fn parse_body_meta_budgeted<'a>(
    rows: usize,
    body: BlockBody<'a>,
    aux_budget: Option<&mut usize>,
) -> Result<ParsedBodyMeta<'a>> {
    parse_body_meta_with_limits(rows, body, MAX_SEED_LEVELS, None, aux_budget)
}

fn validate_parsed_body_envelope(
    parsed: &ParsedBodyMeta<'_>,
    max_seed_levels: usize,
    mut aux_budget: Option<&mut usize>,
) -> Result<()> {
    if let Some(diff_bytes) = parsed.diff_bytes {
        let diff_budget = parsed
            .frames
            .len()
            .checked_mul(16)
            .ok_or(Error::LimitExceeded(
                "decoded snapshot diff counts exceed max_bytes budget",
            ))?;
        take_aux_bytes(aux_budget.as_deref_mut(), diff_budget)?;
        let _ = meta::unpack_diff_counts(diff_bytes, parsed.frames.len(), parsed.header.rows)?;
    }
    if let Some(seed_bytes) = parsed.seed_bytes {
        let (bid_count, ask_count) = validate_seed_bytes(
            seed_bytes,
            parsed.header.price_span,
            max_seed_levels,
            aux_budget.as_deref_mut(),
        )?;
        if parsed.header.has_price_table
            && parsed.header.price_span
                > parsed
                    .header
                    .rows
                    .saturating_add(bid_count)
                    .saturating_add(ask_count)
        {
            return Err(Error::corrupt(
                "price table span exceeds row and seed level count",
            ));
        }
    }
    if let Some(ptable_bytes) = parsed.ptable_bytes {
        validate_price_table_bytes(
            ptable_bytes,
            parsed.header.price_lo,
            parsed.header.price_span,
            aux_budget,
        )?;
    }
    validate_body_envelope_tail(parsed.rest)
}

pub(crate) fn validate_body_envelope_tail(mut rest: &[u8]) -> Result<()> {
    let vocab_len = u32::from_le_bytes(take(&mut rest)?) as usize;
    let (_, model_bytes) = rest
        .split_at_checked(vocab_len)
        .ok_or_else(|| Error::corrupt("truncated dictionary section"))?;
    model::validate_stream_envelope(model_bytes)
}

pub(crate) fn validate_body_meta(
    rows: usize,
    body: BlockBody<'_>,
    mut aux_budget: Option<usize>,
) -> Result<(BookHeader, Vec<Frame>)> {
    let parsed = parse_body_meta_budgeted(rows, body, aux_budget.as_mut())?;
    validate_parsed_body_envelope(&parsed, MAX_SEED_LEVELS, aux_budget.as_mut())?;
    Ok((parsed.header, parsed.frames))
}

#[cfg(feature = "arrow")]
pub(crate) fn frames_ts_bounds(frames: &[Frame]) -> (i64, i64) {
    let mut min_ts = i64::MAX;
    let mut max_ts = i64::MIN;
    for frame in frames {
        let t = frame.ts as i64;
        min_ts = min_ts.min(t);
        max_ts = max_ts.max(t);
    }
    (min_ts, max_ts)
}

struct EventSink<'a> {
    header: BookHeader,
    price_map: PriceMap<'a>,
    consume: &'a mut dyn FnMut(BookEvent) -> Result<()>,
}

impl levels::RowSink for EventSink<'_> {
    #[inline]
    fn emit(
        &mut self,
        _pos: usize,
        frame: &Frame,
        is_bid: bool,
        price_idx: usize,
        qty_lots: u64,
        _best_bid_idx: Option<usize>,
        _best_ask_idx: Option<usize>,
    ) -> Result<()> {
        (self.consume)(BookEvent {
            ts: frame.ts as i64,
            cts: frame.cts as i64,
            u: frame.u as i64,
            seq: frame.seq as i64,
            is_snapshot: frame.snap != 0,
            is_bid,
            p_scale: self.header.p_scale,
            q_scale: self.header.q_scale,
            price_ticks: self.price_map.resolve(price_idx),
            qty_lots,
        })
    }
}

#[cfg(feature = "arrow")]
struct RangeEventSink<'a> {
    header: BookHeader,
    price_map: PriceMap<'a>,
    lo: i64,
    hi: i64,
    consume: &'a mut dyn FnMut(BookEvent) -> Result<()>,
}

#[cfg(feature = "arrow")]
impl levels::RowSink for RangeEventSink<'_> {
    #[inline]
    fn emit(
        &mut self,
        _pos: usize,
        frame: &Frame,
        is_bid: bool,
        price_idx: usize,
        qty_lots: u64,
        _best_bid_idx: Option<usize>,
        _best_ask_idx: Option<usize>,
    ) -> Result<()> {
        let ts = frame.ts as i64;
        if ts < self.lo || ts > self.hi {
            return Ok(());
        }
        (self.consume)(BookEvent {
            ts,
            cts: frame.cts as i64,
            u: frame.u as i64,
            seq: frame.seq as i64,
            is_snapshot: frame.snap != 0,
            is_bid,
            p_scale: self.header.p_scale,
            q_scale: self.header.q_scale,
            price_ticks: self.price_map.resolve(price_idx),
            qty_lots,
        })
    }
}

struct BboEventSink<'a> {
    header: BookHeader,
    price_map: PriceMap<'a>,
    consume: &'a mut dyn FnMut(BookEvent, BookBbo) -> Result<()>,
}

impl levels::RowSink for BboEventSink<'_> {
    const TRACK_BBO: bool = true;

    #[inline]
    fn emit(
        &mut self,
        _pos: usize,
        frame: &Frame,
        is_bid: bool,
        price_idx: usize,
        qty_lots: u64,
        best_bid_idx: Option<usize>,
        best_ask_idx: Option<usize>,
    ) -> Result<()> {
        let event = BookEvent {
            ts: frame.ts as i64,
            cts: frame.cts as i64,
            u: frame.u as i64,
            seq: frame.seq as i64,
            is_snapshot: frame.snap != 0,
            is_bid,
            p_scale: self.header.p_scale,
            q_scale: self.header.q_scale,
            price_ticks: self.price_map.resolve(price_idx),
            qty_lots,
        };
        let bbo = BookBbo {
            best_bid_ticks: best_bid_idx.map(|idx| self.price_map.resolve(idx)),
            best_ask_ticks: best_ask_idx.map(|idx| self.price_map.resolve(idx)),
        };
        (self.consume)(event, bbo)
    }
}

#[allow(clippy::too_many_arguments)]
fn index_price_ticks_with_seed(
    ticks: &[i64],
    seed_bids: &[BookSeedLevel],
    seed_asks: &[BookSeedLevel],
    out_prices: &mut Vec<u32>,
    out_price_table: &mut Vec<i64>,
    out_seed_bids: &mut Vec<(u32, u64)>,
    out_seed_asks: &mut Vec<(u32, u64)>,
) -> Result<(i64, u64, usize, bool)> {
    out_prices.clear();
    out_price_table.clear();
    out_seed_bids.clear();
    out_seed_asks.clear();

    let anchor = ticks[0];
    let (mut lo, mut hi, mut step) = (anchor, anchor, 0u64);
    let mut prices = ticks[1..].iter();
    for &scaled in prices.by_ref() {
        lo = lo.min(scaled);
        hi = hi.max(scaled);
        let d = scaled.abs_diff(anchor);
        if d != 0 {
            step = if step == 0 { d } else { gcd(d, step) };
            if step == 1 {
                break;
            }
        }
    }
    // The GCD cannot change after reaching one. Vectorize the remaining min/max.
    for &scaled in prices {
        lo = lo.min(scaled);
        hi = hi.max(scaled);
    }
    let mut seed_iter = seed_bids.iter().chain(seed_asks);
    if step != 1 {
        for &lvl in seed_iter.by_ref() {
            let scaled = lvl.price_ticks;
            lo = lo.min(scaled);
            hi = hi.max(scaled);
            let d = scaled.abs_diff(anchor);
            if d != 0 {
                step = if step == 0 { d } else { gcd(d, step) };
                if step == 1 {
                    break;
                }
            }
        }
    }
    for &lvl in seed_iter {
        let scaled = lvl.price_ticks;
        lo = lo.min(scaled);
        hi = hi.max(scaled);
    }
    let step = step.max(1);

    let use_table = lo < 0 || hi.abs_diff(lo) / step >= MAX_PRICE_SPAN as u64;
    if use_table {
        out_price_table.reserve(ticks.len() + seed_bids.len() + seed_asks.len());
        out_price_table.extend_from_slice(ticks);
        out_price_table.extend(seed_bids.iter().map(|l| l.price_ticks));
        out_price_table.extend(seed_asks.iter().map(|l| l.price_ticks));
        out_price_table.sort_unstable();
        out_price_table.dedup();
        if out_price_table.len() > MAX_PRICE_SPAN {
            out_price_table.clear();
            return Err(Error::LimitExceeded(
                "distinct price count exceeds MAX_PRICE_SPAN",
            ));
        }
        let span = out_price_table.len();
        let table_lo = out_price_table[0];
        out_prices.reserve(ticks.len());
        for &scaled in ticks {
            let idx = out_price_table
                .binary_search(&scaled)
                .expect("row price present in deduplicated price table");
            out_prices.push(idx as u32);
        }
        out_seed_bids.reserve(seed_bids.len());
        for &lvl in seed_bids {
            let idx = out_price_table
                .binary_search(&lvl.price_ticks)
                .expect("seed bid price present in deduplicated price table");
            out_seed_bids.push((idx as u32, lvl.qty_lots));
        }
        out_seed_asks.reserve(seed_asks.len());
        for &lvl in seed_asks {
            let idx = out_price_table
                .binary_search(&lvl.price_ticks)
                .expect("seed ask price present in deduplicated price table");
            out_seed_asks.push((idx as u32, lvl.qty_lots));
        }
        return Ok((table_lo, 1, span, true));
    }

    let span = (hi.abs_diff(lo) / step + 1) as usize;
    out_prices.reserve(ticks.len());
    out_seed_bids.reserve(seed_bids.len());
    out_seed_asks.reserve(seed_asks.len());
    if step == 1 {
        out_prices.extend(ticks.iter().map(|&scaled| scaled.abs_diff(lo) as u32));
        out_seed_bids.extend(
            seed_bids
                .iter()
                .map(|&lvl| (lvl.price_ticks.abs_diff(lo) as u32, lvl.qty_lots)),
        );
        out_seed_asks.extend(
            seed_asks
                .iter()
                .map(|&lvl| (lvl.price_ticks.abs_diff(lo) as u32, lvl.qty_lots)),
        );
    } else {
        // Every (scaled - lo) is an exact multiple of `step` and its
        // quotient is < MAX_PRICE_SPAN = 2^20 < 2^32, so multiplying by the
        // 32-bit 2-adic inverse of the odd factor recovers the exact index
        // without hardware division.
        let tz = step.trailing_zeros();
        let odd = (step >> tz) as u32;
        let mut inv = odd;
        for _ in 0..4 {
            inv = inv.wrapping_mul(2u32.wrapping_sub(odd.wrapping_mul(inv)));
        }
        debug_assert_eq!(odd.wrapping_mul(inv), 1);
        let to_slot = |scaled: i64| (((scaled.abs_diff(lo)) >> tz) as u32).wrapping_mul(inv);
        out_prices.extend(ticks.iter().map(|&scaled| to_slot(scaled)));
        out_seed_bids.extend(
            seed_bids
                .iter()
                .map(|&lvl| (to_slot(lvl.price_ticks), lvl.qty_lots)),
        );
        out_seed_asks.extend(
            seed_asks
                .iter()
                .map(|&lvl| (to_slot(lvl.price_ticks), lvl.qty_lots)),
        );
    }
    Ok((lo, step, span, false))
}

#[allow(clippy::type_complexity)]
fn decode_parsed_sidecar<'a>(
    parsed: &ParsedBodyMeta<'a>,
    mut aux_budget: Option<&mut usize>,
    price_table: &mut Vec<i64>,
    seed_bids: &mut Vec<(u32, u64)>,
    seed_asks: &mut Vec<(u32, u64)>,
) -> Result<(
    bool,
    Option<(Vec<(u32, u32)>, usize)>,
    levels::Dictionary,
    &'a [u8],
)> {
    price_table.clear();
    seed_bids.clear();
    seed_asks.clear();

    let continues_snapshot = if let Some(seed_bytes) = parsed.seed_bytes {
        let cont = decode_seed_slots_into(
            seed_bytes,
            parsed.header.price_span,
            MAX_SEED_LEVELS,
            aux_budget.as_deref_mut(),
            seed_bids,
            seed_asks,
        )?;
        if parsed.header.has_price_table
            && parsed.header.price_span
                > parsed
                    .header
                    .rows
                    .saturating_add(seed_bids.len())
                    .saturating_add(seed_asks.len())
        {
            return Err(Error::corrupt(
                "price table span exceeds row and seed level count",
            ));
        }
        cont
    } else {
        false
    };

    if let Some(ptable_bytes) = parsed.ptable_bytes {
        decode_price_table_into(
            ptable_bytes,
            parsed.header.price_lo,
            parsed.header.price_span,
            aux_budget.as_deref_mut(),
            price_table,
        )?;
    }

    let diff_state = if let Some(diff_bytes) = parsed.diff_bytes {
        let diff_budget = parsed
            .frames
            .len()
            .checked_mul(16)
            .ok_or(Error::LimitExceeded(
                "decoded snapshot diff counts exceed max_bytes budget",
            ))?;
        take_aux_bytes(aux_budget, diff_budget)?;
        Some(meta::unpack_diff_counts(
            diff_bytes,
            parsed.frames.len(),
            parsed.header.rows,
        )?)
    } else {
        None
    };

    let mut rest = parsed.rest;
    let len = u32::from_le_bytes(take(&mut rest)?) as usize;
    let (symbols, model_bytes) = rest
        .split_at_checked(len)
        .ok_or_else(|| Error::corrupt("truncated dictionary section"))?;
    let dict_budget = diff_state
        .as_ref()
        .map_or(parsed.header.rows, |&(_, dr)| dr);
    let dict = levels::Dictionary::decode(symbols, dict_budget)?;
    Ok((continues_snapshot, diff_state, dict, model_bytes))
}

impl Scratch {
    /// Encodes one validated L2 block body with an optional starting resting
    /// book seed into `out` (without outer container framing).
    pub(crate) fn pack_body_with_seed<B, S>(
        &mut self,
        input: &RawInput<'_, B, S>,
        seed: Option<&BookSeedSlice<'_>>,
        mode: EncodeMode,
        out: &mut Vec<u8>,
    ) -> Result<()>
    where
        B: Fn(usize) -> bool,
        S: Fn(usize) -> bool,
    {
        self.price_table.clear();
        self.price_ticks_buf.clear();
        self.seed_bids.clear();
        self.seed_asks.clear();

        let rows = input.ts.len();
        if rows == 0 || i32::try_from(rows).is_err() {
            return Err(Error::invalid_input(
                "L2 block must contain 1..=i32::MAX rows",
            ));
        }
        let active_seed = match seed {
            Some(s) => {
                if validate_seed_slice(s)? {
                    Some(s)
                } else {
                    None
                }
            }
            None => None,
        };

        let simd_level = Level::new();
        let min_p_scale = active_seed.map_or(0, |s| s.p_scale);
        let min_q_scale = active_seed.map_or(0, |s| s.q_scale);

        let p_scale = match input.price {
            PriceInput::Float64(price) => scale_price_decimals_into(
                simd_level,
                price,
                min_p_scale,
                &mut self.price_ticks_buf,
            )?,
            PriceInput::Ticks { scale, values } => {
                validate_price_ticks(scale, values)?;
                if let Some(s) = active_seed
                    && s.p_scale != scale
                {
                    return Err(Error::invalid_input(
                        "seed p_scale must match TicksBookSlice p_scale",
                    ));
                }
                scale
            }
        };

        let (q_scale, qty_ticks): (u8, &[u64]) = match input.qty {
            QtyInput::Float64(qty) => {
                let scale =
                    scale_qty_decimals_into(simd_level, qty, min_q_scale, &mut self.quantities)?;
                (scale, &self.quantities)
            }
            QtyInput::Ticks { scale, values } => {
                validate_qty_ticks(scale, values)?;
                if let Some(s) = active_seed
                    && s.q_scale != scale
                {
                    return Err(Error::invalid_input(
                        "seed q_scale must match TicksBookSlice q_scale",
                    ));
                }
                (scale, values)
            }
        };

        let aligned_seed_owned: Option<(Vec<BookSeedLevel>, Vec<BookSeedLevel>)> =
            if let Some(s) = active_seed {
                let p_shift = p_scale - s.p_scale;
                let q_shift = q_scale - s.q_scale;
                if p_shift != 0 || q_shift != 0 {
                    let bids = upscale_seed_side(s.bids, p_shift, q_shift)?;
                    let asks = upscale_seed_side(s.asks, p_shift, q_shift)?;
                    Some((bids, asks))
                } else {
                    None
                }
            } else {
                None
            };
        let (seed_bids_lvl, seed_asks_lvl): (&[BookSeedLevel], &[BookSeedLevel]) =
            match (&aligned_seed_owned, active_seed) {
                (Some((bids, asks)), _) => (bids.as_slice(), asks.as_slice()),
                (None, Some(s)) => (s.bids, s.asks),
                (None, None) => (&[], &[]),
            };

        let price_ticks_ref: &[i64] = match input.price {
            PriceInput::Float64(_) => &self.price_ticks_buf,
            PriceInput::Ticks { values, .. } => values,
        };
        let (lo, step, span, has_price_table) = index_price_ticks_with_seed(
            price_ticks_ref,
            seed_bids_lvl,
            seed_asks_lvl,
            &mut self.prices,
            &mut self.price_table,
            &mut self.seed_bids,
            &mut self.seed_asks,
        )?;

        let frames = build_frames(input);
        let timing = meta::pack(&frames, mode)?;
        let snap_diff = if active_seed.is_some() {
            None
        } else {
            levels::try_build_snapshot_diff(&frames, &self.prices, qty_ticks, span)
        };
        let mut body_flags = 0u8;
        if snap_diff.is_some() {
            body_flags |= BODY_FLAG_SNAPSHOT_DIFF;
        }
        if active_seed.is_some() {
            body_flags |= BODY_FLAG_BOOK_SEED;
        }
        if has_price_table {
            body_flags |= BODY_FLAG_PRICE_TABLE;
        }

        out.extend_from_slice(&[body_flags, p_scale, q_scale]);
        out.extend_from_slice(&lo.to_le_bytes());
        out.extend_from_slice(&step.to_le_bytes());
        out.extend_from_slice(&(span as u32).to_le_bytes());
        if has_price_table {
            let ptable_bytes = encode_price_table_bytes(&self.price_table)?;
            let ptable_len = u32::try_from(ptable_bytes.len())
                .map_err(|_| Error::LimitExceeded("price table section exceeds u32 length"))?;
            out.extend_from_slice(&ptable_len.to_le_bytes());
            out.extend_from_slice(&ptable_bytes);
        }
        let timing_len = u32::try_from(timing.len())
            .map_err(|_| Error::LimitExceeded("metadata section exceeds u32 length"))?;
        out.extend_from_slice(&timing_len.to_le_bytes());
        out.extend_from_slice(&timing);

        if let Some(diff) = snap_diff {
            let diff_bytes = meta::pack_diff_counts(&diff.diff_frames)?;
            let diff_len = u32::try_from(diff_bytes.len())
                .map_err(|_| Error::LimitExceeded("snapshot diff counts exceed u32 length"))?;
            out.extend_from_slice(&diff_len.to_le_bytes());
            out.extend_from_slice(&diff_bytes);

            let diff_rows = diff.diff_prices.len();
            let dict = levels::Dictionary::build(
                &mut self.levels,
                &diff.diff_frames,
                &diff.diff_prices,
                &diff.diff_quantities,
                span,
                None,
            );
            let vocabulary = encode_compact_u32(&dict.symbols)?;
            let vocab_len = u32::try_from(vocabulary.len())
                .map_err(|_| Error::LimitExceeded("vocabulary section exceeds u32 length"))?;
            out.extend_from_slice(&vocab_len.to_le_bytes());
            out.extend_from_slice(&vocabulary);

            let enc_buf = self
                .encode_model
                .get_or_insert_with(|| Box::new(model::EncodeBuffers::new()));
            let mut sink = levels::NoopSink;
            return match mode {
                EncodeMode::Optimal => {
                    let mut training = enc_buf.trainer();
                    levels::transfer_snapshot_diff(
                        &mut training,
                        &mut self.levels,
                        &frames,
                        &diff.diff_counts,
                        diff_rows,
                        &diff.diff_prices,
                        &diff.diff_quantities,
                        span,
                        &dict,
                        &mut sink,
                    )?;
                    let mut writer = training.into_writer(diff_rows);
                    levels::transfer_snapshot_diff(
                        &mut writer,
                        &mut self.levels,
                        &frames,
                        &diff.diff_counts,
                        diff_rows,
                        &diff.diff_prices,
                        &diff.diff_quantities,
                        span,
                        &dict,
                        &mut sink,
                    )?;
                    writer.finish(out)
                }
                EncodeMode::Fast => {
                    let mut writer = enc_buf.fast_writer(diff_rows);
                    levels::transfer_snapshot_diff(
                        &mut writer,
                        &mut self.levels,
                        &frames,
                        &diff.diff_counts,
                        diff_rows,
                        &diff.diff_prices,
                        &diff.diff_quantities,
                        span,
                        &dict,
                        &mut sink,
                    )?;
                    writer.finish(out)
                }
            };
        }

        let seed_slots = if let Some(s) = active_seed {
            let seed_bytes =
                encode_seed_bytes(s.continues_snapshot, &self.seed_bids, &self.seed_asks)?;
            let seed_len = u32::try_from(seed_bytes.len())
                .map_err(|_| Error::LimitExceeded("book seed section exceeds u32 length"))?;
            out.extend_from_slice(&seed_len.to_le_bytes());
            out.extend_from_slice(&seed_bytes);
            Some(levels::SeedSlots {
                bids: &self.seed_bids,
                asks: &self.seed_asks,
            })
        } else {
            None
        };

        let dict = levels::Dictionary::build(
            &mut self.levels,
            &frames,
            &self.prices,
            qty_ticks,
            span,
            seed_slots,
        );

        let vocabulary = encode_compact_u32(&dict.symbols)?;
        let vocab_len = u32::try_from(vocabulary.len())
            .map_err(|_| Error::LimitExceeded("vocabulary section exceeds u32 length"))?;
        out.extend_from_slice(&vocab_len.to_le_bytes());
        out.extend_from_slice(&vocabulary);

        let enc_buf = self
            .encode_model
            .get_or_insert_with(|| Box::new(model::EncodeBuffers::new()));
        let mut sink = levels::NoopSink;
        match mode {
            EncodeMode::Optimal => {
                let mut training = enc_buf.trainer();
                levels::transfer(
                    &mut training,
                    &mut self.levels,
                    &frames,
                    rows,
                    &self.prices,
                    qty_ticks,
                    span,
                    &dict,
                    seed_slots,
                    &mut sink,
                )?;
                let mut writer = training.into_writer(rows);
                levels::transfer(
                    &mut writer,
                    &mut self.levels,
                    &frames,
                    rows,
                    &self.prices,
                    qty_ticks,
                    span,
                    &dict,
                    seed_slots,
                    &mut sink,
                )?;
                writer.finish(out)
            }
            EncodeMode::Fast => {
                let mut writer = enc_buf.fast_writer(rows);
                levels::transfer(
                    &mut writer,
                    &mut self.levels,
                    &frames,
                    rows,
                    &self.prices,
                    qty_ticks,
                    span,
                    &dict,
                    seed_slots,
                    &mut sink,
                )?;
                writer.finish(out)
            }
        }
    }

    /// Decodes one validated L2 block body into `self.prices` (grid indices),
    /// `self.price_table` (when `PRICE_TABLE`), and `self.quantities` (lots),
    /// returning `(header, frames)`.
    pub(crate) fn unpack_body_raw(
        &mut self,
        rows: usize,
        data: BlockBody<'_>,
        mut aux_budget: Option<usize>,
    ) -> Result<(BookHeader, Vec<Frame>)> {
        let parsed = parse_body_meta_budgeted(rows, data, aux_budget.as_mut())?;
        let (_continues_snapshot, diff_state, dict, model_bytes) = decode_parsed_sidecar(
            &parsed,
            aux_budget.as_mut(),
            &mut self.price_table,
            &mut self.seed_bids,
            &mut self.seed_asks,
        )?;
        self.prices.resize(rows, 0);
        self.quantities.resize(rows, 0);

        let dec_buf = self
            .decode_model
            .get_or_insert_with(|| Box::new(model::DecodeBuffers::new()));
        let mut reader = model::Reader::new_with(dec_buf, model_bytes, parsed.version)?;
        let mut sink = levels::SliceSink {
            ps: &mut self.prices,
            qs: &mut self.quantities,
        };
        if let Some((diff_counts, diff_rows)) = diff_state {
            levels::transfer_snapshot_diff(
                &mut reader,
                &mut self.levels,
                &parsed.frames,
                &diff_counts,
                diff_rows,
                &[],
                &[],
                parsed.header.price_span,
                &dict,
                &mut sink,
            )?;
        } else {
            let seed_slots = parsed.header.has_seed.then_some(levels::SeedSlots {
                bids: &self.seed_bids,
                asks: &self.seed_asks,
            });
            levels::transfer(
                &mut reader,
                &mut self.levels,
                &parsed.frames,
                rows,
                &[],
                &[],
                parsed.header.price_span,
                &dict,
                seed_slots,
                &mut sink,
            )?;
        }
        reader.finish()?;
        Ok((parsed.header, parsed.frames))
    }

    #[cfg(feature = "arrow")]
    #[inline]
    pub(crate) fn raw_prices(&self) -> &[u32] {
        &self.prices
    }

    #[cfg(feature = "arrow")]
    #[inline]
    pub(crate) fn raw_quantities(&self) -> &[u64] {
        &self.quantities
    }

    #[inline]
    pub(crate) fn price_map(&self, header: BookHeader) -> PriceMap<'_> {
        PriceMap::from_header(header, &self.price_table)
    }

    #[inline]
    pub(crate) fn decode_prices_f64(&self, header: BookHeader) -> Vec<f64> {
        decode_prices_f64_slice(&self.prices, header, self.price_map(header))
    }

    #[inline]
    pub(crate) fn decode_qtys_f64(&self, header: BookHeader) -> Vec<f64> {
        decode_qtys_f64_slice(&self.quantities, header)
    }

    /// Decodes one validated L2 block body expecting exactly `rows` rows.
    pub(crate) fn unpack_body(&mut self, rows: usize, data: BlockBody<'_>) -> Result<DecodedBook> {
        let (header, frames) = self.unpack_body_raw(rows, data, None)?;
        let f = expand_frames(rows, &frames);
        let price_out = self.decode_prices_f64(header);
        let qty_out = self.decode_qtys_f64(header);

        Ok(DecodedBook {
            ts: f.ts,
            cts: f.cts,
            u: f.u,
            seq: f.seq,
            is_snapshot: f.is_snapshot,
            is_bid: f.is_bid,
            price: price_out,
            qty: qty_out,
        })
    }

    /// Decodes one validated L2 block body directly to exact integer ticks and lots.
    pub(crate) fn unpack_ticks_body(
        &mut self,
        rows: usize,
        data: BlockBody<'_>,
    ) -> Result<DecodedTicksBook> {
        let (header, frames) = self.unpack_body_raw(rows, data, None)?;
        let f = expand_frames(rows, &frames);
        let price_map = self.price_map(header);
        let price_ticks: Vec<i64> = self
            .prices
            .iter()
            .map(|&idx| price_map.resolve(idx as usize))
            .collect();
        let qty_lots = self.quantities.clone();

        Ok(DecodedTicksBook {
            ts: f.ts,
            cts: f.cts,
            u: f.u,
            seq: f.seq,
            is_snapshot: f.is_snapshot,
            is_bid: f.is_bid,
            p_scale: header.p_scale,
            q_scale: header.q_scale,
            price_ticks,
            qty_lots,
        })
    }

    fn unpack_events_from_parsed(
        &mut self,
        parsed: &ParsedBodyMeta<'_>,
        mut aux_budget: Option<usize>,
        consume: &mut dyn FnMut(BookEvent) -> Result<()>,
    ) -> Result<()> {
        let (_continues_snapshot, diff_state, dict, model_bytes) = decode_parsed_sidecar(
            parsed,
            aux_budget.as_mut(),
            &mut self.price_table,
            &mut self.seed_bids,
            &mut self.seed_asks,
        )?;
        let dec_buf = self
            .decode_model
            .get_or_insert_with(|| Box::new(model::DecodeBuffers::new()));
        let mut reader = model::Reader::new_with(dec_buf, model_bytes, parsed.version)?;
        let price_map = PriceMap::from_header(parsed.header, &self.price_table);
        let mut sink = EventSink {
            header: parsed.header,
            price_map,
            consume,
        };
        if let Some((diff_counts, diff_rows)) = diff_state {
            levels::transfer_snapshot_diff(
                &mut reader,
                &mut self.levels,
                &parsed.frames,
                &diff_counts,
                diff_rows,
                &[],
                &[],
                parsed.header.price_span,
                &dict,
                &mut sink,
            )?;
        } else {
            let seed_slots = parsed.header.has_seed.then_some(levels::SeedSlots {
                bids: &self.seed_bids,
                asks: &self.seed_asks,
            });
            levels::transfer(
                &mut reader,
                &mut self.levels,
                &parsed.frames,
                parsed.header.rows,
                &[],
                &[],
                parsed.header.price_span,
                &dict,
                seed_slots,
                &mut sink,
            )?;
        }
        reader.finish()
    }

    fn unpack_events_with_seed_from_parsed(
        &mut self,
        parsed: &ParsedBodyMeta<'_>,
        on_seed: &mut dyn FnMut(Option<BookSeed>) -> Result<()>,
        consume: &mut dyn FnMut(BookEvent, BookBbo) -> Result<()>,
    ) -> Result<()> {
        let (continues_snapshot, diff_state, dict, model_bytes) = decode_parsed_sidecar(
            parsed,
            None,
            &mut self.price_table,
            &mut self.seed_bids,
            &mut self.seed_asks,
        )?;
        let dec_buf = self
            .decode_model
            .get_or_insert_with(|| Box::new(model::DecodeBuffers::new()));
        let mut reader = model::Reader::new_with(dec_buf, model_bytes, parsed.version)?;
        let price_map = PriceMap::from_header(parsed.header, &self.price_table);

        let book_seed = parsed.header.has_seed.then(|| {
            build_book_seed(
                parsed.header,
                price_map,
                continues_snapshot,
                &self.seed_bids,
                &self.seed_asks,
            )
        });
        on_seed(book_seed)?;

        let mut sink = BboEventSink {
            header: parsed.header,
            price_map,
            consume,
        };
        if let Some((diff_counts, diff_rows)) = diff_state {
            levels::transfer_snapshot_diff(
                &mut reader,
                &mut self.levels,
                &parsed.frames,
                &diff_counts,
                diff_rows,
                &[],
                &[],
                parsed.header.price_span,
                &dict,
                &mut sink,
            )?;
        } else {
            let seed_slots = parsed.header.has_seed.then_some(levels::SeedSlots {
                bids: &self.seed_bids,
                asks: &self.seed_asks,
            });
            levels::transfer(
                &mut reader,
                &mut self.levels,
                &parsed.frames,
                parsed.header.rows,
                &[],
                &[],
                parsed.header.price_span,
                &dict,
                seed_slots,
                &mut sink,
            )?;
        }
        reader.finish()
    }

    #[cfg(feature = "arrow")]
    pub(crate) fn unpack_events_range(
        &mut self,
        parsed: &ParsedBodyMeta<'_>,
        min_ts: Option<i64>,
        max_ts: Option<i64>,
        mut aux_budget: Option<usize>,
        consume: &mut dyn FnMut(BookEvent) -> Result<()>,
    ) -> Result<()> {
        if min_ts.is_none() && max_ts.is_none() {
            return self.unpack_events_from_parsed(parsed, aux_budget, consume);
        }
        let (_continues_snapshot, diff_state, dict, model_bytes) = decode_parsed_sidecar(
            parsed,
            aux_budget.as_mut(),
            &mut self.price_table,
            &mut self.seed_bids,
            &mut self.seed_asks,
        )?;
        let dec_buf = self
            .decode_model
            .get_or_insert_with(|| Box::new(model::DecodeBuffers::new()));
        let mut reader = model::Reader::new_with(dec_buf, model_bytes, parsed.version)?;
        let price_map = PriceMap::from_header(parsed.header, &self.price_table);
        let mut sink = RangeEventSink {
            header: parsed.header,
            price_map,
            lo: min_ts.unwrap_or(i64::MIN),
            hi: max_ts.unwrap_or(i64::MAX),
            consume,
        };
        if let Some((diff_counts, diff_rows)) = diff_state {
            levels::transfer_snapshot_diff(
                &mut reader,
                &mut self.levels,
                &parsed.frames,
                &diff_counts,
                diff_rows,
                &[],
                &[],
                parsed.header.price_span,
                &dict,
                &mut sink,
            )?;
        } else {
            let seed_slots = parsed.header.has_seed.then_some(levels::SeedSlots {
                bids: &self.seed_bids,
                asks: &self.seed_asks,
            });
            levels::transfer(
                &mut reader,
                &mut self.levels,
                &parsed.frames,
                parsed.header.rows,
                &[],
                &[],
                parsed.header.price_span,
                &dict,
                seed_slots,
                &mut sink,
            )?;
        }
        reader.finish()
    }

    #[cfg(feature = "arrow")]
    pub(crate) fn verify_body(
        &mut self,
        parsed: &ParsedBodyMeta<'_>,
        price_limit: u64,
        qty_limit: u64,
        mut aux_budget: Option<usize>,
    ) -> Result<()> {
        let (_continues_snapshot, diff_state, dict, model_bytes) = decode_parsed_sidecar(
            parsed,
            aux_budget.as_mut(),
            &mut self.price_table,
            &mut self.seed_bids,
            &mut self.seed_asks,
        )?;
        let dec_buf = self
            .decode_model
            .get_or_insert_with(|| Box::new(model::DecodeBuffers::new()));
        let mut reader = model::Reader::new_with(dec_buf, model_bytes, parsed.version)?;
        let price_map = PriceMap::from_header(parsed.header, &self.price_table);
        let seed_slots = parsed.header.has_seed.then_some(levels::SeedSlots {
            bids: &self.seed_bids,
            asks: &self.seed_asks,
        });
        if price_limit < MAX_QTY || qty_limit < MAX_QTY {
            let mut sink = DecimalCheckSink {
                price_map,
                price_limit,
                qty_limit,
            };
            if let Some((diff_counts, diff_rows)) = diff_state {
                levels::transfer_snapshot_diff(
                    &mut reader,
                    &mut self.levels,
                    &parsed.frames,
                    &diff_counts,
                    diff_rows,
                    &[],
                    &[],
                    parsed.header.price_span,
                    &dict,
                    &mut sink,
                )?;
            } else {
                levels::transfer(
                    &mut reader,
                    &mut self.levels,
                    &parsed.frames,
                    parsed.header.rows,
                    &[],
                    &[],
                    parsed.header.price_span,
                    &dict,
                    seed_slots,
                    &mut sink,
                )?;
            }
        } else {
            let mut sink = levels::NoopSink;
            if let Some((diff_counts, diff_rows)) = diff_state {
                levels::transfer_snapshot_diff(
                    &mut reader,
                    &mut self.levels,
                    &parsed.frames,
                    &diff_counts,
                    diff_rows,
                    &[],
                    &[],
                    parsed.header.price_span,
                    &dict,
                    &mut sink,
                )?;
            } else {
                levels::transfer(
                    &mut reader,
                    &mut self.levels,
                    &parsed.frames,
                    parsed.header.rows,
                    &[],
                    &[],
                    parsed.header.price_span,
                    &dict,
                    seed_slots,
                    &mut sink,
                )?;
            }
        }
        reader.finish()
    }
}

fn decode_prices_f64_slice(
    prices: &[u32],
    header: BookHeader,
    price_map: PriceMap<'_>,
) -> Vec<f64> {
    let mut price_out = vec![0.0f64; prices.len()];
    if header.p_scale == 0 {
        match price_map {
            PriceMap::Affine { lo, step } => {
                let lo_u = lo as u64;
                for (dst, &idx) in price_out.iter_mut().zip(prices) {
                    *dst = (lo_u + step * u64::from(idx)) as f64;
                }
            }
            PriceMap::Table(table) => {
                for (dst, &idx) in price_out.iter_mut().zip(prices) {
                    *dst = table[idx as usize] as f64;
                }
            }
        }
    } else {
        let pf = pow10_f64(header.p_scale);
        let level = Level::new();
        match price_map {
            PriceMap::Affine { lo, step } => {
                dispatch!(level, simd => decode_prices_simd(simd, prices, lo as u64, step, pf, &mut price_out));
            }
            PriceMap::Table(table) => {
                dispatch!(level, simd => decode_price_table_simd(simd, prices, table, pf, &mut price_out));
            }
        }
    }
    price_out
}

fn decode_qtys_f64_slice(quantities: &[u64], header: BookHeader) -> Vec<f64> {
    let mut qty_out = vec![0.0f64; quantities.len()];
    if header.q_scale == 0 {
        for (dst, &q) in qty_out.iter_mut().zip(quantities) {
            *dst = q as f64;
        }
    } else {
        let qf = pow10_f64(header.q_scale);
        let level = Level::new();
        dispatch!(level, simd => decode_qtys_simd(simd, quantities, qf, &mut qty_out));
    }
    qty_out
}

pub(crate) struct ExpandedFrames {
    pub(crate) ts: Vec<i64>,
    pub(crate) cts: Vec<i64>,
    pub(crate) u: Vec<i64>,
    pub(crate) seq: Vec<i64>,
    pub(crate) is_snapshot: Vec<bool>,
    pub(crate) is_bid: Vec<bool>,
}

pub(crate) fn expand_frames(rows: usize, frames: &[Frame]) -> ExpandedFrames {
    expand_present(rows, frames, true, true, true)
}

pub(crate) fn expand_present(
    rows: usize,
    frames: &[Frame],
    cts_present: bool,
    u_present: bool,
    seq_present: bool,
) -> ExpandedFrames {
    let mut ts = vec![0i64; rows];
    let mut cts = vec![0i64; if cts_present { rows } else { 0 }];
    let mut update_ids = vec![0i64; if u_present { rows } else { 0 }];
    let mut seq = vec![0i64; if seq_present { rows } else { 0 }];
    let mut is_snapshot = vec![false; rows];
    let mut is_bid = vec![false; rows];
    let mut pos = 0usize;
    for frame in frames {
        let bids = frame.bids as usize;
        let count = bids + frame.asks as usize;
        let end = pos + count;
        ts[pos..end].fill(frame.ts as i64);
        if cts_present {
            cts[pos..end].fill(frame.cts as i64);
        }
        if u_present {
            update_ids[pos..end].fill(frame.u as i64);
        }
        if seq_present {
            seq[pos..end].fill(frame.seq as i64);
        }
        if frame.snap != 0 {
            is_snapshot[pos..end].fill(true);
        }
        if bids > 0 {
            is_bid[pos..pos + bids].fill(true);
        }
        pos = end;
    }
    ExpandedFrames {
        ts,
        cts,
        u: update_ids,
        seq,
        is_snapshot,
        is_bid,
    }
}

fn parse_core_header(bytes: &[u8], max_rows: usize) -> Result<(usize, BlockBody<'_>)> {
    let (data, crc_bytes) = bytes
        .split_last_chunk::<4>()
        .ok_or_else(|| Error::corrupt("truncated LOBC checksum"))?;
    if crc32fast::hash(data) != u32::from_le_bytes(*crc_bytes) {
        return Err(Error::corrupt("LOBC checksum mismatch"));
    }
    let mut body = data
        .strip_prefix(CORE_MAGIC)
        .ok_or_else(|| Error::corrupt("invalid LOBC magic"))?;
    let (version, _) = parse_wire_header(take(&mut body)?, 0)?;
    let rows = u32::from_le_bytes(take(&mut body)?) as usize;
    if rows == 0 || rows > i32::MAX as usize {
        return Err(Error::corrupt("invalid LOBC row count"));
    }
    if rows > max_rows {
        return Err(Error::LimitExceeded("LOBC row count exceeds max_rows"));
    }
    Ok((
        rows,
        BlockBody {
            version,
            bytes: body,
        },
    ))
}

/// Compresses one ordered L2 book slice into a self-contained checksummed `LOBC`
/// v2 binary block (no Apache Arrow dependency).
pub fn encode_book(input: &BookSlice<'_>) -> Result<Vec<u8>> {
    let mut scratch = Scratch::default();
    encode_book_with(input, &mut scratch)
}

/// Same as [`encode_book`], reusing caller-owned working buffers across calls.
pub fn encode_book_with(input: &BookSlice<'_>, scratch: &mut Scratch) -> Result<Vec<u8>> {
    encode_book_with_mode(input, EncodeMode::Optimal, scratch)
}

/// Same as [`encode_book_with`], selecting [`EncodeMode::Optimal`] (2-pass) or
/// [`EncodeMode::Fast`] (single-pass).
pub fn encode_book_with_mode(
    input: &BookSlice<'_>,
    mode: EncodeMode,
    scratch: &mut Scratch,
) -> Result<Vec<u8>> {
    encode_book_seeded(input, None, mode, scratch)
}

/// Same as [`encode_book_with_mode`], optionally embedding a starting resting
/// L2 order-book state (`BODY_FLAG_BOOK_SEED`) aligned to `max(row_scale, seed_scale)`.
pub fn encode_book_seeded(
    input: &BookSlice<'_>,
    seed: Option<&BookSeedSlice<'_>>,
    mode: EncodeMode,
    scratch: &mut Scratch,
) -> Result<Vec<u8>> {
    let n = input.ts.len();
    if n == 0 || n > i32::MAX as usize {
        return Err(Error::invalid_input(
            "book slice must have 1..=i32::MAX rows",
        ));
    }
    let cts = input.cts.unwrap_or(input.ts);
    if cts.len() != n
        || input.is_bid.len() != n
        || input.price.len() != n
        || input.qty.len() != n
        || input.u.is_some_and(|col| col.len() != n)
        || input.seq.is_some_and(|col| col.len() != n)
        || input.is_snapshot.is_some_and(|col| col.len() != n)
    {
        return Err(Error::invalid_input(
            "all BookSlice columns must have equal length",
        ));
    }

    let mut out = Vec::new();
    out.extend_from_slice(CORE_MAGIC);
    out.extend_from_slice(&mode.wire_header(0));
    out.extend_from_slice(&(n as u32).to_le_bytes());

    let raw = RawInput {
        ts: input.ts,
        cts,
        u: input.u,
        seq: input.seq,
        snap: input.is_snapshot.map(|s| move |i: usize| s[i]),
        is_bid: |i: usize| input.is_bid[i],
        price: PriceInput::Float64(input.price),
        qty: QtyInput::Float64(input.qty),
    };
    scratch.pack_body_with_seed(&raw, seed, mode, &mut out)?;
    let crc = crc32fast::hash(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(out)
}

/// Compresses one ordered L2 book slice supplied as exact integer ticks and
/// lots into a self-contained checksummed `LOBC` v2 binary block (no Apache
/// Arrow dependency, zero floating-point conversion).
pub fn encode_ticks(input: &TicksBookSlice<'_>) -> Result<Vec<u8>> {
    let mut scratch = Scratch::default();
    encode_ticks_with(input, &mut scratch)
}

/// Same as [`encode_ticks`], reusing caller-owned working buffers across calls.
pub fn encode_ticks_with(input: &TicksBookSlice<'_>, scratch: &mut Scratch) -> Result<Vec<u8>> {
    encode_ticks_with_mode(input, EncodeMode::Optimal, scratch)
}

/// Same as [`encode_ticks_with`], selecting [`EncodeMode::Optimal`] (2-pass) or
/// [`EncodeMode::Fast`] (single-pass).
pub fn encode_ticks_with_mode(
    input: &TicksBookSlice<'_>,
    mode: EncodeMode,
    scratch: &mut Scratch,
) -> Result<Vec<u8>> {
    encode_ticks_seeded(input, None, mode, scratch)
}

/// Same as [`encode_ticks_with_mode`], optionally embedding a starting resting
/// L2 order-book state (`BODY_FLAG_BOOK_SEED`) with scales matching `input`.
pub fn encode_ticks_seeded(
    input: &TicksBookSlice<'_>,
    seed: Option<&BookSeedSlice<'_>>,
    mode: EncodeMode,
    scratch: &mut Scratch,
) -> Result<Vec<u8>> {
    let n = input.ts.len();
    if n == 0 || n > i32::MAX as usize {
        return Err(Error::invalid_input(
            "book slice must have 1..=i32::MAX rows",
        ));
    }
    let cts = input.cts.unwrap_or(input.ts);
    if cts.len() != n
        || input.is_bid.len() != n
        || input.price_ticks.len() != n
        || input.qty_lots.len() != n
        || input.u.is_some_and(|col| col.len() != n)
        || input.seq.is_some_and(|col| col.len() != n)
        || input.is_snapshot.is_some_and(|col| col.len() != n)
    {
        return Err(Error::invalid_input(
            "all TicksBookSlice columns must have equal length",
        ));
    }

    let mut out = Vec::new();
    out.extend_from_slice(CORE_MAGIC);
    out.extend_from_slice(&mode.wire_header(0));
    out.extend_from_slice(&(n as u32).to_le_bytes());

    let raw = RawInput {
        ts: input.ts,
        cts,
        u: input.u,
        seq: input.seq,
        snap: input.is_snapshot.map(|s| move |i: usize| s[i]),
        is_bid: |i: usize| input.is_bid[i],
        price: PriceInput::Ticks {
            scale: input.p_scale,
            values: input.price_ticks,
        },
        qty: QtyInput::Ticks {
            scale: input.q_scale,
            values: input.qty_lots,
        },
    };
    scratch.pack_body_with_seed(&raw, seed, mode, &mut out)?;
    let crc = crc32fast::hash(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(out)
}

/// Decodes a `LOBC` v1 or v2 block created by [`encode_book`] or [`encode_ticks`]
/// into exact integer ticks and lots without performing `f64` divisions.
pub fn decode_ticks(bytes: &[u8], max_rows: usize) -> Result<DecodedTicksBook> {
    let mut scratch = Scratch::default();
    decode_ticks_with(bytes, max_rows, &mut scratch)
}

/// Same as [`decode_ticks`], reusing caller-owned working buffers across calls.
pub fn decode_ticks_with(
    bytes: &[u8],
    max_rows: usize,
    scratch: &mut Scratch,
) -> Result<DecodedTicksBook> {
    let (rows, body) = parse_core_header(bytes, max_rows)?;
    scratch.unpack_ticks_body(rows, body)
}

/// Decodes a `LOBC` v1 or v2 block created by [`encode_book`], enforcing `max_rows`
/// before allocating output buffers and verifying its CRC32 checksum.
pub fn decode_book(bytes: &[u8], max_rows: usize) -> Result<DecodedBook> {
    let mut scratch = Scratch::default();
    decode_book_with(bytes, max_rows, &mut scratch)
}

/// Same as [`decode_book`], reusing caller-owned working buffers across calls.
pub fn decode_book_with(
    bytes: &[u8],
    max_rows: usize,
    scratch: &mut Scratch,
) -> Result<DecodedBook> {
    let (rows, body) = parse_core_header(bytes, max_rows)?;
    scratch.unpack_body(rows, body)
}

/// Decodes and validates the optional starting resting [`BookSeed`] embedded in
/// a `LOBC` v1 or v2 block without decoding vocabulary or `rANS` streams.
///
/// Returns `Ok(None)` when the block has no embedded book seed. Enforces both
/// `max_rows` and `max_seed_levels` before allocating seed buffers.
pub fn decode_book_seed(
    bytes: &[u8],
    max_rows: usize,
    max_seed_levels: usize,
) -> Result<Option<BookSeed>> {
    let (rows, body) = parse_core_header(bytes, max_rows)?;
    let parsed = parse_body_meta_with_limits(rows, body, max_seed_levels, None, None)?;
    if let Some(seed_bytes) = parsed.seed_bytes {
        let mut rest = parsed.rest;
        let vocab_len = u32::from_le_bytes(take(&mut rest)?) as usize;
        let (_, model_bytes) = rest
            .split_at_checked(vocab_len)
            .ok_or_else(|| Error::corrupt("truncated dictionary section"))?;
        model::validate_stream_envelope(model_bytes)?;
        decode_seed_from_bytes(
            parsed.header,
            parsed.ptable_bytes,
            seed_bytes,
            max_seed_levels,
            None,
        )
        .map(Some)
    } else {
        validate_parsed_body_envelope(&parsed, max_seed_levels, None)?;
        Ok(None)
    }
}

/// Streams decoded L2 updates from a `LOBC` v1 or v2 core block directly into
/// `consume` without allocating output column vectors or performing per-row
/// `f64` divisions.
///
/// CRC32, header bounds, frame metadata, dictionary, and `rANS` table headers
/// are validated before emitting the first event; literal and `rANS` EOF
/// invariants are verified after the last event, so callers must check the
/// returned [`Result`].
pub fn decode_events(
    bytes: &[u8],
    max_rows: usize,
    consume: impl FnMut(BookEvent) -> Result<()>,
) -> Result<BookHeader> {
    let mut scratch = Scratch::default();
    decode_events_with(bytes, max_rows, &mut scratch, consume)
}

/// Same as [`decode_events`], reusing caller-owned working buffers across calls.
pub fn decode_events_with(
    bytes: &[u8],
    max_rows: usize,
    scratch: &mut Scratch,
    mut consume: impl FnMut(BookEvent) -> Result<()>,
) -> Result<BookHeader> {
    let (rows, body) = parse_core_header(bytes, max_rows)?;
    let parsed = parse_body_meta(rows, body)?;
    scratch.unpack_events_from_parsed(&parsed, None, &mut consume)?;
    Ok(parsed.header)
}

/// Same as [`decode_events_with`], also exposing the block-local [`BookBbo`]
/// directly from the codec's active price-level grid after each update.
pub fn decode_events_with_bbo(
    bytes: &[u8],
    max_rows: usize,
    scratch: &mut Scratch,
    consume: impl FnMut(BookEvent, BookBbo) -> Result<()>,
) -> Result<BookHeader> {
    decode_events_with_seed(bytes, max_rows, scratch, |_| Ok(()), consume)
}

/// Same as [`decode_events_with_bbo`], delivering the optional starting resting
/// [`BookSeed`] via `on_seed` after full pre-decode validation (CRC32, header,
/// price table, seed, metadata, dictionary, and `rANS` headers) and strictly
/// before the first [`BookEvent`].
pub fn decode_events_with_seed(
    bytes: &[u8],
    max_rows: usize,
    scratch: &mut Scratch,
    on_seed: impl FnOnce(Option<BookSeed>) -> Result<()>,
    mut consume: impl FnMut(BookEvent, BookBbo) -> Result<()>,
) -> Result<BookHeader> {
    let (rows, body) = parse_core_header(bytes, max_rows)?;
    let parsed = parse_body_meta(rows, body)?;
    let mut on_seed = Some(on_seed);
    scratch.unpack_events_with_seed_from_parsed(
        &parsed,
        &mut |seed| on_seed.take().expect("on_seed called once")(seed),
        &mut consume,
    )?;
    Ok(parsed.header)
}

/// Decodes and validates only the header, price-grid bounds, and `Pcodec` frame
/// metadata of a `LOBC` v1 or v2 block, skipping vocabulary decompression, `rANS`
/// decoding, and the L2 book predictor.
pub fn decode_meta(bytes: &[u8], max_rows: usize) -> Result<DecodedMeta> {
    let (rows, body) = parse_core_header(bytes, max_rows)?;
    let (header, frames) = validate_body_meta(rows, body, None)?;
    Ok(DecodedMeta {
        rows: header.rows,
        p_scale: header.p_scale,
        q_scale: header.q_scale,
        price_lo: header.price_lo,
        price_step: header.price_step,
        price_span: header.price_span,
        has_seed: header.has_seed,
        has_price_table: header.has_price_table,
        frames,
    })
}

#[cfg(feature = "arrow")]
pub(crate) struct MultiBookSeed {
    pub(crate) continues_snapshot: bool,
    pub(crate) bids: Vec<(u32, u64)>,
    pub(crate) asks: Vec<(u32, u64)>,
}

#[cfg(feature = "arrow")]
impl MultiBookSeed {
    #[inline]
    fn is_empty(&self) -> bool {
        self.bids.is_empty() && self.asks.is_empty()
    }

    #[inline]
    fn as_slots(&self) -> levels::SeedSlots<'_> {
        levels::SeedSlots {
            bids: &self.bids,
            asks: &self.asks,
        }
    }
}

#[cfg(feature = "arrow")]
pub(crate) struct MultiBookInput {
    pub(crate) frames: Vec<Frame>,
    pub(crate) p_scale: u8,
    pub(crate) q_scale: u8,
    pub(crate) price_lo: i64,
    pub(crate) price_step: u64,
    pub(crate) price_span: usize,
    pub(crate) price_table: Vec<i64>,
    pub(crate) prices: Vec<u32>,
    pub(crate) quantities: Vec<u64>,
    pub(crate) seed: Option<MultiBookSeed>,
}

#[cfg(feature = "arrow")]
pub(crate) struct ParsedMultiBook {
    pub(crate) header: BookHeader,
    pub(crate) frames: Vec<Frame>,
    pub(crate) price_table: Vec<i64>,
    pub(crate) diff_state: Option<(Vec<(u32, u32)>, usize)>,
    pub(crate) seed: Option<MultiBookSeed>,
}

#[cfg(feature = "arrow")]
impl ParsedMultiBook {
    #[inline]
    fn price_map(&self) -> PriceMap<'_> {
        PriceMap::from_header(self.header, &self.price_table)
    }

    #[inline]
    fn seed_slots(&self) -> Option<levels::SeedSlots<'_>> {
        self.seed.as_ref().map(MultiBookSeed::as_slots)
    }

    /// Reconstructs the decoded [`BookSeed`] for this book, if present.
    pub(crate) fn decode_seed(&self) -> Option<BookSeed> {
        let seed = self.seed.as_ref()?;
        Some(build_book_seed(
            self.header,
            self.price_map(),
            seed.continues_snapshot,
            &seed.bids,
            &seed.asks,
        ))
    }
}

#[cfg(feature = "arrow")]
#[derive(Clone, Copy)]
pub(crate) enum MultiNumericKind {
    Float64,
    Ticks,
}

#[cfg(feature = "arrow")]
pub(crate) enum MultiPriceBuf {
    Float64(Vec<f64>),
    Ticks(Vec<i64>),
}

#[cfg(feature = "arrow")]
pub(crate) enum MultiNumericBuf {
    Float64(Vec<f64>),
    Ticks(Vec<u64>),
}

#[cfg(feature = "arrow")]
pub(crate) struct DecodedMultiBody {
    pub(crate) ts: Vec<i64>,
    pub(crate) cts: Vec<i64>,
    pub(crate) u: Vec<i64>,
    pub(crate) seq: Vec<i64>,
    pub(crate) is_snapshot: Vec<bool>,
    pub(crate) is_bid: Vec<bool>,
    pub(crate) row_book_ids: Vec<u32>,
    pub(crate) prices: MultiPriceBuf,
    pub(crate) qtys: MultiNumericBuf,
}

#[cfg(feature = "arrow")]
pub(crate) fn encode_book_order(ids: &[u32]) -> Result<Vec<u8>> {
    if ids.is_empty() {
        return Err(Error::invalid_input("empty frame book order"));
    }
    // Candidate 0: run-length encoded (run_count, [(book_id, run_len)...]).
    let mut rle = Vec::with_capacity(64);
    rle.push(0);
    let mut runs = Vec::new();
    let mut cur = ids[0];
    let mut run_len = 1u64;
    for &id in &ids[1..] {
        if id == cur {
            run_len += 1;
        } else {
            runs.push((cur, run_len));
            cur = id;
            run_len = 1;
        }
    }
    runs.push((cur, run_len));
    write_varint(&mut rle, runs.len() as u64);
    for (bid, len) in runs {
        write_varint(&mut rle, u64::from(bid));
        write_varint(&mut rle, len);
    }

    // Candidate 1: raw varint per frame.
    let mut raw = Vec::with_capacity(ids.len() + 1);
    raw.push(1);
    for &id in ids {
        write_varint(&mut raw, u64::from(id));
    }

    let mut best = if rle.len() <= raw.len() { rle } else { raw };

    // Candidate 2: Pcodec u32 stream (only worthwhile when > 16 frames and smaller).
    if ids.len() >= 16 {
        let pco_bytes = pco::standalone::simple_compress(ids, &pco::ChunkConfig::default())?;
        if 1 + pco_bytes.len() < best.len() {
            let mut out = Vec::with_capacity(1 + pco_bytes.len());
            out.push(2);
            out.extend_from_slice(&pco_bytes);
            best = out;
        }
    }
    Ok(best)
}

#[cfg(feature = "arrow")]
pub(crate) fn decode_book_order(
    mut bytes: &[u8],
    expected_len: usize,
    num_books: usize,
) -> Result<Vec<u32>> {
    if expected_len == 0 || num_books < 2 {
        return Err(Error::corrupt("invalid multi-book frame order metadata"));
    }
    let tag = take::<1>(&mut bytes)?[0];
    match tag {
        0 => {
            let run_count = usize::try_from(read_varint(&mut bytes)?)
                .map_err(|_| Error::corrupt("RLE run count overflow"))?;
            if run_count == 0 || run_count > expected_len {
                return Err(Error::corrupt("invalid multi-book RLE run count"));
            }
            if bytes.len() < run_count.saturating_mul(2) {
                return Err(Error::corrupt("truncated RLE book order"));
            }
            // Validate all runs before allocating `expected_len * 4` bytes so a tiny
            // malformed stream cannot trigger a large pre-allocation.
            let mut cursor = bytes;
            let mut total_len = 0usize;
            for _ in 0..run_count {
                let bid = usize::try_from(read_varint(&mut cursor)?)
                    .map_err(|_| Error::corrupt("book id overflow"))?;
                let run_len = usize::try_from(read_varint(&mut cursor)?)
                    .map_err(|_| Error::corrupt("RLE run length overflow"))?;
                if bid >= num_books
                    || run_len == 0
                    || total_len
                        .checked_add(run_len)
                        .is_none_or(|n| n > expected_len)
                {
                    return Err(Error::corrupt("invalid multi-book RLE run"));
                }
                total_len += run_len;
            }
            if total_len != expected_len || !cursor.is_empty() {
                return Err(Error::corrupt("multi-book RLE length mismatch"));
            }
            let mut out = Vec::with_capacity(expected_len);
            for _ in 0..run_count {
                let bid = read_varint(&mut bytes)? as u32;
                let run_len = read_varint(&mut bytes)? as usize;
                out.resize(out.len() + run_len, bid);
            }
            Ok(out)
        }
        1 => {
            if bytes.len() < expected_len {
                return Err(Error::corrupt("truncated raw book order"));
            }
            let mut out = Vec::with_capacity(expected_len);
            for _ in 0..expected_len {
                let bid = usize::try_from(read_varint(&mut bytes)?)
                    .map_err(|_| Error::corrupt("book id overflow"))?;
                if bid >= num_books {
                    return Err(Error::corrupt("multi-book id out of range"));
                }
                out.push(bid as u32);
            }
            if !bytes.is_empty() {
                return Err(Error::corrupt("trailing bytes in multi-book order stream"));
            }
            Ok(out)
        }
        2 => {
            let out = table::<u32>(bytes, expected_len)?;
            if out.len() != expected_len || out.iter().any(|&id| id as usize >= num_books) {
                return Err(Error::corrupt("invalid Pcodec multi-book order stream"));
            }
            Ok(out)
        }
        _ => Err(Error::corrupt("invalid multi-book order encoding tag")),
    }
}

#[cfg(feature = "arrow")]
pub(crate) fn build_multi_book_input(
    frames: Vec<Frame>,
    price: PriceInput<'_>,
    qty: QtyInput<'_>,
    seed: Option<&BookSeedSlice<'_>>,
    scratch: &mut Scratch,
) -> Result<MultiBookInput> {
    scratch.price_table.clear();
    scratch.price_ticks_buf.clear();
    scratch.seed_bids.clear();
    scratch.seed_asks.clear();

    let active_seed = match seed {
        Some(s) if validate_seed_slice(s)? => Some(s),
        _ => None,
    };

    let simd_level = Level::new();
    let min_p_scale = active_seed.map_or(0, |s| s.p_scale);
    let min_q_scale = active_seed.map_or(0, |s| s.q_scale);

    let p_scale = match price {
        PriceInput::Float64(ps) => {
            scale_price_decimals_into(simd_level, ps, min_p_scale, &mut scratch.price_ticks_buf)?
        }
        PriceInput::Ticks { scale, values } => {
            validate_price_ticks(scale, values)?;
            if let Some(s) = active_seed
                && s.p_scale != scale
            {
                return Err(Error::invalid_input(
                    "seed p_scale must match TicksBookSlice p_scale",
                ));
            }
            scale
        }
    };

    let (q_scale, quantities) = match qty {
        QtyInput::Float64(qs) => {
            let mut out = Vec::with_capacity(qs.len());
            let scale = scale_qty_decimals_into(simd_level, qs, min_q_scale, &mut out)?;
            (scale, out)
        }
        QtyInput::Ticks { scale, values } => {
            validate_qty_ticks(scale, values)?;
            if let Some(s) = active_seed
                && s.q_scale != scale
            {
                return Err(Error::invalid_input(
                    "seed q_scale must match TicksBookSlice q_scale",
                ));
            }
            (scale, values.to_vec())
        }
    };

    let aligned_seed_owned = if let Some(s) = active_seed {
        let p_shift = p_scale - s.p_scale;
        let q_shift = q_scale - s.q_scale;
        if p_shift != 0 || q_shift != 0 {
            let bids = upscale_seed_side(s.bids, p_shift, q_shift)?;
            let asks = upscale_seed_side(s.asks, p_shift, q_shift)?;
            Some((bids, asks))
        } else {
            None
        }
    } else {
        None
    };
    let (seed_bids_lvl, seed_asks_lvl): (&[BookSeedLevel], &[BookSeedLevel]) =
        match (&aligned_seed_owned, active_seed) {
            (Some((bids, asks)), _) => (bids.as_slice(), asks.as_slice()),
            (None, Some(s)) => (s.bids, s.asks),
            (None, None) => (&[], &[]),
        };

    let price_ticks_ref: &[i64] = match price {
        PriceInput::Float64(_) => &scratch.price_ticks_buf,
        PriceInput::Ticks { values, .. } => values,
    };
    let (price_lo, price_step, price_span, _) = index_price_ticks_with_seed(
        price_ticks_ref,
        seed_bids_lvl,
        seed_asks_lvl,
        &mut scratch.prices,
        &mut scratch.price_table,
        &mut scratch.seed_bids,
        &mut scratch.seed_asks,
    )?;

    let prices = std::mem::take(&mut scratch.prices);
    let price_table = std::mem::take(&mut scratch.price_table);
    let multi_seed = active_seed.map(|s| MultiBookSeed {
        continues_snapshot: s.continues_snapshot,
        bids: std::mem::take(&mut scratch.seed_bids),
        asks: std::mem::take(&mut scratch.seed_asks),
    });

    Ok(MultiBookInput {
        frames,
        p_scale,
        q_scale,
        price_lo,
        price_step,
        price_span,
        price_table,
        prices,
        quantities,
        seed: multi_seed,
    })
}

#[cfg(feature = "arrow")]
pub(crate) fn parse_multi_body_meta(
    total_rows: usize,
    num_books: usize,
    body: BlockBody<'_>,
    mut aux_budget: usize,
) -> Result<(Vec<u32>, Vec<ParsedMultiBook>, BlockBody<'_>)> {
    let mut data = body.bytes;
    if num_books < 2 || num_books > total_rows {
        return Err(Error::corrupt("invalid multi-book count"));
    }
    let total_frames = u32::from_le_bytes(take(&mut data)?) as usize;
    if total_frames < num_books || total_frames > total_rows {
        return Err(Error::corrupt("invalid multi-book frame count"));
    }
    let meta_budget = total_frames
        .checked_mul(std::mem::size_of::<Frame>() + 4)
        .ok_or(Error::LimitExceeded(
            "decoded multi-book frame metadata exceeds max_bytes budget",
        ))?;
    take_aux_bytes(Some(&mut aux_budget), meta_budget)?;
    let order_len = u32::from_le_bytes(take(&mut data)?) as usize;
    let (order_bytes, mut cursor) = data
        .split_at_checked(order_len)
        .ok_or_else(|| Error::corrupt("truncated multi-book frame order section"))?;
    let frame_book_ids = decode_book_order(order_bytes, total_frames, num_books)?;

    let mut frame_counts = vec![0usize; num_books];
    for &bid in &frame_book_ids {
        frame_counts[bid as usize] += 1;
    }
    if frame_counts.contains(&0) {
        return Err(Error::corrupt("multi-book part contains an unused book"));
    }

    let mut books = Vec::with_capacity(num_books);
    let mut row_sum = 0usize;
    for &expected_frames in &frame_counts {
        let book_rows = u32::from_le_bytes(take(&mut cursor)?) as usize;
        if book_rows == 0
            || row_sum
                .checked_add(book_rows)
                .is_none_or(|n| n > total_rows)
        {
            return Err(Error::corrupt("invalid per-book row count"));
        }
        row_sum += book_rows;
        let parsed = parse_body_meta_with_limits(
            book_rows,
            BlockBody {
                bytes: cursor,
                ..body
            },
            MAX_SEED_LEVELS,
            Some(expected_frames),
            None,
        )?;
        if parsed.frames.len() != expected_frames {
            return Err(Error::corrupt(
                "per-book frame count mismatches multi-book frame order",
            ));
        }
        let diff_state = if let Some(diff_bytes) = parsed.diff_bytes {
            let diff_budget = parsed
                .frames
                .len()
                .checked_mul(16)
                .ok_or(Error::LimitExceeded(
                    "decoded snapshot diff counts exceed max_bytes budget",
                ))?;
            take_aux_bytes(Some(&mut aux_budget), diff_budget)?;
            Some(meta::unpack_diff_counts(
                diff_bytes,
                parsed.frames.len(),
                book_rows,
            )?)
        } else {
            None
        };
        let seed = if let Some(seed_bytes) = parsed.seed_bytes {
            let mut bids = Vec::new();
            let mut asks = Vec::new();
            let continues_snapshot = decode_seed_slots_into(
                seed_bytes,
                parsed.header.price_span,
                MAX_SEED_LEVELS,
                Some(&mut aux_budget),
                &mut bids,
                &mut asks,
            )?;
            if parsed.header.has_price_table
                && parsed.header.price_span
                    > book_rows
                        .saturating_add(bids.len())
                        .saturating_add(asks.len())
            {
                return Err(Error::corrupt(
                    "price table span exceeds book row and seed level count",
                ));
            }
            Some(MultiBookSeed {
                continues_snapshot,
                bids,
                asks,
            })
        } else {
            None
        };
        let mut price_table = Vec::new();
        if let Some(ptable_bytes) = parsed.ptable_bytes {
            decode_price_table_into(
                ptable_bytes,
                parsed.header.price_lo,
                parsed.header.price_span,
                Some(&mut aux_budget),
                &mut price_table,
            )?;
        }
        books.push(ParsedMultiBook {
            header: parsed.header,
            frames: parsed.frames,
            price_table,
            diff_state,
            seed,
        });
        cursor = parsed.rest;
    }
    if row_sum != total_rows {
        return Err(Error::corrupt(
            "sum of per-book rows mismatches part row count",
        ));
    }
    Ok((
        frame_book_ids,
        books,
        BlockBody {
            bytes: cursor,
            ..body
        },
    ))
}

#[cfg(feature = "arrow")]
pub(crate) fn validate_multi_body_meta(
    total_rows: usize,
    num_books: usize,
    data: BlockBody<'_>,
    aux_budget: usize,
) -> Result<(Vec<u32>, Vec<ParsedMultiBook>)> {
    let (frame_book_ids, books, body) =
        parse_multi_body_meta(total_rows, num_books, data, aux_budget)?;
    validate_body_envelope_tail(body.bytes)?;
    Ok((frame_book_ids, books))
}

#[cfg(feature = "arrow")]
impl Scratch {
    /// Encodes a multi-book L2 body (per-book price grids, optional price tables
    /// and resting book seeds, frame metadata, and automatic snapshot-diff
    /// sharing one dictionary and clustered rANS model).
    pub(crate) fn pack_multi_body(
        &mut self,
        frame_book_ids: &[u32],
        books: &[MultiBookInput],
        mode: EncodeMode,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        self.price_table.clear();
        self.price_ticks_buf.clear();
        self.seed_bids.clear();
        self.seed_asks.clear();

        let total_frames = u32::try_from(frame_book_ids.len())
            .map_err(|_| Error::LimitExceeded("multi-book frame count exceeds u32"))?;
        let order_bytes = encode_book_order(frame_book_ids)?;
        let order_len = u32::try_from(order_bytes.len())
            .map_err(|_| Error::LimitExceeded("multi-book order exceeds u32 length"))?;
        out.extend_from_slice(&total_frames.to_le_bytes());
        out.extend_from_slice(&order_len.to_le_bytes());
        out.extend_from_slice(&order_bytes);

        let mut snap_diffs: Vec<Option<levels::SnapshotDiff>> = Vec::with_capacity(books.len());
        let mut total_eff_rows = 0usize;

        for book in books {
            let book_rows = u32::try_from(book.prices.len())
                .map_err(|_| Error::LimitExceeded("book row count exceeds u32"))?;
            let timing = meta::pack(&book.frames, mode)?;
            let active_seed = book.seed.as_ref().filter(|s| !s.is_empty());
            let has_price_table = !book.price_table.is_empty();
            let snap_diff = if active_seed.is_some() {
                None
            } else {
                levels::try_build_snapshot_diff(
                    &book.frames,
                    &book.prices,
                    &book.quantities,
                    book.price_span,
                )
            };
            let mut body_flags = 0u8;
            if snap_diff.is_some() {
                body_flags |= BODY_FLAG_SNAPSHOT_DIFF;
            }
            if active_seed.is_some() {
                body_flags |= BODY_FLAG_BOOK_SEED;
            }
            if has_price_table {
                body_flags |= BODY_FLAG_PRICE_TABLE;
            }
            out.extend_from_slice(&book_rows.to_le_bytes());
            out.extend_from_slice(&[body_flags, book.p_scale, book.q_scale]);
            out.extend_from_slice(&book.price_lo.to_le_bytes());
            out.extend_from_slice(&book.price_step.to_le_bytes());
            out.extend_from_slice(&(book.price_span as u32).to_le_bytes());
            if has_price_table {
                let ptable_bytes = encode_price_table_bytes(&book.price_table)?;
                let ptable_len = u32::try_from(ptable_bytes.len())
                    .map_err(|_| Error::LimitExceeded("price table section exceeds u32 length"))?;
                out.extend_from_slice(&ptable_len.to_le_bytes());
                out.extend_from_slice(&ptable_bytes);
            }
            let timing_len = u32::try_from(timing.len())
                .map_err(|_| Error::LimitExceeded("metadata section exceeds u32 length"))?;
            out.extend_from_slice(&timing_len.to_le_bytes());
            out.extend_from_slice(&timing);

            if let Some(ref diff) = snap_diff {
                let diff_bytes = meta::pack_diff_counts(&diff.diff_frames)?;
                let diff_len = u32::try_from(diff_bytes.len())
                    .map_err(|_| Error::LimitExceeded("snapshot diff counts exceed u32 length"))?;
                out.extend_from_slice(&diff_len.to_le_bytes());
                out.extend_from_slice(&diff_bytes);
                total_eff_rows += diff.diff_prices.len();
            } else {
                if let Some(seed) = active_seed {
                    let seed_bytes =
                        encode_seed_bytes(seed.continues_snapshot, &seed.bids, &seed.asks)?;
                    let seed_len = u32::try_from(seed_bytes.len()).map_err(|_| {
                        Error::LimitExceeded("book seed section exceeds u32 length")
                    })?;
                    out.extend_from_slice(&seed_len.to_le_bytes());
                    out.extend_from_slice(&seed_bytes);
                }
                total_eff_rows += book.prices.len();
            }
            snap_diffs.push(snap_diff);
        }

        let mut max_seen = 0usize;
        for (book, diff_opt) in books.iter().zip(&snap_diffs) {
            if let Some(diff) = diff_opt {
                levels::Dictionary::accumulate(
                    &mut self.levels,
                    &mut max_seen,
                    &diff.diff_frames,
                    &diff.diff_prices,
                    &diff.diff_quantities,
                    book.price_span,
                    None,
                );
            } else {
                let seed_slots = book
                    .seed
                    .as_ref()
                    .filter(|s| !s.is_empty())
                    .map(MultiBookSeed::as_slots);
                levels::Dictionary::accumulate(
                    &mut self.levels,
                    &mut max_seen,
                    &book.frames,
                    &book.prices,
                    &book.quantities,
                    book.price_span,
                    seed_slots,
                );
            }
        }
        let dict = levels::Dictionary::finish(&mut self.levels, max_seen);
        let vocabulary = encode_compact_u32(&dict.symbols)?;
        let vocab_len = u32::try_from(vocabulary.len())
            .map_err(|_| Error::LimitExceeded("vocabulary section exceeds u32 length"))?;
        out.extend_from_slice(&vocab_len.to_le_bytes());
        out.extend_from_slice(&vocabulary);

        let enc_buf = self
            .encode_model
            .get_or_insert_with(|| Box::new(model::EncodeBuffers::new()));
        let mut sink = levels::NoopSink;
        match mode {
            EncodeMode::Optimal => {
                let mut training = enc_buf.trainer();
                for (book, diff_opt) in books.iter().zip(&snap_diffs) {
                    if let Some(diff) = diff_opt {
                        levels::transfer_snapshot_diff(
                            &mut training,
                            &mut self.levels,
                            &book.frames,
                            &diff.diff_counts,
                            diff.diff_prices.len(),
                            &diff.diff_prices,
                            &diff.diff_quantities,
                            book.price_span,
                            &dict,
                            &mut sink,
                        )?;
                    } else {
                        let seed_slots = book
                            .seed
                            .as_ref()
                            .filter(|s| !s.is_empty())
                            .map(MultiBookSeed::as_slots);
                        levels::transfer(
                            &mut training,
                            &mut self.levels,
                            &book.frames,
                            book.prices.len(),
                            &book.prices,
                            &book.quantities,
                            book.price_span,
                            &dict,
                            seed_slots,
                            &mut sink,
                        )?;
                    }
                }
                let mut writer = training.into_writer(total_eff_rows);
                for (book, diff_opt) in books.iter().zip(&snap_diffs) {
                    if let Some(diff) = diff_opt {
                        levels::transfer_snapshot_diff(
                            &mut writer,
                            &mut self.levels,
                            &book.frames,
                            &diff.diff_counts,
                            diff.diff_prices.len(),
                            &diff.diff_prices,
                            &diff.diff_quantities,
                            book.price_span,
                            &dict,
                            &mut sink,
                        )?;
                    } else {
                        let seed_slots = book
                            .seed
                            .as_ref()
                            .filter(|s| !s.is_empty())
                            .map(MultiBookSeed::as_slots);
                        levels::transfer(
                            &mut writer,
                            &mut self.levels,
                            &book.frames,
                            book.prices.len(),
                            &book.prices,
                            &book.quantities,
                            book.price_span,
                            &dict,
                            seed_slots,
                            &mut sink,
                        )?;
                    }
                }
                writer.finish(out)
            }
            EncodeMode::Fast => {
                let mut writer = enc_buf.fast_writer(total_eff_rows);
                for (book, diff_opt) in books.iter().zip(&snap_diffs) {
                    if let Some(diff) = diff_opt {
                        levels::transfer_snapshot_diff(
                            &mut writer,
                            &mut self.levels,
                            &book.frames,
                            &diff.diff_counts,
                            diff.diff_prices.len(),
                            &diff.diff_prices,
                            &diff.diff_quantities,
                            book.price_span,
                            &dict,
                            &mut sink,
                        )?;
                    } else {
                        let seed_slots = book
                            .seed
                            .as_ref()
                            .filter(|s| !s.is_empty())
                            .map(MultiBookSeed::as_slots);
                        levels::transfer(
                            &mut writer,
                            &mut self.levels,
                            &book.frames,
                            book.prices.len(),
                            &book.prices,
                            &book.quantities,
                            book.price_span,
                            &dict,
                            seed_slots,
                            &mut sink,
                        )?;
                    }
                }
                writer.finish(out)
            }
        }
    }

    /// Decodes a multi-book L2 body (optionally emitting only books selected by
    /// `book_mask`) while restoring exact original frame/row order.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn unpack_multi_body(
        &mut self,
        frame_book_ids: &[u32],
        books: &[ParsedMultiBook],
        body: BlockBody<'_>,
        book_mask: Option<&[bool]>,
        price_kind: MultiNumericKind,
        qty_kind: MultiNumericKind,
    ) -> Result<DecodedMultiBody> {
        self.price_table.clear();
        self.seed_bids.clear();
        self.seed_asks.clear();

        let mut rest = body.bytes;
        let vocab_len = u32::from_le_bytes(take(&mut rest)?) as usize;
        let (symbols, model_bytes) = rest
            .split_at_checked(vocab_len)
            .ok_or_else(|| Error::corrupt("truncated multi-book dictionary section"))?;
        let dict_budget = books.iter().fold(0usize, |acc, b| {
            acc.saturating_add(b.diff_state.as_ref().map_or(b.header.rows, |&(_, dr)| dr))
        });
        let dict = levels::Dictionary::decode(symbols, dict_budget)?;

        let num_books = books.len();
        let is_selected = |b: usize| book_mask.is_none_or(|m| m[b]);
        let out_rows: usize = books
            .iter()
            .enumerate()
            .filter(|&(b, _)| is_selected(b))
            .map(|(_, bk)| bk.header.rows)
            .sum();

        let mut ts = vec![0i64; out_rows];
        let mut cts = vec![0i64; out_rows];
        let mut update_ids = vec![0i64; out_rows];
        let mut seq = vec![0i64; out_rows];
        let mut is_snapshot = vec![false; out_rows];
        let mut is_bid = vec![false; out_rows];
        let mut row_book_ids = vec![0u32; out_rows];

        let mut frame_cursors = vec![0usize; num_books];
        let mut frame_dst: Vec<Vec<usize>> = (0..num_books)
            .map(|b| {
                if is_selected(b) {
                    Vec::with_capacity(books[b].frames.len())
                } else {
                    Vec::new()
                }
            })
            .collect();

        let mut pos = 0usize;
        for &bid in frame_book_ids {
            let b = bid as usize;
            let k = frame_cursors[b];
            frame_cursors[b] = k + 1;
            if !is_selected(b) {
                continue;
            }
            let frame = books[b].frames[k];
            let bids = frame.bids as usize;
            let count = bids + frame.asks as usize;
            let end = pos + count;
            frame_dst[b].push(pos);
            ts[pos..end].fill(frame.ts as i64);
            cts[pos..end].fill(frame.cts as i64);
            update_ids[pos..end].fill(frame.u as i64);
            seq[pos..end].fill(frame.seq as i64);
            if frame.snap != 0 {
                is_snapshot[pos..end].fill(true);
            }
            if bids > 0 {
                is_bid[pos..pos + bids].fill(true);
            }
            row_book_ids[pos..end].fill(bid);
            pos = end;
        }
        debug_assert_eq!(pos, out_rows);

        let mut out_prices = match price_kind {
            MultiNumericKind::Float64 => MultiPriceBuf::Float64(vec![0.0; out_rows]),
            MultiNumericKind::Ticks => MultiPriceBuf::Ticks(vec![0; out_rows]),
        };
        let mut out_qtys = match qty_kind {
            MultiNumericKind::Float64 => MultiNumericBuf::Float64(vec![0.0; out_rows]),
            MultiNumericKind::Ticks => MultiNumericBuf::Ticks(vec![0; out_rows]),
        };

        let dec_buf = self
            .decode_model
            .get_or_insert_with(|| Box::new(model::DecodeBuffers::new()));
        let mut reader = model::Reader::new_with(dec_buf, model_bytes, body.version)?;

        for (b, book) in books.iter().enumerate() {
            if !is_selected(b) {
                let mut sink = levels::NoopSink;
                if let Some((ref diff_counts, diff_rows)) = book.diff_state {
                    levels::transfer_snapshot_diff(
                        &mut reader,
                        &mut self.levels,
                        &book.frames,
                        diff_counts,
                        diff_rows,
                        &[],
                        &[],
                        book.header.price_span,
                        &dict,
                        &mut sink,
                    )?;
                } else {
                    levels::transfer(
                        &mut reader,
                        &mut self.levels,
                        &book.frames,
                        book.header.rows,
                        &[],
                        &[],
                        book.header.price_span,
                        &dict,
                        book.seed_slots(),
                        &mut sink,
                    )?;
                }
                continue;
            }

            let book_rows = book.header.rows;
            self.prices.resize(book_rows, 0);
            self.quantities.resize(book_rows, 0);
            let mut sink = levels::SliceSink {
                ps: &mut self.prices,
                qs: &mut self.quantities,
            };
            if let Some((ref diff_counts, diff_rows)) = book.diff_state {
                levels::transfer_snapshot_diff(
                    &mut reader,
                    &mut self.levels,
                    &book.frames,
                    diff_counts,
                    diff_rows,
                    &[],
                    &[],
                    book.header.price_span,
                    &dict,
                    &mut sink,
                )?;
            } else {
                levels::transfer(
                    &mut reader,
                    &mut self.levels,
                    &book.frames,
                    book_rows,
                    &[],
                    &[],
                    book.header.price_span,
                    &dict,
                    book.seed_slots(),
                    &mut sink,
                )?;
            }

            let price_map = book.price_map();
            match &mut out_prices {
                MultiPriceBuf::Float64(dst) => {
                    let book_f64 = decode_prices_f64_slice(&self.prices, book.header, price_map);
                    let mut src_off = 0usize;
                    for (frame, &dst_off) in book.frames.iter().zip(&frame_dst[b]) {
                        let count = frame.bids as usize + frame.asks as usize;
                        dst[dst_off..dst_off + count]
                            .copy_from_slice(&book_f64[src_off..src_off + count]);
                        src_off += count;
                    }
                }
                MultiPriceBuf::Ticks(dst) => {
                    let mut src_off = 0usize;
                    for (frame, &dst_off) in book.frames.iter().zip(&frame_dst[b]) {
                        let count = frame.bids as usize + frame.asks as usize;
                        for j in 0..count {
                            dst[dst_off + j] = price_map.resolve(self.prices[src_off + j] as usize);
                        }
                        src_off += count;
                    }
                }
            }

            match &mut out_qtys {
                MultiNumericBuf::Float64(dst) => {
                    let book_f64 = decode_qtys_f64_slice(&self.quantities, book.header);
                    let mut src_off = 0usize;
                    for (frame, &dst_off) in book.frames.iter().zip(&frame_dst[b]) {
                        let count = frame.bids as usize + frame.asks as usize;
                        dst[dst_off..dst_off + count]
                            .copy_from_slice(&book_f64[src_off..src_off + count]);
                        src_off += count;
                    }
                }
                MultiNumericBuf::Ticks(dst) => {
                    let mut src_off = 0usize;
                    for (frame, &dst_off) in book.frames.iter().zip(&frame_dst[b]) {
                        let count = frame.bids as usize + frame.asks as usize;
                        dst[dst_off..dst_off + count]
                            .copy_from_slice(&self.quantities[src_off..src_off + count]);
                        src_off += count;
                    }
                }
            }
        }
        reader.finish()?;

        Ok(DecodedMultiBody {
            ts,
            cts,
            u: update_ids,
            seq,
            is_snapshot,
            is_bid,
            row_book_ids,
            prices: out_prices,
            qtys: out_qtys,
        })
    }

    /// Streams decoded [`BookEvent`]s from a multi-book part in exact original
    /// row order, optionally filtered by book selection and `[min_ts, max_ts]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn unpack_multi_events(
        &mut self,
        frame_book_ids: &[u32],
        books: &[ParsedMultiBook],
        body: BlockBody<'_>,
        book_mask: Option<&[bool]>,
        min_ts: Option<i64>,
        max_ts: Option<i64>,
        consume: &mut dyn FnMut(BookEvent) -> Result<()>,
    ) -> Result<()> {
        self.price_table.clear();
        self.seed_bids.clear();
        self.seed_asks.clear();

        let mut rest = body.bytes;
        let vocab_len = u32::from_le_bytes(take(&mut rest)?) as usize;
        let (symbols, model_bytes) = rest
            .split_at_checked(vocab_len)
            .ok_or_else(|| Error::corrupt("truncated multi-book dictionary section"))?;
        let dict_budget = books.iter().fold(0usize, |acc, b| {
            acc.saturating_add(b.diff_state.as_ref().map_or(b.header.rows, |&(_, dr)| dr))
        });
        let dict = levels::Dictionary::decode(symbols, dict_budget)?;

        let num_books = books.len();
        let is_selected = |b: usize| book_mask.is_none_or(|m| m[b]);
        let selected_books = (0..num_books).filter(|&b| is_selected(b)).count();
        let is_grouped = selected_books <= 1 || {
            let mut prev = 0u32;
            let mut ok = true;
            for &bid in frame_book_ids {
                if !is_selected(bid as usize) {
                    continue;
                }
                if bid < prev {
                    ok = false;
                    break;
                }
                prev = bid;
            }
            ok
        };

        let dec_buf = self
            .decode_model
            .get_or_insert_with(|| Box::new(model::DecodeBuffers::new()));
        let mut reader = model::Reader::new_with(dec_buf, model_bytes, body.version)?;

        if is_grouped {
            for (b, book) in books.iter().enumerate() {
                if !is_selected(b) {
                    let mut sink = levels::NoopSink;
                    if let Some((ref diff_counts, diff_rows)) = book.diff_state {
                        levels::transfer_snapshot_diff(
                            &mut reader,
                            &mut self.levels,
                            &book.frames,
                            diff_counts,
                            diff_rows,
                            &[],
                            &[],
                            book.header.price_span,
                            &dict,
                            &mut sink,
                        )?;
                    } else {
                        levels::transfer(
                            &mut reader,
                            &mut self.levels,
                            &book.frames,
                            book.header.rows,
                            &[],
                            &[],
                            book.header.price_span,
                            &dict,
                            book.seed_slots(),
                            &mut sink,
                        )?;
                    }
                    continue;
                }
                let price_map = book.price_map();
                if min_ts.is_none() && max_ts.is_none() {
                    let mut sink = EventSink {
                        header: book.header,
                        price_map,
                        consume: &mut *consume,
                    };
                    if let Some((ref diff_counts, diff_rows)) = book.diff_state {
                        levels::transfer_snapshot_diff(
                            &mut reader,
                            &mut self.levels,
                            &book.frames,
                            diff_counts,
                            diff_rows,
                            &[],
                            &[],
                            book.header.price_span,
                            &dict,
                            &mut sink,
                        )?;
                    } else {
                        levels::transfer(
                            &mut reader,
                            &mut self.levels,
                            &book.frames,
                            book.header.rows,
                            &[],
                            &[],
                            book.header.price_span,
                            &dict,
                            book.seed_slots(),
                            &mut sink,
                        )?;
                    }
                } else {
                    let mut sink = RangeEventSink {
                        header: book.header,
                        price_map,
                        lo: min_ts.unwrap_or(i64::MIN),
                        hi: max_ts.unwrap_or(i64::MAX),
                        consume: &mut *consume,
                    };
                    if let Some((ref diff_counts, diff_rows)) = book.diff_state {
                        levels::transfer_snapshot_diff(
                            &mut reader,
                            &mut self.levels,
                            &book.frames,
                            diff_counts,
                            diff_rows,
                            &[],
                            &[],
                            book.header.price_span,
                            &dict,
                            &mut sink,
                        )?;
                    } else {
                        levels::transfer(
                            &mut reader,
                            &mut self.levels,
                            &book.frames,
                            book.header.rows,
                            &[],
                            &[],
                            book.header.price_span,
                            &dict,
                            book.seed_slots(),
                            &mut sink,
                        )?;
                    }
                }
            }
            return reader.finish();
        }

        // Interleaved multi-book stream: decode each book into compact per-row
        // scatter slots matching exact original frame order, then emit in order.
        let lo = min_ts.unwrap_or(i64::MIN);
        let hi = max_ts.unwrap_or(i64::MAX);
        let mut frame_cursors = vec![0usize; num_books];
        let mut frame_dst: Vec<Vec<Option<usize>>> = (0..num_books)
            .map(|b| {
                if is_selected(b) {
                    Vec::with_capacity(books[b].frames.len())
                } else {
                    Vec::new()
                }
            })
            .collect();
        let mut out_rows = 0usize;
        for &bid in frame_book_ids {
            let b = bid as usize;
            let k = frame_cursors[b];
            frame_cursors[b] = k + 1;
            if !is_selected(b) {
                continue;
            }
            let frame = books[b].frames[k];
            let ts = frame.ts as i64;
            if ts >= lo && ts <= hi {
                let count = frame.bids as usize + frame.asks as usize;
                frame_dst[b].push(Some(out_rows));
                out_rows += count;
            } else {
                frame_dst[b].push(None);
            }
        }

        let placeholder = BookEvent {
            ts: 0,
            cts: 0,
            u: 0,
            seq: 0,
            is_snapshot: false,
            is_bid: false,
            p_scale: 0,
            q_scale: 0,
            price_ticks: 0,
            qty_lots: 0,
        };
        let mut events = vec![placeholder; out_rows];

        for (b, book) in books.iter().enumerate() {
            if !is_selected(b) {
                let mut sink = levels::NoopSink;
                if let Some((ref diff_counts, diff_rows)) = book.diff_state {
                    levels::transfer_snapshot_diff(
                        &mut reader,
                        &mut self.levels,
                        &book.frames,
                        diff_counts,
                        diff_rows,
                        &[],
                        &[],
                        book.header.price_span,
                        &dict,
                        &mut sink,
                    )?;
                } else {
                    levels::transfer(
                        &mut reader,
                        &mut self.levels,
                        &book.frames,
                        book.header.rows,
                        &[],
                        &[],
                        book.header.price_span,
                        &dict,
                        book.seed_slots(),
                        &mut sink,
                    )?;
                }
                continue;
            }

            let book_rows = book.header.rows;
            self.prices.resize(book_rows, 0);
            self.quantities.resize(book_rows, 0);
            let mut sink = levels::SliceSink {
                ps: &mut self.prices,
                qs: &mut self.quantities,
            };
            if let Some((ref diff_counts, diff_rows)) = book.diff_state {
                levels::transfer_snapshot_diff(
                    &mut reader,
                    &mut self.levels,
                    &book.frames,
                    diff_counts,
                    diff_rows,
                    &[],
                    &[],
                    book.header.price_span,
                    &dict,
                    &mut sink,
                )?;
            } else {
                levels::transfer(
                    &mut reader,
                    &mut self.levels,
                    &book.frames,
                    book_rows,
                    &[],
                    &[],
                    book.header.price_span,
                    &dict,
                    book.seed_slots(),
                    &mut sink,
                )?;
            }

            let price_map = book.price_map();
            let mut src_off = 0usize;
            for (frame, &dst_opt) in book.frames.iter().zip(&frame_dst[b]) {
                let bids = frame.bids as usize;
                let count = bids + frame.asks as usize;
                if let Some(dst_off) = dst_opt {
                    for j in 0..count {
                        events[dst_off + j] = BookEvent {
                            ts: frame.ts as i64,
                            cts: frame.cts as i64,
                            u: frame.u as i64,
                            seq: frame.seq as i64,
                            is_snapshot: frame.snap != 0,
                            is_bid: j < bids,
                            p_scale: book.header.p_scale,
                            q_scale: book.header.q_scale,
                            price_ticks: price_map.resolve(self.prices[src_off + j] as usize),
                            qty_lots: self.quantities[src_off + j],
                        };
                    }
                }
                src_off += count;
            }
        }
        reader.finish()?;

        for ev in events {
            consume(ev)?;
        }
        Ok(())
    }

    /// Verifies dictionary, rANS bitstreams, predictor transitions, EOF
    /// sentinels, and optional `Decimal128` precision limits across every book
    /// of a multi-book part without materializing Arrow output arrays.
    pub(crate) fn verify_multi_body(
        &mut self,
        books: &[ParsedMultiBook],
        body: BlockBody<'_>,
        price_limit: u64,
        qty_limit: u64,
    ) -> Result<()> {
        self.price_table.clear();
        self.seed_bids.clear();
        self.seed_asks.clear();

        let mut rest = body.bytes;
        let vocab_len = u32::from_le_bytes(take(&mut rest)?) as usize;
        let (symbols, model_bytes) = rest
            .split_at_checked(vocab_len)
            .ok_or_else(|| Error::corrupt("truncated multi-book dictionary section"))?;
        let dict_budget = books.iter().fold(0usize, |acc, b| {
            acc.saturating_add(b.diff_state.as_ref().map_or(b.header.rows, |&(_, dr)| dr))
        });
        let dict = levels::Dictionary::decode(symbols, dict_budget)?;

        let dec_buf = self
            .decode_model
            .get_or_insert_with(|| Box::new(model::DecodeBuffers::new()));
        let mut reader = model::Reader::new_with(dec_buf, model_bytes, body.version)?;

        let check_limits = price_limit < MAX_QTY || qty_limit < MAX_QTY;
        for book in books {
            if check_limits {
                let mut sink = DecimalCheckSink {
                    price_map: book.price_map(),
                    price_limit,
                    qty_limit,
                };
                if let Some((ref diff_counts, diff_rows)) = book.diff_state {
                    levels::transfer_snapshot_diff(
                        &mut reader,
                        &mut self.levels,
                        &book.frames,
                        diff_counts,
                        diff_rows,
                        &[],
                        &[],
                        book.header.price_span,
                        &dict,
                        &mut sink,
                    )?;
                } else {
                    levels::transfer(
                        &mut reader,
                        &mut self.levels,
                        &book.frames,
                        book.header.rows,
                        &[],
                        &[],
                        book.header.price_span,
                        &dict,
                        book.seed_slots(),
                        &mut sink,
                    )?;
                }
            } else {
                let mut sink = levels::NoopSink;
                if let Some((ref diff_counts, diff_rows)) = book.diff_state {
                    levels::transfer_snapshot_diff(
                        &mut reader,
                        &mut self.levels,
                        &book.frames,
                        diff_counts,
                        diff_rows,
                        &[],
                        &[],
                        book.header.price_span,
                        &dict,
                        &mut sink,
                    )?;
                } else {
                    levels::transfer(
                        &mut reader,
                        &mut self.levels,
                        &book.frames,
                        book.header.rows,
                        &[],
                        &[],
                        book.header.price_span,
                        &dict,
                        book.seed_slots(),
                        &mut sink,
                    )?;
                }
            }
        }
        reader.finish()
    }
}

#[cfg(feature = "arrow")]
pub(crate) struct DecimalCheckSink<'a> {
    pub(crate) price_map: PriceMap<'a>,
    pub(crate) price_limit: u64,
    pub(crate) qty_limit: u64,
}

#[cfg(feature = "arrow")]
impl levels::RowSink for DecimalCheckSink<'_> {
    #[inline]
    fn emit(
        &mut self,
        _pos: usize,
        _frame: &Frame,
        _is_bid: bool,
        price_idx: usize,
        qty_lots: u64,
        _best_bid_idx: Option<usize>,
        _best_ask_idx: Option<usize>,
    ) -> Result<()> {
        let tick = self.price_map.resolve(price_idx);
        if tick.unsigned_abs() >= self.price_limit {
            return Err(Error::corrupt("decoded price exceeds Decimal128 precision"));
        }
        if qty_lots >= self.qty_limit {
            return Err(Error::corrupt(
                "decoded quantity exceeds Decimal128 precision",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reused_scratch_starts_each_grid_empty() -> Result<()> {
        let mut encoder = Scratch::default();
        let mut decoder = Scratch::default();
        let ts = [111i64; 3];
        let cts = [120i64; 3];
        let is_bid = [true, false, true];
        let qty = [0.000_000_001, 12.5, 0.0];
        for price in [[17.0, 18.0, 12.0], [1.0; 3]] {
            let encoded = encode_book_with(
                &BookSlice {
                    ts: &ts,
                    cts: Some(&cts),
                    u: None,
                    seq: None,
                    is_snapshot: None,
                    is_bid: &is_bid,
                    price: &price,
                    qty: &qty,
                },
                &mut encoder,
            )?;
            let decoded = decode_book_with(&encoded, 16, &mut decoder)?;
            assert_eq!(decoded.price, price);
            assert_eq!(decoded.qty, qty);
            assert_eq!(decoded.is_bid, is_bid);
            assert_eq!(decoded.ts, ts);
            assert_eq!(decoded.cts, cts);
            assert!(decode_book_with(&encoded, 2, &mut decoder).is_err());
            assert!(decode_book_with(&encoded[..encoded.len() - 1], 16, &mut decoder).is_err());
        }
        Ok(())
    }

    #[test]
    fn rejects_negative_zero_nan_and_inf() {
        let ts = [1i64];
        let is_bid = [true];
        for bad in [-0.0, f64::NAN, f64::INFINITY, -1.0] {
            assert!(
                encode_book(&BookSlice {
                    ts: &ts,
                    cts: None,
                    u: None,
                    seq: None,
                    is_snapshot: None,
                    is_bid: &is_bid,
                    price: &[100.0],
                    qty: &[bad],
                })
                .is_err()
            );
        }
    }

    #[test]
    fn wide_sparse_grid_and_non_unit_steps_roundtrip_with_reused_scratch() -> Result<()> {
        let mut encoder = Scratch::default();
        let mut decoder = Scratch::default();

        // Exercise step = 1, 3 (odd), 6 (even*odd), 25 (decimal 0.25), and wide span = 200_001.
        let steps = [1.0, 3.0, 6.0, 0.25];
        for &tick in &steps {
            let mut ts = Vec::new();
            let mut is_bid = Vec::new();
            let mut price = Vec::new();
            let mut qty = Vec::new();
            let offsets = [0usize, 1, 63, 64, 513, 4097, 65_537, 199_999, 200_000];
            for frame_idx in 0..40usize {
                let t = 1_700_000_000_000 + frame_idx as i64 * 100;
                for &off in &offsets {
                    ts.push(t);
                    is_bid.push(true);
                    price.push(1000.0 + (off as f64) * tick);
                    qty.push(if frame_idx % 5 == 4 && off == 4097 {
                        0.0
                    } else {
                        ((frame_idx + off) % 7 + 1) as f64 * 0.5
                    });
                }
                for &off in &offsets {
                    ts.push(t);
                    is_bid.push(false);
                    price.push(1000.0 + ((200_000 - off) as f64) * tick);
                    qty.push(((frame_idx + off) % 5 + 1) as f64 * 1.25);
                }
            }
            let slice = BookSlice {
                ts: &ts,
                cts: None,
                u: None,
                seq: None,
                is_snapshot: None,
                is_bid: &is_bid,
                price: &price,
                qty: &qty,
            };
            let encoded_reused = encode_book_with(&slice, &mut encoder)?;
            let encoded_fresh = encode_book(&slice)?;
            assert_eq!(encoded_reused, encoded_fresh);

            let decoded = decode_book_with(&encoded_reused, ts.len(), &mut decoder)?;
            assert_eq!(decoded.price, price);
            assert_eq!(decoded.qty, qty);
            assert_eq!(decoded.is_bid, is_bid);
            assert_eq!(decoded.ts, ts);
        }

        // Transition from wide grid back to narrow grid on the same Scratch,
        // after an intentionally rejected call.
        let _ = encode_book_with(
            &BookSlice {
                ts: &[1],
                cts: None,
                u: None,
                seq: None,
                is_snapshot: None,
                is_bid: &[true],
                price: &[f64::NAN],
                qty: &[1.0],
            },
            &mut encoder,
        );
        let narrow = BookSlice {
            ts: &[1, 1, 2, 2],
            cts: None,
            u: None,
            seq: None,
            is_snapshot: None,
            is_bid: &[true, false, true, false],
            price: &[100.0, 100.5, 100.0, 101.0],
            qty: &[2.0, 3.0, 0.0, 4.0],
        };
        let a = encode_book_with(&narrow, &mut encoder)?;
        let b = encode_book(&narrow)?;
        assert_eq!(a, b);
        let decoded = decode_book_with(&a, 16, &mut decoder)?;
        assert_eq!(decoded.price, narrow.price);
        assert_eq!(decoded.qty, narrow.qty);
        Ok(())
    }

    #[test]
    fn compact_fixed_all_tags_and_fail_closed_checks() -> Result<()> {
        // 1. Tag 0x00 (constant), Tag 0x01 (raw LEB128), Tag 0x02 (Pcodec) for u32 and u64.
        let const_u32 = vec![7u32; 32];
        let raw_u32 = vec![0u32, 1, 2, 0, 3];
        let pco_u32: Vec<u32> = (0..128u32).map(|i| 100_000 + (i % 7) * 13).collect();

        let mut buf = Vec::new();
        write_compact_u32_fixed(&mut buf, &const_u32)?;
        assert_eq!(buf[0], 0);
        let mut cur = buf.as_slice();
        assert!(matches!(
            read_compact_u32_fixed_raw(&mut cur, const_u32.len())?,
            CompactFixed::Const(7)
        ));
        assert_eq!(cur, []);

        buf.clear();
        write_compact_u32_fixed(&mut buf, &raw_u32)?;
        assert_eq!(buf[0], 1);
        let mut cur = buf.as_slice();
        let CompactFixed::Values(got) = read_compact_u32_fixed_raw(&mut cur, raw_u32.len())? else {
            panic!("expected raw values");
        };
        assert_eq!(got, raw_u32);
        assert_eq!(cur, []);

        buf.clear();
        write_compact_u32_fixed(&mut buf, &pco_u32)?;
        assert_eq!(buf[0], 2);
        let mut cur = buf.as_slice();
        let CompactFixed::Values(got) = read_compact_u32_fixed_raw(&mut cur, pco_u32.len())? else {
            panic!("expected pco values");
        };
        assert_eq!(got, pco_u32);
        assert_eq!(cur, []);

        // Pcodec length mismatch (requesting expected_len = 129 for a 128-element Pcodec stream).
        let mut cur = buf.as_slice();
        assert!(matches!(
            read_compact_u32_fixed_raw(&mut cur, pco_u32.len() + 1),
            Err(Error::CorruptData(_))
        ));

        // Same 3 tags for u64.
        let const_u64 = vec![42u64; 32];
        let raw_u64 = vec![1u64, 5, 2, 9];
        let pco_u64: Vec<u64> = (0..128u64)
            .map(|i| 1_000_000_000 + (i % 9) * 1000)
            .collect();

        buf.clear();
        write_compact_u64_fixed(&mut buf, &const_u64)?;
        assert_eq!(buf[0], 0);
        let mut cur = buf.as_slice();
        assert!(matches!(
            read_compact_u64_fixed_raw(&mut cur, const_u64.len())?,
            CompactFixed::Const(42)
        ));
        assert_eq!(cur, []);

        buf.clear();
        write_compact_u64_fixed(&mut buf, &raw_u64)?;
        assert_eq!(buf[0], 1);
        let mut cur = buf.as_slice();
        let CompactFixed::Values(got) = read_compact_u64_fixed_raw(&mut cur, raw_u64.len())? else {
            panic!("expected raw values");
        };
        assert_eq!(got, raw_u64);
        assert_eq!(cur, []);

        buf.clear();
        write_compact_u64_fixed(&mut buf, &pco_u64)?;
        assert_eq!(buf[0], 2);
        let mut cur = buf.as_slice();
        let CompactFixed::Values(got) = read_compact_u64_fixed_raw(&mut cur, pco_u64.len())? else {
            panic!("expected pco values");
        };
        assert_eq!(got, pco_u64);
        assert_eq!(cur, []);

        let mut cur = buf.as_slice();
        assert!(matches!(
            read_compact_u64_fixed_raw(&mut cur, pco_u64.len() + 1),
            Err(Error::CorruptData(_))
        ));

        // Invalid tag > 2 and u32 overflow fail closed.
        let mut bad_tag = &[3u8, 0][..];
        assert!(matches!(
            read_compact_u32_fixed_raw(&mut bad_tag, 1),
            Err(Error::CorruptData(_))
        ));
        let mut bad_tag64 = &[3u8, 0][..];
        assert!(matches!(
            read_compact_u64_fixed_raw(&mut bad_tag64, 1),
            Err(Error::CorruptData(_))
        ));
        let mut u32_over = vec![0u8];
        write_varint(&mut u32_over, u64::from(u32::MAX) + 1);
        let mut cur = u32_over.as_slice();
        assert!(matches!(
            read_compact_u32_fixed_raw(&mut cur, 1),
            Err(Error::CorruptData(_))
        ));

        // Tag 0x00 overflow in price table must fail before allocating.
        let mut huge_gap = vec![0u8];
        write_varint(&mut huge_gap, 1_000_000_000_000_000);
        let mut ptable = Vec::new();
        assert!(matches!(
            decode_price_table_into(&huge_gap, 0, MAX_PRICE_SPAN, None, &mut ptable),
            Err(Error::CorruptData(_))
        ));
        assert_eq!(ptable.capacity(), 0);
        assert!(matches!(
            validate_price_table_bytes(&huge_gap, 0, MAX_PRICE_SPAN, None),
            Err(Error::CorruptData(_))
        ));

        // Tag 0x00 slot gap overflow in seed must fail before allocating.
        let mut bad_seed = vec![0u8]; // seed_flags = 0
        write_varint(&mut bad_seed, 1000); // bid_count
        write_varint(&mut bad_seed, 0); // ask_count
        write_varint(&mut bad_seed, 0); // first_slot
        bad_seed.push(0); // Tag 0x00 slot_gaps
        write_varint(&mut bad_seed, 5000); // huge constant gap => 999 * 5001 >= span
        bad_seed.push(0); // Tag 0x00 qtys
        write_varint(&mut bad_seed, 10);
        let mut sb = Vec::new();
        let mut sa = Vec::new();
        assert!(matches!(
            decode_seed_slots_into(&bad_seed, 2000, MAX_SEED_LEVELS, None, &mut sb, &mut sa),
            Err(Error::CorruptData(_))
        ));
        assert_eq!(sb.capacity(), 0);
        Ok(())
    }

    #[cfg(feature = "arrow")]
    #[test]
    fn multi_book_seeded_and_price_table_unselected_book_stays_synced() -> Result<()> {
        let mut enc_scratch = Scratch::default();
        let mut dec_scratch = Scratch::default();

        // Book 0: negative prices (PRICE_TABLE) + non-empty resting seed (BOOK_SEED).
        let b0_ticks = [-50i64, -40, -50, 100_000_000];
        let b0_qtys = [150u64, 200, 0, 50];
        let b0_seed_bids = [
            BookSeedLevel {
                price_ticks: -60,
                qty_lots: 300,
            },
            BookSeedLevel {
                price_ticks: -50,
                qty_lots: 100,
            },
        ];
        let b0_seed_asks = [BookSeedLevel {
            price_ticks: -40,
            qty_lots: 250,
        }];
        let mut b0_prices = Vec::new();
        let mut b0_table = Vec::new();
        let mut b0_sb = Vec::new();
        let mut b0_sa = Vec::new();
        let (b0_lo, b0_step, b0_span, b0_has_table) = index_price_ticks_with_seed(
            &b0_ticks,
            &b0_seed_bids,
            &b0_seed_asks,
            &mut b0_prices,
            &mut b0_table,
            &mut b0_sb,
            &mut b0_sa,
        )?;
        assert!(b0_has_table);
        let b0_frames = vec![
            Frame {
                ts: 100,
                cts: 100,
                u: 1,
                seq: 1,
                snap: 0,
                bids: 1,
                asks: 1,
            },
            Frame {
                ts: 200,
                cts: 200,
                u: 2,
                seq: 2,
                snap: 0,
                bids: 1,
                asks: 1,
            },
        ];

        // Book 1: affine grid + non-empty resting seed (BOOK_SEED).
        let b1_ticks = [1000i64, 1005, 1000, 1010];
        let b1_qtys = [120u64, 80, 120, 0];
        let b1_seed_bids = [BookSeedLevel {
            price_ticks: 1000,
            qty_lots: 100,
        }];
        let b1_seed_asks = [
            BookSeedLevel {
                price_ticks: 1005,
                qty_lots: 80,
            },
            BookSeedLevel {
                price_ticks: 1010,
                qty_lots: 40,
            },
        ];
        let mut b1_prices = Vec::new();
        let mut b1_table = Vec::new();
        let mut b1_sb = Vec::new();
        let mut b1_sa = Vec::new();
        let (b1_lo, b1_step, b1_span, b1_has_table) = index_price_ticks_with_seed(
            &b1_ticks,
            &b1_seed_bids,
            &b1_seed_asks,
            &mut b1_prices,
            &mut b1_table,
            &mut b1_sb,
            &mut b1_sa,
        )?;
        assert!(!b1_has_table);
        let b1_frames = vec![
            Frame {
                ts: 150,
                cts: 150,
                u: 10,
                seq: 10,
                snap: 0,
                bids: 1,
                asks: 1,
            },
            Frame {
                ts: 250,
                cts: 250,
                u: 11,
                seq: 11,
                snap: 0,
                bids: 1,
                asks: 1,
            },
        ];

        let frame_book_ids = vec![0u32, 1, 0, 1];
        let books = vec![
            MultiBookInput {
                frames: b0_frames,
                p_scale: 2,
                q_scale: 1,
                price_lo: b0_lo,
                price_step: b0_step,
                price_span: b0_span,
                price_table: b0_table,
                prices: b0_prices,
                quantities: b0_qtys.to_vec(),
                seed: Some(MultiBookSeed {
                    continues_snapshot: true,
                    bids: b0_sb,
                    asks: b0_sa,
                }),
            },
            MultiBookInput {
                frames: b1_frames,
                p_scale: 2,
                q_scale: 1,
                price_lo: b1_lo,
                price_step: b1_step,
                price_span: b1_span,
                price_table: b1_table,
                prices: b1_prices,
                quantities: b1_qtys.to_vec(),
                seed: Some(MultiBookSeed {
                    continues_snapshot: false,
                    bids: b1_sb,
                    asks: b1_sa,
                }),
            },
        ];

        for mode in [EncodeMode::Optimal, EncodeMode::Fast] {
            let mut body = Vec::new();
            enc_scratch.pack_multi_body(&frame_book_ids, &books, mode, &mut body)?;
            let version = match mode {
                EncodeMode::Optimal => CORE_VERSION,
                EncodeMode::Fast => 1,
            };
            let (fids, parsed_books, rest) = parse_multi_body_meta(
                8,
                2,
                BlockBody {
                    version,
                    bytes: &body,
                },
                1 << 20,
            )?;
            assert_eq!(fids, frame_book_ids);
            assert!(parsed_books[0].header.has_seed);
            assert!(parsed_books[0].header.has_price_table);
            assert!(parsed_books[1].header.has_seed);
            assert!(!parsed_books[1].header.has_price_table);
            dec_scratch.verify_multi_body(&parsed_books, rest, MAX_QTY, MAX_QTY)?;

            // Decode ONLY book 1 (book 0 is unselected -> must still seed before NoopSink!).
            let only_b1 = dec_scratch.unpack_multi_body(
                &fids,
                &parsed_books,
                rest,
                Some(&[false, true]),
                MultiNumericKind::Ticks,
                MultiNumericKind::Ticks,
            )?;
            let MultiPriceBuf::Ticks(got_p1) = only_b1.prices else {
                panic!("expected ticks");
            };
            let MultiNumericBuf::Ticks(got_q1) = only_b1.qtys else {
                panic!("expected ticks");
            };
            assert_eq!(got_p1, b1_ticks);
            assert_eq!(got_q1, b1_qtys);

            // Stream ONLY book 1 events (grouped unselected book 0) AND both interleaved books.
            let mut ev_b1 = Vec::new();
            dec_scratch.unpack_multi_events(
                &fids,
                &parsed_books,
                rest,
                Some(&[false, true]),
                None,
                None,
                &mut |ev| {
                    ev_b1.push((ev.price_ticks, ev.qty_lots));
                    Ok(())
                },
            )?;
            assert_eq!(ev_b1, b1_ticks.into_iter().zip(b1_qtys).collect::<Vec<_>>());

            let mut ev_all = Vec::new();
            dec_scratch.unpack_multi_events(
                &fids,
                &parsed_books,
                rest,
                None,
                None,
                None,
                &mut |ev| {
                    ev_all.push((ev.ts, ev.price_ticks, ev.qty_lots));
                    Ok(())
                },
            )?;
            assert_eq!(
                ev_all,
                vec![
                    (100, -50, 150),
                    (100, -40, 200),
                    (150, 1000, 120),
                    (150, 1005, 80),
                    (200, -50, 0),
                    (200, 100_000_000, 50),
                    (250, 1000, 120),
                    (250, 1010, 0),
                ]
            );
        }
        Ok(())
    }

    #[test]
    fn truncated_compact_u16_u32_and_book_order_reject_without_prealloc() {
        // 1. read_compact_u16 mode 1 claiming 100_000_000 items in 6 bytes.
        let mut bad_u16 = vec![1u8];
        write_varint(&mut bad_u16, 100_000_000);
        let mut slice = bad_u16.as_slice();
        assert!(matches!(
            read_compact_u16(&mut slice, 200_000_000),
            Err(Error::CorruptData(_))
        ));

        // 2. decode_compact_u32 mode 1 claiming 100_000_000 items in 6 bytes.
        let mut bad_u32 = vec![1u8];
        write_varint(&mut bad_u32, 100_000_000);
        assert!(matches!(
            decode_compact_u32(&bad_u32, 200_000_000),
            Err(Error::CorruptData(_))
        ));

        // 3. decode_book_order tag 1 (raw) and tag 0 (RLE) with tiny truncated payloads
        //    claiming expected_len = 100_000_000 (would OOM without pre-validation).
        #[cfg(feature = "arrow")]
        {
            // Tag 1 raw varints: only 2 payload bytes for expected_len = 100_000_000.
            let bad_raw = [1u8, 0, 1];
            assert!(matches!(
                decode_book_order(&bad_raw, 100_000_000, 2),
                Err(Error::CorruptData(_))
            ));

            // Tag 0 RLE: run_count = 50_000_000 in 6 bytes (bytes.len() < run_count * 2).
            let mut bad_rle_cnt = vec![0u8];
            write_varint(&mut bad_rle_cnt, 50_000_000);
            assert!(matches!(
                decode_book_order(&bad_rle_cnt, 100_000_000, 2),
                Err(Error::CorruptData(_))
            ));

            // Tag 0 RLE: run_count = 1, 3-byte stream whose single run is short (len 1 != 100_000_000)
            // or truncated mid-run — must reject before reserving 100_000_000 * 4 bytes!
            let bad_rle_short = [0u8, 1, 0, 1];
            assert!(matches!(
                decode_book_order(&bad_rle_short, 100_000_000, 2),
                Err(Error::CorruptData(_))
            ));
            let bad_rle_trunc = [0u8, 1, 0];
            assert!(matches!(
                decode_book_order(&bad_rle_trunc, 100_000_000, 2),
                Err(Error::CorruptData(_))
            ));
        }
    }
}
