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
/// Exclusive upper bound on scaled integer prices and quantities (`10^18`).
pub const MAX_TICKS: u64 = MAX_QTY;
/// Core payload flag indicating reversible top-N snapshot-diff encoding.
pub(crate) const BODY_FLAG_SNAPSHOT_DIFF: u8 = 1 << 0;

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
    pub price_lo: u64,
    /// Price tick step in scaled integer units (`>= 1`).
    pub price_step: u64,
    /// Number of tick slots in the price grid (`1..=MAX_PRICE_SPAN`).
    pub price_span: usize,
}

impl BookHeader {
    /// Converts a scaled integer price (`price_ticks`) to the bit-exact `f64` value.
    #[inline]
    #[must_use]
    pub fn price_f64(self, price_ticks: u64) -> f64 {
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
    /// Exact integer price in `10^-p_scale` units.
    pub price_ticks: u64,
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
/// current `LOBC` block; levels not seen in the block are not included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BookBbo {
    /// Highest active bid price in `10^-p_scale` integer ticks, or `None` if no bid is active.
    pub best_bid_ticks: Option<u64>,
    /// Lowest active ask price in `10^-p_scale` integer ticks, or `None` if no ask is active.
    pub best_ask_ticks: Option<u64>,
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
        i64::try_from(i128::from(ask) - i128::from(bid)).ok()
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
    pub price_lo: u64,
    /// Price tick step in scaled integer units (`>= 1`).
    pub price_step: u64,
    /// Number of tick slots in the price grid (`1..=MAX_PRICE_SPAN`).
    pub price_span: usize,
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
        }
    }
}

/// Borrowed columnar view of an ordered L2 book slice for [`encode_book`].
///
/// All supplied slices must have identical non-zero length. Prices and
/// quantities must be finite, non-negative, exclude `-0.0`, and admit an exact
/// base-10 decimal scale (`0..=18` decimal places) below `10^18`.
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
    /// Exact price values per row.
    pub price: &'a [f64],
    /// Exact quantity values per row (`0.0` removes a level).
    pub qty: &'a [f64],
}

/// Borrowed columnar view of an ordered L2 book slice using exact scaled integer
/// ticks and lots for [`encode_ticks`].
///
/// Avoids floating-point rounding and preserves full 18-digit exact integer
/// precision (`0..=MAX_SCALE` decimal places, values strictly below `MAX_TICKS`).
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
    /// Exact integer prices in `10^-p_scale` units (`< MAX_TICKS`).
    pub price_ticks: &'a [u64],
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
    /// Exact integer prices in `10^-p_scale` units.
    pub price_ticks: Vec<u64>,
    /// Exact integer quantities in `10^-q_scale` units (`0` removes a level).
    pub qty_lots: Vec<u64>,
}

/// Reusable working buffers for encoding and decoding lobz core payloads.
#[derive(Default)]
pub struct Scratch {
    prices: Vec<u32>,
    quantities: Vec<u64>,
    levels: levels::State,
    encode_model: Option<Box<model::EncodeBuffers>>,
    decode_model: Option<Box<model::DecodeBuffers>>,
}

pub(crate) enum NumericInput<'a> {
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
    pub(crate) price: NumericInput<'a>,
    pub(crate) qty: NumericInput<'a>,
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

fn scale_decimals_into(level: Level, items: &[f64], out: &mut Vec<u64>) -> Result<u8> {
    out.resize(items.len(), 0);
    (0u8..=MAX_SCALE)
        .find(|&places| {
            let factor = pow10_f64(places);
            dispatch!(level, simd => scale_and_validate_simd(simd, items, factor, out))
        })
        .ok_or_else(|| {
            Error::invalid_input(
                "prices/quantities must be finite, non-negative (no -0.0), and fit an exact 0..=18 decimal scale below 1e18",
            )
        })
}

fn validate_ticks(scale: u8, values: &[u64]) -> Result<()> {
    if scale > MAX_SCALE {
        return Err(Error::invalid_input(
            "decimal scale must be in 0..=18 (MAX_SCALE)",
        ));
    }
    if values.iter().any(|&v| v >= MAX_QTY) {
        return Err(Error::invalid_input(
            "integer price/quantity ticks must be strictly below 10^18 (MAX_TICKS)",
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

pub(crate) fn parse_body_meta(
    rows: usize,
    body: BlockBody<'_>,
) -> Result<(BookHeader, Vec<Frame>, u8, BlockBody<'_>)> {
    let mut data = body.bytes;
    let [body_flags, p_scale, q_scale] = take(&mut data)?;
    if body_flags & !BODY_FLAG_SNAPSHOT_DIFF != 0 {
        return Err(Error::corrupt("non-zero reserved flags in core payload"));
    }
    if p_scale > MAX_SCALE || q_scale > MAX_SCALE {
        return Err(Error::corrupt("invalid decimal scale"));
    }
    let price_lo = u64::from_le_bytes(take(&mut data)?);
    let price_step = u64::from_le_bytes(take(&mut data)?);
    let price_span = u32::from_le_bytes(take(&mut data)?) as usize;
    if price_span == 0
        || price_span > MAX_PRICE_SPAN
        || price_step == 0
        || price_step
            .checked_mul(price_span as u64 - 1)
            .and_then(|val| price_lo.checked_add(val))
            .is_none_or(|value| value >= MAX_QTY)
    {
        return Err(Error::corrupt("invalid price grid bounds"));
    }

    let meta_len = u32::from_le_bytes(take(&mut data)?) as usize;
    let (metadata, rest) = data
        .split_at_checked(meta_len)
        .ok_or_else(|| Error::corrupt("truncated metadata section"))?;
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

    let header = BookHeader {
        rows,
        p_scale,
        q_scale,
        price_lo,
        price_step,
        price_span,
    };
    Ok((
        header,
        frames,
        body_flags,
        BlockBody {
            bytes: rest,
            ..body
        },
    ))
}

pub(crate) fn validate_body_meta(
    rows: usize,
    data: BlockBody<'_>,
) -> Result<(BookHeader, Vec<Frame>)> {
    let (header, frames, body_flags, body) = parse_body_meta(rows, data)?;
    let mut rest = body.bytes;
    if body_flags & BODY_FLAG_SNAPSHOT_DIFF != 0 {
        let diff_len = u32::from_le_bytes(take(&mut rest)?) as usize;
        let (diff_bytes, after_diff) = rest
            .split_at_checked(diff_len)
            .ok_or_else(|| Error::corrupt("truncated snapshot diff counts section"))?;
        let _ = meta::unpack_diff_counts(diff_bytes, frames.len(), rows)?;
        rest = after_diff;
    }
    let vocab_len = u32::from_le_bytes(take(&mut rest)?) as usize;
    let (_, model_bytes) = rest
        .split_at_checked(vocab_len)
        .ok_or_else(|| Error::corrupt("truncated dictionary section"))?;
    model::validate_stream_envelope(model_bytes)?;
    Ok((header, frames))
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

struct EventSink<F> {
    header: BookHeader,
    consume: F,
}

impl<F: FnMut(BookEvent) -> Result<()>> levels::RowSink for EventSink<F> {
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
            price_ticks: self.header.price_lo + self.header.price_step * price_idx as u64,
            qty_lots,
        })
    }
}

#[cfg(feature = "arrow")]
struct RangeEventSink<F> {
    header: BookHeader,
    lo: i64,
    hi: i64,
    consume: F,
}

#[cfg(feature = "arrow")]
impl<F: FnMut(BookEvent) -> Result<()>> levels::RowSink for RangeEventSink<F> {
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
            price_ticks: self.header.price_lo + self.header.price_step * price_idx as u64,
            qty_lots,
        })
    }
}

struct BboEventSink<F> {
    header: BookHeader,
    consume: F,
}

impl<F: FnMut(BookEvent, BookBbo) -> Result<()>> levels::RowSink for BboEventSink<F> {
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
            price_ticks: self.header.price_lo + self.header.price_step * price_idx as u64,
            qty_lots,
        };
        let bbo = BookBbo {
            best_bid_ticks: best_bid_idx
                .map(|idx| self.header.price_lo + self.header.price_step * idx as u64),
            best_ask_ticks: best_ask_idx
                .map(|idx| self.header.price_lo + self.header.price_step * idx as u64),
        };
        (self.consume)(event, bbo)
    }
}

fn price_grid(ticks: &[u64]) -> (u64, u64, u64) {
    let anchor = ticks[0];
    let (mut lo, mut hi, mut step) = (anchor, anchor, 0);
    let mut prices = ticks[1..].iter();
    for &v in prices.by_ref() {
        lo = lo.min(v);
        hi = hi.max(v);
        let d = v.abs_diff(anchor);
        if d != 0 {
            step = if step == 0 { d } else { gcd(d, step) };
            if step == 1 {
                break;
            }
        }
    }
    // The GCD cannot change after reaching one. Vectorize the remaining min/max.
    for &v in prices {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo, hi, step.max(1))
}

impl Scratch {
    /// Converts scaled integer prices (`< MAX_QTY`) into compact grid indices in
    /// `self.prices` and returns `(lo, step, span)`.
    pub(crate) fn index_price_ticks(&mut self, ticks: &[u64]) -> Result<(u64, u64, usize)> {
        let (lo, hi, step) = price_grid(ticks);
        let span = usize::try_from((hi - lo) / step + 1)
            .map_err(|_| Error::LimitExceeded("price span exceeds lobz memory budget"))?;
        if span > MAX_PRICE_SPAN {
            return Err(Error::LimitExceeded(
                "price span exceeds lobz memory budget",
            ));
        }

        self.prices.clear();
        self.prices.reserve(ticks.len());
        if step == 1 {
            self.prices
                .extend(ticks.iter().map(|&scaled| (scaled - lo) as u32));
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
            self.prices.extend(
                ticks
                    .iter()
                    .map(|&scaled| (((scaled - lo) >> tz) as u32).wrapping_mul(inv)),
            );
        }
        Ok((lo, step, span))
    }

    /// Encodes one validated L2 block body into `out` (without outer container framing).
    pub(crate) fn pack_body<B, S>(
        &mut self,
        input: &RawInput<'_, B, S>,
        mode: EncodeMode,
        out: &mut Vec<u8>,
    ) -> Result<()>
    where
        B: Fn(usize) -> bool,
        S: Fn(usize) -> bool,
    {
        let rows = input.ts.len();
        if rows == 0 || i32::try_from(rows).is_err() {
            return Err(Error::invalid_input(
                "L2 block must contain 1..=i32::MAX rows",
            ));
        }
        let simd_level = Level::new();
        let (p_scale, lo, step, span) = match input.price {
            NumericInput::Float64(price) => {
                // Reuse `self.quantities` temporarily to hold scaled integer prices so
                // price validation, GCD span discovery, and index conversion avoid
                // repeating f64 scaling passes without extra scratch memory.
                let scale = scale_decimals_into(simd_level, price, &mut self.quantities)?;
                let (lo, hi, step) = price_grid(&self.quantities);
                let span = usize::try_from((hi - lo) / step + 1)
                    .map_err(|_| Error::LimitExceeded("price span exceeds lobz memory budget"))?;
                if span > MAX_PRICE_SPAN {
                    return Err(Error::LimitExceeded(
                        "price span exceeds lobz memory budget",
                    ));
                }
                self.prices.clear();
                self.prices.reserve(rows);
                if step == 1 {
                    self.prices
                        .extend(self.quantities.iter().map(|&scaled| (scaled - lo) as u32));
                } else {
                    let tz = step.trailing_zeros();
                    let odd = (step >> tz) as u32;
                    let mut inv = odd;
                    for _ in 0..4 {
                        inv = inv.wrapping_mul(2u32.wrapping_sub(odd.wrapping_mul(inv)));
                    }
                    debug_assert_eq!(odd.wrapping_mul(inv), 1);
                    self.prices.extend(
                        self.quantities
                            .iter()
                            .map(|&scaled| (((scaled - lo) >> tz) as u32).wrapping_mul(inv)),
                    );
                }
                (scale, lo, step, span)
            }
            NumericInput::Ticks { scale, values } => {
                validate_ticks(scale, values)?;
                let (lo, step, span) = self.index_price_ticks(values)?;
                (scale, lo, step, span)
            }
        };

        let (q_scale, qty_ticks): (u8, &[u64]) = match input.qty {
            NumericInput::Float64(qty) => {
                let scale = scale_decimals_into(simd_level, qty, &mut self.quantities)?;
                (scale, &self.quantities)
            }
            NumericInput::Ticks { scale, values } => {
                validate_ticks(scale, values)?;
                (scale, values)
            }
        };

        let frames = build_frames(input);
        let timing = meta::pack(&frames, mode)?;
        let snap_diff = levels::try_build_snapshot_diff(&frames, &self.prices, qty_ticks, span);
        let body_flags = if snap_diff.is_some() {
            BODY_FLAG_SNAPSHOT_DIFF
        } else {
            0
        };

        out.extend_from_slice(&[body_flags, p_scale, q_scale]);
        out.extend_from_slice(&lo.to_le_bytes());
        out.extend_from_slice(&step.to_le_bytes());
        out.extend_from_slice(&(span as u32).to_le_bytes());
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

        let dict =
            levels::Dictionary::build(&mut self.levels, &frames, &self.prices, qty_ticks, span);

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
                    &mut sink,
                )?;
                writer.finish(out)
            }
        }
    }

    /// Decodes one validated L2 block body into `self.prices` (grid indices) and
    /// `self.quantities` (lots), returning `(header, frames)`.
    pub(crate) fn unpack_body_raw(
        &mut self,
        rows: usize,
        data: BlockBody<'_>,
    ) -> Result<(BookHeader, Vec<Frame>)> {
        let (header, frames, body_flags, body) = parse_body_meta(rows, data)?;
        let rest = body.bytes;
        self.prices.resize(rows, 0);
        self.quantities.resize(rows, 0);
        let (mut rest_cur, diff_state) = if body_flags & BODY_FLAG_SNAPSHOT_DIFF != 0 {
            let mut cursor = rest;
            let diff_len = u32::from_le_bytes(take(&mut cursor)?) as usize;
            let (diff_bytes, after_diff) = cursor
                .split_at_checked(diff_len)
                .ok_or_else(|| Error::corrupt("truncated snapshot diff counts section"))?;
            let (diff_counts, diff_rows) =
                meta::unpack_diff_counts(diff_bytes, frames.len(), rows)?;
            (after_diff, Some((diff_counts, diff_rows)))
        } else {
            (rest, None)
        };
        let len = u32::from_le_bytes(take(&mut rest_cur)?) as usize;
        let (symbols, bytes) = rest_cur
            .split_at_checked(len)
            .ok_or_else(|| Error::corrupt("truncated dictionary section"))?;
        let dict_budget = diff_state.as_ref().map_or(rows, |&(_, dr)| dr);
        let dict = levels::Dictionary::decode(symbols, dict_budget)?;

        let dec_buf = self
            .decode_model
            .get_or_insert_with(|| Box::new(model::DecodeBuffers::new()));
        let mut reader = model::Reader::new_with(dec_buf, bytes, body.version)?;
        let mut sink = levels::SliceSink {
            ps: &mut self.prices,
            qs: &mut self.quantities,
        };
        if let Some((diff_counts, diff_rows)) = diff_state {
            levels::transfer_snapshot_diff(
                &mut reader,
                &mut self.levels,
                &frames,
                &diff_counts,
                diff_rows,
                &[],
                &[],
                header.price_span,
                &dict,
                &mut sink,
            )?;
        } else {
            levels::transfer(
                &mut reader,
                &mut self.levels,
                &frames,
                rows,
                &[],
                &[],
                header.price_span,
                &dict,
                &mut sink,
            )?;
        }
        reader.finish()?;
        Ok((header, frames))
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
    pub(crate) fn decode_prices_f64(&self, header: BookHeader) -> Vec<f64> {
        decode_prices_f64_slice(&self.prices, header)
    }

    #[inline]
    pub(crate) fn decode_qtys_f64(&self, header: BookHeader) -> Vec<f64> {
        decode_qtys_f64_slice(&self.quantities, header)
    }

    /// Decodes one validated L2 block body expecting exactly `rows` rows.
    pub(crate) fn unpack_body(&mut self, rows: usize, data: BlockBody<'_>) -> Result<DecodedBook> {
        let (header, frames) = self.unpack_body_raw(rows, data)?;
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
        let (header, frames) = self.unpack_body_raw(rows, data)?;
        let f = expand_frames(rows, &frames);
        let price_ticks: Vec<u64> = self
            .prices
            .iter()
            .map(|&idx| header.price_lo + header.price_step * u64::from(idx))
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

    pub(crate) fn unpack_events_from_meta<S: levels::RowSink>(
        &mut self,
        header: BookHeader,
        frames: &[Frame],
        body_flags: u8,
        body: BlockBody<'_>,
        sink: &mut S,
    ) -> Result<()> {
        let mut rest = body.bytes;
        let diff_state = if body_flags & BODY_FLAG_SNAPSHOT_DIFF != 0 {
            let diff_len = u32::from_le_bytes(take(&mut rest)?) as usize;
            let (diff_bytes, after_diff) = rest
                .split_at_checked(diff_len)
                .ok_or_else(|| Error::corrupt("truncated snapshot diff counts section"))?;
            let (diff_counts, diff_rows) =
                meta::unpack_diff_counts(diff_bytes, frames.len(), header.rows)?;
            rest = after_diff;
            Some((diff_counts, diff_rows))
        } else {
            None
        };
        let len = u32::from_le_bytes(take(&mut rest)?) as usize;
        let (symbols, bytes) = rest
            .split_at_checked(len)
            .ok_or_else(|| Error::corrupt("truncated dictionary section"))?;
        let dict_budget = diff_state.as_ref().map_or(header.rows, |&(_, dr)| dr);
        let dict = levels::Dictionary::decode(symbols, dict_budget)?;

        let dec_buf = self
            .decode_model
            .get_or_insert_with(|| Box::new(model::DecodeBuffers::new()));
        let mut reader = model::Reader::new_with(dec_buf, bytes, body.version)?;
        if let Some((diff_counts, diff_rows)) = diff_state {
            levels::transfer_snapshot_diff(
                &mut reader,
                &mut self.levels,
                frames,
                &diff_counts,
                diff_rows,
                &[],
                &[],
                header.price_span,
                &dict,
                sink,
            )?;
        } else {
            levels::transfer(
                &mut reader,
                &mut self.levels,
                frames,
                header.rows,
                &[],
                &[],
                header.price_span,
                &dict,
                sink,
            )?;
        }
        reader.finish()
    }

    #[cfg(feature = "arrow")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn unpack_events_range(
        &mut self,
        header: BookHeader,
        frames: &[Frame],
        body_flags: u8,
        rest: BlockBody<'_>,
        min_ts: Option<i64>,
        max_ts: Option<i64>,
        consume: impl FnMut(BookEvent) -> Result<()>,
    ) -> Result<()> {
        if min_ts.is_none() && max_ts.is_none() {
            let mut sink = EventSink { header, consume };
            self.unpack_events_from_meta(header, frames, body_flags, rest, &mut sink)
        } else {
            let mut sink = RangeEventSink {
                header,
                lo: min_ts.unwrap_or(i64::MIN),
                hi: max_ts.unwrap_or(i64::MAX),
                consume,
            };
            self.unpack_events_from_meta(header, frames, body_flags, rest, &mut sink)
        }
    }
}

fn decode_prices_f64_slice(prices: &[u32], header: BookHeader) -> Vec<f64> {
    let mut price_out = vec![0.0f64; prices.len()];
    if header.p_scale == 0 {
        for (dst, &idx) in price_out.iter_mut().zip(prices) {
            *dst = (header.price_lo + header.price_step * u64::from(idx)) as f64;
        }
    } else {
        let pf = pow10_f64(header.p_scale);
        let level = Level::new();
        dispatch!(level, simd => decode_prices_simd(simd, prices, header.price_lo, header.price_step, pf, &mut price_out));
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
        price: NumericInput::Float64(input.price),
        qty: NumericInput::Float64(input.qty),
    };
    scratch.pack_body(&raw, mode, &mut out)?;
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
        price: NumericInput::Ticks {
            scale: input.p_scale,
            values: input.price_ticks,
        },
        qty: NumericInput::Ticks {
            scale: input.q_scale,
            values: input.qty_lots,
        },
    };
    scratch.pack_body(&raw, mode, &mut out)?;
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
    consume: impl FnMut(BookEvent) -> Result<()>,
) -> Result<BookHeader> {
    let (rows, body) = parse_core_header(bytes, max_rows)?;
    let (header, frames, body_flags, rest) = parse_body_meta(rows, body)?;
    let mut sink = EventSink { header, consume };
    scratch.unpack_events_from_meta(header, &frames, body_flags, rest, &mut sink)?;
    Ok(header)
}

/// Same as [`decode_events_with`], also exposing the block-local [`BookBbo`]
/// directly from the codec's active price-level grid after each update.
pub fn decode_events_with_bbo(
    bytes: &[u8],
    max_rows: usize,
    scratch: &mut Scratch,
    consume: impl FnMut(BookEvent, BookBbo) -> Result<()>,
) -> Result<BookHeader> {
    let (rows, body) = parse_core_header(bytes, max_rows)?;
    let (header, frames, body_flags, rest) = parse_body_meta(rows, body)?;
    let mut sink = BboEventSink { header, consume };
    scratch.unpack_events_from_meta(header, &frames, body_flags, rest, &mut sink)?;
    Ok(header)
}

/// Decodes and validates only the header, price-grid bounds, and `Pcodec` frame
/// metadata of a `LOBC` v1 or v2 block, skipping vocabulary decompression, `rANS`
/// decoding, and the L2 book predictor.
pub fn decode_meta(bytes: &[u8], max_rows: usize) -> Result<DecodedMeta> {
    let (rows, body) = parse_core_header(bytes, max_rows)?;
    let (header, frames) = validate_body_meta(rows, body)?;
    Ok(DecodedMeta {
        rows: header.rows,
        p_scale: header.p_scale,
        q_scale: header.q_scale,
        price_lo: header.price_lo,
        price_step: header.price_step,
        price_span: header.price_span,
        frames,
    })
}

#[cfg(feature = "arrow")]
pub(crate) struct MultiBookInput {
    pub(crate) frames: Vec<Frame>,
    pub(crate) p_scale: u8,
    pub(crate) q_scale: u8,
    pub(crate) price_lo: u64,
    pub(crate) price_step: u64,
    pub(crate) price_span: usize,
    pub(crate) prices: Vec<u32>,
    pub(crate) quantities: Vec<u64>,
}

#[cfg(feature = "arrow")]
pub(crate) struct ParsedMultiBook {
    pub(crate) header: BookHeader,
    pub(crate) frames: Vec<Frame>,
    pub(crate) diff_state: Option<(Vec<(u32, u32)>, usize)>,
}

#[cfg(feature = "arrow")]
#[derive(Clone, Copy)]
pub(crate) enum MultiNumericKind {
    Float64,
    Ticks,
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
    pub(crate) prices: MultiNumericBuf,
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
            let mut out = Vec::with_capacity(expected_len);
            for _ in 0..run_count {
                let bid = usize::try_from(read_varint(&mut bytes)?)
                    .map_err(|_| Error::corrupt("book id overflow"))?;
                let run_len = usize::try_from(read_varint(&mut bytes)?)
                    .map_err(|_| Error::corrupt("RLE run length overflow"))?;
                if bid >= num_books
                    || run_len == 0
                    || out
                        .len()
                        .checked_add(run_len)
                        .is_none_or(|n| n > expected_len)
                {
                    return Err(Error::corrupt("invalid multi-book RLE run"));
                }
                out.resize(out.len() + run_len, bid as u32);
            }
            if out.len() != expected_len || !bytes.is_empty() {
                return Err(Error::corrupt("multi-book RLE length mismatch"));
            }
            Ok(out)
        }
        1 => {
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
pub(crate) fn scale_book_prices_f64(
    prices: &[f64],
    scratch: &mut Scratch,
) -> Result<(u8, u64, u64, usize, Vec<u32>)> {
    let simd_level = Level::new();
    let scale = scale_decimals_into(simd_level, prices, &mut scratch.quantities)?;
    let ticks = std::mem::take(&mut scratch.quantities);
    let res = scratch.index_price_ticks(&ticks);
    scratch.quantities = ticks;
    let (lo, step, span) = res?;
    let indexed = std::mem::take(&mut scratch.prices);
    Ok((scale, lo, step, span, indexed))
}

#[cfg(feature = "arrow")]
pub(crate) fn scale_book_prices_ticks(
    scale: u8,
    ticks: &[u64],
    scratch: &mut Scratch,
) -> Result<(u8, u64, u64, usize, Vec<u32>)> {
    validate_ticks(scale, ticks)?;
    let (lo, step, span) = scratch.index_price_ticks(ticks)?;
    let indexed = std::mem::take(&mut scratch.prices);
    Ok((scale, lo, step, span, indexed))
}

#[cfg(feature = "arrow")]
pub(crate) fn scale_book_qtys_f64(qtys: &[f64]) -> Result<(u8, Vec<u64>)> {
    let simd_level = Level::new();
    let mut out = Vec::with_capacity(qtys.len());
    let scale = scale_decimals_into(simd_level, qtys, &mut out)?;
    Ok((scale, out))
}

#[cfg(feature = "arrow")]
pub(crate) fn parse_multi_body_meta(
    total_rows: usize,
    num_books: usize,
    body: BlockBody<'_>,
) -> Result<(Vec<u32>, Vec<ParsedMultiBook>, BlockBody<'_>)> {
    let mut data = body.bytes;
    if num_books < 2 || num_books > total_rows {
        return Err(Error::corrupt("invalid multi-book count"));
    }
    let total_frames = u32::from_le_bytes(take(&mut data)?) as usize;
    if total_frames < num_books || total_frames > total_rows {
        return Err(Error::corrupt("invalid multi-book frame count"));
    }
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
        let (header, frames, body_flags, remaining) = parse_body_meta(
            book_rows,
            BlockBody {
                bytes: cursor,
                ..body
            },
        )?;
        let mut next = remaining.bytes;
        if frames.len() != expected_frames {
            return Err(Error::corrupt(
                "per-book frame count mismatches multi-book frame order",
            ));
        }
        let diff_state = if body_flags & BODY_FLAG_SNAPSHOT_DIFF != 0 {
            let diff_len = u32::from_le_bytes(take(&mut next)?) as usize;
            let (diff_bytes, after_diff) = next
                .split_at_checked(diff_len)
                .ok_or_else(|| Error::corrupt("truncated snapshot diff counts section"))?;
            let parsed = meta::unpack_diff_counts(diff_bytes, frames.len(), book_rows)?;
            next = after_diff;
            Some(parsed)
        } else {
            None
        };
        books.push(ParsedMultiBook {
            header,
            frames,
            diff_state,
        });
        cursor = next;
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
) -> Result<(Vec<u32>, Vec<ParsedMultiBook>)> {
    let (frame_book_ids, books, body) = parse_multi_body_meta(total_rows, num_books, data)?;
    let mut rest = body.bytes;
    let vocab_len = u32::from_le_bytes(take(&mut rest)?) as usize;
    let (_, model_bytes) = rest
        .split_at_checked(vocab_len)
        .ok_or_else(|| Error::corrupt("truncated multi-book dictionary section"))?;
    model::validate_stream_envelope(model_bytes)?;
    Ok((frame_book_ids, books))
}

#[cfg(feature = "arrow")]
impl Scratch {
    /// Encodes a multi-book L2 body (per-book price grids, frame metadata, and
    /// automatic snapshot-diff sharing one dictionary and clustered rANS model).
    pub(crate) fn pack_multi_body(
        &mut self,
        frame_book_ids: &[u32],
        books: &[MultiBookInput],
        mode: EncodeMode,
        out: &mut Vec<u8>,
    ) -> Result<()> {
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
            let snap_diff = levels::try_build_snapshot_diff(
                &book.frames,
                &book.prices,
                &book.quantities,
                book.price_span,
            );
            let body_flags = if snap_diff.is_some() {
                BODY_FLAG_SNAPSHOT_DIFF
            } else {
                0
            };
            out.extend_from_slice(&book_rows.to_le_bytes());
            out.extend_from_slice(&[body_flags, book.p_scale, book.q_scale]);
            out.extend_from_slice(&book.price_lo.to_le_bytes());
            out.extend_from_slice(&book.price_step.to_le_bytes());
            out.extend_from_slice(&(book.price_span as u32).to_le_bytes());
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
                );
            } else {
                levels::Dictionary::accumulate(
                    &mut self.levels,
                    &mut max_seen,
                    &book.frames,
                    &book.prices,
                    &book.quantities,
                    book.price_span,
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
                        levels::transfer(
                            &mut training,
                            &mut self.levels,
                            &book.frames,
                            book.prices.len(),
                            &book.prices,
                            &book.quantities,
                            book.price_span,
                            &dict,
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
                        levels::transfer(
                            &mut writer,
                            &mut self.levels,
                            &book.frames,
                            book.prices.len(),
                            &book.prices,
                            &book.quantities,
                            book.price_span,
                            &dict,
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
                        levels::transfer(
                            &mut writer,
                            &mut self.levels,
                            &book.frames,
                            book.prices.len(),
                            &book.prices,
                            &book.quantities,
                            book.price_span,
                            &dict,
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
            MultiNumericKind::Float64 => MultiNumericBuf::Float64(vec![0.0; out_rows]),
            MultiNumericKind::Ticks => MultiNumericBuf::Ticks(vec![0; out_rows]),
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
                    &mut sink,
                )?;
            }

            match &mut out_prices {
                MultiNumericBuf::Float64(dst) => {
                    let book_f64 = decode_prices_f64_slice(&self.prices, book.header);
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
                        for j in 0..count {
                            dst[dst_off + j] = book.header.price_lo
                                + book.header.price_step * u64::from(self.prices[src_off + j]);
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
        mut consume: impl FnMut(BookEvent) -> Result<()>,
    ) -> Result<()> {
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
                            &mut sink,
                        )?;
                    }
                    continue;
                }
                if min_ts.is_none() && max_ts.is_none() {
                    let mut sink = EventSink {
                        header: book.header,
                        consume: &mut consume,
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
                            &mut sink,
                        )?;
                    }
                } else {
                    let mut sink = RangeEventSink {
                        header: book.header,
                        lo: min_ts.unwrap_or(i64::MIN),
                        hi: max_ts.unwrap_or(i64::MAX),
                        consume: &mut consume,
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
                    &mut sink,
                )?;
            }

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
                            price_ticks: book.header.price_lo
                                + book.header.price_step * u64::from(self.prices[src_off + j]),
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
                    price_lo: book.header.price_lo,
                    price_step: book.header.price_step,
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
                        &mut sink,
                    )?;
                }
            }
        }
        reader.finish()
    }
}

#[cfg(feature = "arrow")]
pub(crate) struct DecimalCheckSink {
    pub(crate) price_lo: u64,
    pub(crate) price_step: u64,
    pub(crate) price_limit: u64,
    pub(crate) qty_limit: u64,
}

#[cfg(feature = "arrow")]
impl levels::RowSink for DecimalCheckSink {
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
        let tick = self.price_lo + self.price_step * (price_idx as u64);
        if tick >= self.price_limit {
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
}
