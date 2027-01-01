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
/// Wire format version for `LOBC` core blocks.
pub const CORE_VERSION: u8 = 1;
/// Maximum number of distinct tick slots allowed in one price grid (`2^20`).
pub const MAX_PRICE_SPAN: usize = 1 << 20;

const POW10_F64: [f64; 10] = [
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
];

#[inline]
fn pow10_f64(scale: u8) -> f64 {
    POW10_F64
        .get(usize::from(scale))
        .copied()
        .unwrap_or_else(|| 10f64.powi(i32::from(scale)))
}

/// Encoding speed/compression trade-off for `LOBC`, `LOBP`, and `LOBZ` v1.
///
/// Both modes emit 100% wire-compatible v1 bitstreams decodable by any standard
/// v1 decoder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EncodeMode {
    /// Default 2-pass cost-minimizing encoder (maximum compression ratio).
    #[default]
    Optimal,
    /// Single-pass heuristic encoder skipping Pass-1 training and Pass-2
    /// candidate cost search for higher write throughput.
    Fast,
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
    /// Base-10 decimal places for prices (`0..=9`).
    pub p_scale: u8,
    /// Base-10 decimal places for quantities (`0..=9`).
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
    /// Base-10 decimal places for [`Self::price_ticks`] (`0..=9`).
    pub p_scale: u8,
    /// Base-10 decimal places for [`Self::qty_lots`] (`0..=9`).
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
    /// Best bid converted to `f64` using `p_scale` (`0..=9`).
    #[inline]
    #[must_use]
    pub fn best_bid_f64(self, p_scale: u8) -> Option<f64> {
        self.best_bid_ticks.map(|t| t as f64 / pow10_f64(p_scale))
    }

    /// Best ask converted to `f64` using `p_scale` (`0..=9`).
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
    /// Base-10 decimal places for prices (`0..=9`).
    pub p_scale: u8,
    /// Base-10 decimal places for quantities (`0..=9`).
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
/// base-10 decimal scale (`0..=9` decimal places) below `10^17`.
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

/// Reusable working buffers for encoding and decoding lobz core payloads.
#[derive(Default)]
pub struct Scratch {
    prices: Vec<u32>,
    quantities: Vec<u64>,
    levels: levels::State,
    encode_model: Option<Box<model::EncodeBuffers>>,
    decode_model: Option<Box<model::DecodeBuffers>>,
}

pub(crate) struct RawInput<'a, B, S> {
    pub(crate) ts: &'a [i64],
    pub(crate) cts: &'a [i64],
    pub(crate) u: Option<&'a [i64]>,
    pub(crate) seq: Option<&'a [i64]>,
    pub(crate) snap: Option<S>,
    pub(crate) is_bid: B,
    pub(crate) price: &'a [f64],
    pub(crate) qty: &'a [f64],
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn scale_and_validate_simd<S: Simd>(simd: S, items: &[f64], factor: f64, out: &mut [u64]) -> bool {
    let vf = S::f64s::splat(simd, factor);
    let vlimit = S::f64s::splat(simd, 1e17);
    let all_mask = (1u64 << S::f64s::LEN) - 1;
    let n = S::f64s::LEN;
    let mut in_chunks = items.chunks_exact(n);
    let mut out_chunks = out.chunks_exact_mut(n);
    let mut tmp = [0.0f64; 8];
    for (ic, oc) in (&mut in_chunks).zip(&mut out_chunks) {
        let x = S::f64s::from_slice(simd, ic);
        let scaled = x * vf;
        let rounded = scaled.round();
        let ok = x.is_finite()
            & !x.is_sign_negative()
            & scaled.simd_lt(vlimit)
            & (rounded / vf).to_bits().simd_eq(x.to_bits());
        if ok.to_bitmask() != all_mask {
            return false;
        }
        rounded.store_slice(&mut tmp[..n]);
        for (dst, &val) in oc.iter_mut().zip(&tmp[..n]) {
            *dst = val as u64;
        }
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
            && scaled < 1e17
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
    (0u8..=9)
        .find(|&places| {
            let factor = pow10_f64(places);
            dispatch!(level, simd => scale_and_validate_simd(simd, items, factor, out))
        })
        .ok_or_else(|| {
            Error::invalid_input(
                "prices/quantities must be finite, non-negative (no -0.0), and fit an exact 0..=9 decimal scale below 1e17",
            )
        })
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
    let mut tmp = [0.0f64; 8];
    for (ic, oc) in (&mut in_chunks).zip(&mut out_chunks) {
        for (dst, &q) in tmp[..n].iter_mut().zip(ic) {
            *dst = q as f64;
        }
        (S::f64s::from_slice(simd, &tmp[..n]) / vqf).store_slice(oc);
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
    mut data: &[u8],
) -> Result<(BookHeader, Vec<Frame>, &[u8])> {
    let [p_scale, q_scale] = take(&mut data)?;
    if p_scale > 9 || q_scale > 9 {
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
    let frames = meta::unpack(metadata, rows)?;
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
    Ok((header, frames, rest))
}

pub(crate) fn validate_body_meta(rows: usize, data: &[u8]) -> Result<(BookHeader, Vec<Frame>)> {
    let (header, frames, mut rest) = parse_body_meta(rows, data)?;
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

impl Scratch {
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
        let (price, qty) = (input.price, input.qty);
        let simd_level = Level::new();
        // Reuse `self.quantities` temporarily to hold scaled integer prices so
        // price validation, GCD span discovery, and index conversion avoid
        // repeating f64 scaling passes without extra scratch memory.
        let p_scale = scale_decimals_into(simd_level, price, &mut self.quantities)?;

        let anchor = self.quantities[0];
        let (mut lo, mut hi, mut step) = (anchor, anchor, 0u64);
        for &scaled in &self.quantities[1..] {
            lo = lo.min(scaled);
            hi = hi.max(scaled);
            if step != 1 {
                let d = scaled.abs_diff(anchor);
                if d != 0 {
                    step = if step == 0 { d } else { gcd(d, step) };
                }
            }
        }
        let step = step.max(1);
        let span = usize::try_from((hi - lo) / step + 1)
            .map_err(|_| Error::LimitExceeded("price span exceeds lobz memory budget"))?;
        if span > MAX_PRICE_SPAN {
            return Err(Error::LimitExceeded(
                "price span exceeds lobz memory budget",
            ));
        }

        self.prices.clear();
        if step == 1 {
            self.prices
                .extend(self.quantities.iter().map(|&scaled| (scaled - lo) as u32));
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
                self.quantities
                    .iter()
                    .map(|&scaled| (((scaled - lo) >> tz) as u32).wrapping_mul(inv)),
            );
        }
        let q_scale = scale_decimals_into(simd_level, qty, &mut self.quantities)?;

        let frames = build_frames(input);
        let timing = meta::pack(&frames)?;
        let dict = levels::Dictionary::build(
            &mut self.levels,
            &frames,
            &self.prices,
            &self.quantities,
            span,
        );

        out.extend_from_slice(&[p_scale, q_scale]);
        out.extend_from_slice(&lo.to_le_bytes());
        out.extend_from_slice(&step.to_le_bytes());
        out.extend_from_slice(&(span as u32).to_le_bytes());
        let timing_len = u32::try_from(timing.len())
            .map_err(|_| Error::LimitExceeded("metadata section exceeds u32 length"))?;
        out.extend_from_slice(&timing_len.to_le_bytes());
        out.extend_from_slice(&timing);

        let vocabulary =
            pco::standalone::simple_compress(&dict.symbols, &pco::ChunkConfig::default())?;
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
                    &self.quantities,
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
                    &self.quantities,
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
                    &self.quantities,
                    span,
                    &dict,
                    &mut sink,
                )?;
                writer.finish(out)
            }
        }
    }

    /// Decodes one validated L2 block body expecting exactly `rows` rows.
    pub(crate) fn unpack_body(&mut self, rows: usize, data: &[u8]) -> Result<DecodedBook> {
        let (header, frames, mut rest) = parse_body_meta(rows, data)?;
        let len = u32::from_le_bytes(take(&mut rest)?) as usize;
        let (symbols, bytes) = rest
            .split_at_checked(len)
            .ok_or_else(|| Error::corrupt("truncated dictionary section"))?;
        let dict = levels::Dictionary::decode(symbols, rows)?;

        let dec_buf = self
            .decode_model
            .get_or_insert_with(|| Box::new(model::DecodeBuffers::new()));
        let mut reader = model::Reader::new_with(dec_buf, bytes)?;
        self.prices.resize(rows, 0);
        self.quantities.resize(rows, 0);
        let mut sink = levels::SliceSink {
            ps: &mut self.prices,
            qs: &mut self.quantities,
        };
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
        reader.finish()?;

        let pf = pow10_f64(header.p_scale);
        let qf = pow10_f64(header.q_scale);
        let level = Level::new();
        let mut ts = vec![0i64; rows];
        let mut cts = vec![0i64; rows];
        let mut update_ids = vec![0i64; rows];
        let mut seq = vec![0i64; rows];
        let mut is_snapshot = vec![false; rows];
        let mut is_bid = vec![false; rows];
        let mut pos = 0usize;
        for frame in frames {
            let bids = frame.bids as usize;
            let count = bids + frame.asks as usize;
            let end = pos + count;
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
            pos = end;
        }

        let mut price_out = vec![0.0f64; rows];
        if header.p_scale == 0 {
            for (dst, &idx) in price_out.iter_mut().zip(&self.prices) {
                *dst = (header.price_lo + header.price_step * u64::from(idx)) as f64;
            }
        } else {
            dispatch!(level, simd => decode_prices_simd(simd, &self.prices, header.price_lo, header.price_step, pf, &mut price_out));
        }

        let mut qty_out = vec![0.0f64; rows];
        if header.q_scale == 0 {
            for (dst, &q) in qty_out.iter_mut().zip(&self.quantities) {
                *dst = q as f64;
            }
        } else {
            dispatch!(level, simd => decode_qtys_simd(simd, &self.quantities, qf, &mut qty_out));
        }

        Ok(DecodedBook {
            ts,
            cts,
            u: update_ids,
            seq,
            is_snapshot,
            is_bid,
            price: price_out,
            qty: qty_out,
        })
    }

    pub(crate) fn unpack_events_from_meta<S: levels::RowSink>(
        &mut self,
        header: BookHeader,
        frames: &[Frame],
        mut rest: &[u8],
        sink: &mut S,
    ) -> Result<()> {
        let len = u32::from_le_bytes(take(&mut rest)?) as usize;
        let (symbols, bytes) = rest
            .split_at_checked(len)
            .ok_or_else(|| Error::corrupt("truncated dictionary section"))?;
        let dict = levels::Dictionary::decode(symbols, header.rows)?;

        let dec_buf = self
            .decode_model
            .get_or_insert_with(|| Box::new(model::DecodeBuffers::new()));
        let mut reader = model::Reader::new_with(dec_buf, bytes)?;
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
        reader.finish()
    }

    #[cfg(feature = "arrow")]
    pub(crate) fn unpack_events_range(
        &mut self,
        header: BookHeader,
        frames: &[Frame],
        rest: &[u8],
        min_ts: Option<i64>,
        max_ts: Option<i64>,
        consume: impl FnMut(BookEvent) -> Result<()>,
    ) -> Result<()> {
        if min_ts.is_none() && max_ts.is_none() {
            let mut sink = EventSink { header, consume };
            self.unpack_events_from_meta(header, frames, rest, &mut sink)
        } else {
            let mut sink = RangeEventSink {
                header,
                lo: min_ts.unwrap_or(i64::MIN),
                hi: max_ts.unwrap_or(i64::MAX),
                consume,
            };
            self.unpack_events_from_meta(header, frames, rest, &mut sink)
        }
    }
}

fn parse_core_header(bytes: &[u8], max_rows: usize) -> Result<(usize, &[u8])> {
    let (data, crc_bytes) = bytes
        .split_last_chunk::<4>()
        .ok_or_else(|| Error::corrupt("truncated LOBC checksum"))?;
    if crc32fast::hash(data) != u32::from_le_bytes(*crc_bytes) {
        return Err(Error::corrupt("LOBC checksum mismatch"));
    }
    let mut body = data
        .strip_prefix(CORE_MAGIC)
        .ok_or_else(|| Error::corrupt("invalid LOBC magic"))?;
    let [version, flags, r0, r1] = take(&mut body)?;
    if version != CORE_VERSION {
        return Err(Error::corrupt(format!(
            "unsupported LOBC version {version} (expected {CORE_VERSION})"
        )));
    }
    if flags != 0 || r0 != 0 || r1 != 0 {
        return Err(Error::corrupt("non-zero reserved flags in LOBC header"));
    }
    let rows = u32::from_le_bytes(take(&mut body)?) as usize;
    if rows == 0 || rows > i32::MAX as usize {
        return Err(Error::corrupt("invalid LOBC row count"));
    }
    if rows > max_rows {
        return Err(Error::LimitExceeded("LOBC row count exceeds max_rows"));
    }
    Ok((rows, body))
}

/// Compresses one ordered L2 book slice into a self-contained checksummed `LOBC`
/// v1 binary block (no Apache Arrow dependency).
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
    out.extend_from_slice(&[CORE_VERSION, 0, 0, 0]);
    out.extend_from_slice(&(n as u32).to_le_bytes());

    let raw = RawInput {
        ts: input.ts,
        cts,
        u: input.u,
        seq: input.seq,
        snap: input.is_snapshot.map(|s| move |i: usize| s[i]),
        is_bid: |i: usize| input.is_bid[i],
        price: input.price,
        qty: input.qty,
    };
    scratch.pack_body(&raw, mode, &mut out)?;
    let crc = crc32fast::hash(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(out)
}

/// Decodes a `LOBC` v1 core block created by [`encode_book`], enforcing `max_rows`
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

/// Streams decoded L2 updates from a `LOBC` v1 core block directly into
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
    let (header, frames, rest) = parse_body_meta(rows, body)?;
    let mut sink = EventSink { header, consume };
    scratch.unpack_events_from_meta(header, &frames, rest, &mut sink)?;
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
    let (header, frames, rest) = parse_body_meta(rows, body)?;
    let mut sink = BboEventSink { header, consume };
    scratch.unpack_events_from_meta(header, &frames, rest, &mut sink)?;
    Ok(header)
}

/// Decodes and validates only the header, price-grid bounds, and `Pcodec` frame
/// metadata of a `LOBC` v1 block, skipping vocabulary decompression, `rANS`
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
