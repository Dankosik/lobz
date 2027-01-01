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

fn decimal_scale(items: &[f64]) -> Result<u8> {
    (0u8..=9)
        .find(|&places| {
            let factor = f64::from(10u32.pow(u32::from(places)));
            items.iter().all(|&x| {
                x.is_finite()
                    && !x.is_sign_negative()
                    && x * factor < 1e17
                    && ((x * factor).round() / factor).to_bits() == x.to_bits()
            })
        })
        .ok_or_else(|| {
            Error::invalid_input(
                "prices/quantities must be finite, non-negative (no -0.0), and fit an exact 0..=9 decimal scale below 1e17",
            )
        })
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
    let key = |i: usize| {
        (
            c.ts[i] as u64,
            c.cts[i] as u64,
            c.u.map_or(0, |col| col[i] as u64),
            c.seq.map_or(0, |col| col[i] as u64),
            u8::from(c.snap.as_ref().is_some_and(|f| f(i))),
        )
    };
    let mut frames = Vec::new();
    let mut i = 0;
    while i < c.ts.len() {
        let start = i;
        let time = key(i);
        while i < c.ts.len() && (c.is_bid)(i) && key(i) == time {
            i += 1;
        }
        let split = i;
        while i < c.ts.len() && !(c.is_bid)(i) && key(i) == time {
            i += 1;
        }
        frames.push(Frame {
            ts: time.0,
            cts: time.1,
            u: time.2,
            seq: time.3,
            snap: time.4,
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

impl Scratch {
    /// Encodes one validated L2 block body into `out` (without outer container framing).
    pub(crate) fn pack_body<B, S>(
        &mut self,
        input: &RawInput<'_, B, S>,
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
        let p_scale = decimal_scale(price)?;
        let q_scale = decimal_scale(qty)?;
        let pf = f64::from(10u32.pow(u32::from(p_scale)));
        let qf = f64::from(10u32.pow(u32::from(q_scale)));
        let price_int = |val: f64| (val * pf).round() as u64;

        let anchor = price_int(price[0]);
        let (mut lo, mut hi, mut step) = (anchor, anchor, 0u64);
        for &val in &price[1..] {
            let scaled = price_int(val);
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
                .extend(price.iter().map(|&val| (price_int(val) - lo) as u32));
        } else {
            // Every (price_int(val) - lo) is an exact multiple of `step` and its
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
                price
                    .iter()
                    .map(|&val| (((price_int(val) - lo) >> tz) as u32).wrapping_mul(inv)),
            );
        }
        self.quantities.clear();
        self.quantities
            .extend(qty.iter().map(|&val| (val * qf).round() as u64));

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
        let mut training = enc_buf.trainer();
        levels::transfer(
            &mut training,
            &mut self.levels,
            &frames,
            &mut self.prices,
            &mut self.quantities,
            span,
            &dict,
        )?;
        let mut writer = training.into_writer(rows);
        levels::transfer(
            &mut writer,
            &mut self.levels,
            &frames,
            &mut self.prices,
            &mut self.quantities,
            span,
            &dict,
        )?;
        writer.finish(out)
    }

    /// Decodes one validated L2 block body expecting exactly `rows` rows.
    pub(crate) fn unpack_body(&mut self, rows: usize, mut data: &[u8]) -> Result<DecodedBook> {
        let [p_scale, q_scale] = take(&mut data)?;
        if p_scale > 9 || q_scale > 9 {
            return Err(Error::corrupt("invalid decimal scale"));
        }
        let pf = f64::from(10u32.pow(u32::from(p_scale)));
        let qf = f64::from(10u32.pow(u32::from(q_scale)));
        let lo = u64::from_le_bytes(take(&mut data)?);
        let step = u64::from_le_bytes(take(&mut data)?);
        let span = u32::from_le_bytes(take(&mut data)?) as usize;
        if span == 0
            || span > MAX_PRICE_SPAN
            || step == 0
            || step
                .checked_mul(span as u64 - 1)
                .and_then(|val| lo.checked_add(val))
                .is_none_or(|value| value >= MAX_QTY)
        {
            return Err(Error::corrupt("invalid price grid bounds"));
        }

        let meta_len = u32::from_le_bytes(take(&mut data)?) as usize;
        let (metadata, mut data) = data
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

        let len = u32::from_le_bytes(take(&mut data)?) as usize;
        let (symbols, bytes) = data
            .split_at_checked(len)
            .ok_or_else(|| Error::corrupt("truncated dictionary section"))?;
        let dict = levels::Dictionary::decode(symbols, rows)?;

        let dec_buf = self
            .decode_model
            .get_or_insert_with(|| Box::new(model::DecodeBuffers::new()));
        let mut reader = model::Reader::new_with(dec_buf, bytes)?;
        self.prices.resize(rows, 0);
        self.quantities.resize(rows, 0);
        levels::transfer(
            &mut reader,
            &mut self.levels,
            &frames,
            &mut self.prices,
            &mut self.quantities,
            span,
            &dict,
        )?;
        reader.finish()?;

        let mut ts = Vec::with_capacity(rows);
        let mut cts = Vec::with_capacity(rows);
        let mut update_ids = Vec::with_capacity(rows);
        let mut seq = Vec::with_capacity(rows);
        let mut is_snapshot = Vec::with_capacity(rows);
        let mut is_bid = Vec::with_capacity(rows);
        for frame in frames {
            let count = frame.bids as usize + frame.asks as usize;
            let end = ts.len() + count;
            ts.resize(end, frame.ts as i64);
            cts.resize(end, frame.cts as i64);
            update_ids.resize(end, frame.u as i64);
            seq.resize(end, frame.seq as i64);
            is_snapshot.resize(end, frame.snap != 0);
            is_bid.resize(is_bid.len() + frame.bids as usize, true);
            is_bid.resize(is_bid.len() + frame.asks as usize, false);
        }

        Ok(DecodedBook {
            ts,
            cts,
            u: update_ids,
            seq,
            is_snapshot,
            is_bid,
            price: self
                .prices
                .iter()
                .map(|&idx| (lo + step * u64::from(idx)) as f64 / pf)
                .collect(),
            qty: self.quantities.iter().map(|&qty| qty as f64 / qf).collect(),
        })
    }
}

/// Compresses one ordered L2 book slice into a self-contained checksummed `LOBC`
/// v1 binary block (no Apache Arrow dependency).
pub fn encode_book(input: &BookSlice<'_>) -> Result<Vec<u8>> {
    let mut scratch = Scratch::default();
    encode_book_with(input, &mut scratch)
}

/// Same as [`encode_book`], reusing caller-owned working buffers across calls.
pub fn encode_book_with(input: &BookSlice<'_>, scratch: &mut Scratch) -> Result<Vec<u8>> {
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
    scratch.pack_body(&raw, &mut out)?;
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
    scratch.unpack_body(rows, body)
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
