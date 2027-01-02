//! Versioned `LOBP` v1 part framing for Apache Arrow `RecordBatch` tables.

use crate::{
    codec::{
        self, BookEvent, BookHeader, EncodeMode, Frame, MAX_SCALE, MAX_TICKS, MultiBookInput,
        MultiNumericBuf, MultiNumericKind, NumericInput, RawInput, Scratch, decode_compact_u32,
        encode_compact_u32, expand_frames, frames_ts_bounds, scale_book_prices_f64,
        scale_book_prices_ticks, scale_book_qtys_f64, take,
    },
    error::{Error, Result},
    levels,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Decimal128Array, Float64Array, Int64Array, LargeStringArray,
    RecordBatch, StringArray, StringViewArray, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt64Array,
    builder::{BooleanBuilder, StringViewBuilder},
};
use arrow_buffer::{Buffer, OffsetBuffer, ScalarBuffer};
use arrow_ipc::{
    MetadataVersion,
    convert::try_schema_from_ipc_buffer,
    writer::{DictionaryTracker, IpcDataGenerator, IpcWriteOptions, write_message},
};
use arrow_schema::{DataType, Schema, SchemaRef, TimeUnit};
use arrow_select::filter::filter_record_batch;
use fearless_simd::{Level as SimdLevel, Simd, dispatch, prelude::*};
use std::{collections::HashMap, sync::Arc};

/// Magic bytes prefixing every standalone `LOBP` part.
pub const PART_MAGIC: &[u8; 4] = b"LOBP";
/// Wire format version for `LOBP` parts.
pub const PART_VERSION: u8 = 1;
/// `LOBP` part flag indicating multi-book encoding (varying extra `Utf8` columns).
pub(crate) const PART_FLAG_MULTI_BOOK: u8 = 1 << 0;

/// Metadata extracted from a `LOBP` v1 part header without decoding its payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PartHeader {
    pub(crate) flags: u8,
    pub(crate) rows: u32,
    pub(crate) min_ts: i64,
    pub(crate) max_ts: i64,
    pub(crate) schema: SchemaRef,
    pub(crate) symbols: Vec<String>,
}

/// Summary returned by [`encode`] so container writers can build the seekable footer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PartStats {
    pub(crate) rows: u32,
    pub(crate) min_ts: i64,
    pub(crate) max_ts: i64,
    pub(crate) symbols: Vec<String>,
}

enum BookColMap {
    Constant,
    Identity,
    Indexed(Vec<u32>),
}

struct BookStringCol<'a> {
    unique: Vec<&'a str>,
    map: BookColMap,
}

impl<'a> BookStringCol<'a> {
    #[inline]
    fn get(&self, book_id: usize) -> &'a str {
        match &self.map {
            BookColMap::Constant => self.unique[0],
            BookColMap::Identity => self.unique[book_id],
            BookColMap::Indexed(idxs) => self.unique[idxs[book_id] as usize],
        }
    }
}

struct BookStrings<'a> {
    num_books: usize,
    columns: Vec<BookStringCol<'a>>,
}

impl BookStrings<'_> {
    fn symbols(&self, symbol_col: Option<usize>) -> Vec<String> {
        let Some(pos) = symbol_col else {
            return Vec::new();
        };
        self.columns[pos]
            .unique
            .iter()
            .map(|&s| s.to_string())
            .collect()
    }

    fn matching_books(&self, symbol_col: usize, target: &str) -> Vec<bool> {
        let col = &self.columns[symbol_col];
        (0..self.num_books).map(|b| col.get(b) == target).collect()
    }
}

enum PartStrings<'a> {
    Single(Vec<&'a str>),
    Multi(BookStrings<'a>),
}

impl PartStrings<'_> {
    fn symbols(&self, symbol_col: Option<usize>) -> Vec<String> {
        match self {
            Self::Single(constants) => {
                symbol_col.map_or_default(|pos| vec![constants[pos].to_string()])
            }
            Self::Multi(books) => books.symbols(symbol_col),
        }
    }
}

pub(crate) fn encode(
    batch: &RecordBatch,
    mode: EncodeMode,
    scratch: &mut Scratch,
    out: &mut Vec<u8>,
) -> Result<PartStats> {
    out.clear();
    let rows = batch.num_rows();
    if rows == 0 || rows > i32::MAX as usize || batch.columns().iter().any(|a| a.null_count() != 0)
    {
        return Err(Error::invalid_input(
            "LOBP part must have 1..=i32::MAX rows and zero nulls",
        ));
    }
    let schema = batch.schema_ref();
    let layout = Layout::parse(schema)?;

    let ts = integer_values(batch.column(layout.ts))?;
    let mut min_ts = i64::MAX;
    let mut max_ts = i64::MIN;
    for &t in ts {
        min_ts = min_ts.min(t);
        max_ts = max_ts.max(t);
    }

    let mut string_arrays: Vec<StrCol<'_>> = Vec::with_capacity(layout.strings.len());
    let mut all_constant = true;
    for &i in &layout.strings {
        let text = StrCol::from_array(batch.column(i))?;
        if all_constant && !text.is_constant() {
            all_constant = false;
        }
        string_arrays.push(text);
    }

    let part_flags = if all_constant {
        0
    } else {
        PART_FLAG_MULTI_BOOK
    };

    let options = IpcWriteOptions::try_new(8, false, MetadataVersion::V5)?;
    let ipc = IpcDataGenerator::default().schema_to_bytes_with_dictionary_tracker(
        schema,
        &mut DictionaryTracker::new(true),
        &options,
    );

    out.extend_from_slice(PART_MAGIC);
    out.extend_from_slice(&[PART_VERSION, part_flags, 0, 0]);
    out.extend_from_slice(&(rows as u32).to_le_bytes());
    out.extend_from_slice(&min_ts.to_le_bytes());
    out.extend_from_slice(&max_ts.to_le_bytes());
    let schema_len_pos = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    let (length, _) = write_message(&mut *out, ipc, &options)?;
    let schema_len = u32::try_from(length)
        .map_err(|_| Error::LimitExceeded("Arrow schema IPC exceeds u32 length"))?;
    out[schema_len_pos..schema_len_pos + 4].copy_from_slice(&schema_len.to_le_bytes());

    // Arrow IPC can normalize distinct in-memory schemas (e.g. empty timezone to None).
    if try_schema_from_ipc_buffer(&out[schema_len_pos + 4..])? != **schema {
        return Err(Error::unsupported_schema(
            "Arrow IPC roundtrip does not preserve this schema",
        ));
    }

    let side_bool_ref: Option<&BooleanArray>;
    let side_flags: Vec<bool>;
    if batch.column(layout.side).data_type() == &DataType::Boolean {
        side_bool_ref = Some(array::<BooleanArray>(batch.column(layout.side))?);
        side_flags = Vec::new();
    } else {
        side_bool_ref = None;
        side_flags = parse_side_str(batch.column(layout.side))?;
    }

    let cts = match layout.cts {
        Some(idx) => integer_values(batch.column(idx))?,
        None => ts,
    };
    let u = layout
        .u
        .map(|i| integer_values(batch.column(i)))
        .transpose()?;
    let seq = layout
        .seq
        .map(|i| integer_values(batch.column(i)))
        .transpose()?;
    let snap_arr = layout
        .snap
        .map(|i| array::<BooleanArray>(batch.column(i)))
        .transpose()?;
    let price = extract_numeric_column(batch.column(layout.price))?;
    let qty = extract_numeric_column(batch.column(layout.qty))?;

    if all_constant {
        for text in &string_arrays {
            let first = text.value(0);
            let slen = u32::try_from(first.len())
                .map_err(|_| Error::LimitExceeded("constant string exceeds u32 length"))?;
            out.extend_from_slice(&slen.to_le_bytes());
            out.extend_from_slice(first.as_bytes());
        }
        let symbols = layout
            .symbol_col
            .map_or_default(|pos| vec![string_arrays[pos].value(0).to_string()]);

        let raw = RawInput {
            ts,
            cts,
            u,
            seq,
            snap: snap_arr.map(|a| move |i: usize| a.value(i)),
            is_bid: |i: usize| match side_bool_ref {
                Some(arr) => arr.value(i),
                None => side_flags[i],
            },
            price: price.as_input(),
            qty: qty.as_input(),
        };
        scratch.pack_body(&raw, mode, out)?;
        let crc = crc32fast::hash(out);
        out.extend_from_slice(&crc.to_le_bytes());

        return Ok(PartStats {
            rows: rows as u32,
            min_ts,
            max_ts,
            symbols,
        });
    }

    // Multi-book path: deduplicate each extra Utf8 column and assign a stable
    // first-seen `book_id` to every distinct tuple of extra Utf8 values.
    let num_str_cols = string_arrays.len();
    let mut col_uniques: Vec<Vec<&str>> = Vec::with_capacity(num_str_cols);
    let mut col_row_ids: Vec<Vec<u32>> = Vec::with_capacity(num_str_cols);
    for text in &string_arrays {
        if text.is_constant() {
            col_uniques.push(vec![text.value(0)]);
            col_row_ids.push(Vec::new());
        } else {
            let mut map: HashMap<&str, u32> = HashMap::new();
            let mut uniq: Vec<&str> = Vec::new();
            let mut ids = Vec::with_capacity(rows);
            for r in 0..rows {
                let s = text.value(r);
                let id = if let Some(&id) = map.get(s) {
                    id
                } else {
                    let id = u32::try_from(uniq.len())
                        .map_err(|_| Error::LimitExceeded("unique string count exceeds u32"))?;
                    uniq.push(s);
                    map.insert(s, id);
                    id
                };
                ids.push(id);
            }
            col_uniques.push(uniq);
            col_row_ids.push(ids);
        }
    }

    let varying_cols: Vec<usize> = (0..num_str_cols)
        .filter(|&c| !col_row_ids[c].is_empty())
        .collect();
    let (num_books, row_book_ids, col_book_maps): (usize, Vec<u32>, Vec<Vec<u32>>) =
        if varying_cols.len() == 1 {
            let vc = varying_cols[0];
            let nb = col_uniques[vc].len();
            let row_ids = std::mem::take(&mut col_row_ids[vc]);
            let mut maps = vec![Vec::new(); num_str_cols];
            maps[vc] = (0..nb as u32).collect();
            (nb, row_ids, maps)
        } else {
            let mut tuple_map: HashMap<Vec<u32>, u32> = HashMap::new();
            let mut book_tuples: Vec<Vec<u32>> = Vec::new();
            let mut row_ids = Vec::with_capacity(rows);
            let mut key = vec![0u32; varying_cols.len()];
            #[allow(clippy::needless_range_loop)]
            for r in 0..rows {
                for (dst, &vc) in key.iter_mut().zip(&varying_cols) {
                    *dst = col_row_ids[vc][r];
                }
                let bid = if let Some(&id) = tuple_map.get(&key) {
                    id
                } else {
                    let id = u32::try_from(book_tuples.len())
                        .map_err(|_| Error::LimitExceeded("multi-book count exceeds u32"))?;
                    let owned = key.clone();
                    book_tuples.push(owned.clone());
                    tuple_map.insert(owned, id);
                    id
                };
                row_ids.push(bid);
            }
            let nb = book_tuples.len();
            let mut maps = vec![Vec::new(); num_str_cols];
            for (k_i, &vc) in varying_cols.iter().enumerate() {
                maps[vc] = book_tuples.iter().map(|t| t[k_i]).collect();
            }
            (nb, row_ids, maps)
        };

    // Write compact multi-book string table right after schema IPC.
    out.extend_from_slice(&(num_books as u32).to_le_bytes());
    for c in 0..num_str_cols {
        let uniq = &col_uniques[c];
        out.extend_from_slice(&(uniq.len() as u32).to_le_bytes());
        for &s in uniq {
            let slen = u32::try_from(s.len())
                .map_err(|_| Error::LimitExceeded("metadata string exceeds u32 length"))?;
            out.extend_from_slice(&slen.to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        if uniq.len() > 1 {
            let map = &col_book_maps[c];
            let is_identity =
                uniq.len() == num_books && map.iter().enumerate().all(|(i, &v)| v as usize == i);
            if is_identity {
                out.push(0);
            } else {
                out.push(1);
                let enc = encode_compact_u32(map)?;
                let elen = u32::try_from(enc.len())
                    .map_err(|_| Error::LimitExceeded("book string index exceeds u32 length"))?;
                out.extend_from_slice(&elen.to_le_bytes());
                out.extend_from_slice(&enc);
            }
        }
    }

    let symbols = layout
        .symbol_col
        .map_or_default(|pos| col_uniques[pos].iter().map(|&s| s.to_string()).collect());

    // Group consecutive rows into frames partitioned by `(book_id, ts, cts, u, seq, snap)`.
    let is_bid_at = |i: usize| match side_bool_ref {
        Some(arr) => arr.value(i),
        None => side_flags[i],
    };
    let mut frame_book_ids: Vec<u32> = Vec::new();
    let mut book_frames: Vec<Vec<Frame>> = vec![Vec::new(); num_books];
    let mut book_row_counts: Vec<usize> = vec![0; num_books];
    let mut i = 0usize;
    while i < rows {
        let start = i;
        let bid0 = row_book_ids[i];
        let ts0 = ts[i];
        let cts0 = cts[i];
        let u0 = u.map_or(0, |col| col[i]);
        let seq0 = seq.map_or(0, |col| col[i]);
        let snap0 = snap_arr.is_some_and(|a| a.value(i));
        let same = |idx: usize| {
            row_book_ids[idx] == bid0
                && ts[idx] == ts0
                && cts[idx] == cts0
                && u.is_none_or(|col| col[idx] == u0)
                && seq.is_none_or(|col| col[idx] == seq0)
                && snap_arr.is_none_or(|a| a.value(idx) == snap0)
        };
        let split = if is_bid_at(start) {
            i += 1;
            while i < rows && same(i) && is_bid_at(i) {
                i += 1;
            }
            let sp = i;
            while i < rows && same(i) && !is_bid_at(i) {
                i += 1;
            }
            sp
        } else {
            i += 1;
            while i < rows && same(i) && !is_bid_at(i) {
                i += 1;
            }
            start
        };
        let count = i - start;
        frame_book_ids.push(bid0);
        book_frames[bid0 as usize].push(Frame {
            ts: ts0 as u64,
            cts: cts0 as u64,
            u: u0 as u64,
            seq: seq0 as u64,
            snap: u8::from(snap0),
            bids: (split - start) as u32,
            asks: (i - split) as u32,
        });
        book_row_counts[bid0 as usize] += count;
    }

    // Gather per-book price/qty slices in one linear pass and build per-book grids.
    let price_input = price.as_input();
    let qty_input = qty.as_input();
    let mut books = Vec::with_capacity(num_books);
    match (price_input, qty_input) {
        (NumericInput::Float64(ps), NumericInput::Float64(qs)) => {
            let mut per_p: Vec<Vec<f64>> = book_row_counts
                .iter()
                .map(|&c| Vec::with_capacity(c))
                .collect();
            let mut per_q: Vec<Vec<f64>> = book_row_counts
                .iter()
                .map(|&c| Vec::with_capacity(c))
                .collect();
            for r in 0..rows {
                let b = row_book_ids[r] as usize;
                per_p[b].push(ps[r]);
                per_q[b].push(qs[r]);
            }
            for ((frames, bp), bq) in book_frames.into_iter().zip(per_p).zip(per_q) {
                let (p_scale, price_lo, price_step, price_span, prices) =
                    scale_book_prices_f64(&bp, scratch)?;
                let (q_scale, quantities) = scale_book_qtys_f64(&bq)?;
                books.push(MultiBookInput {
                    frames,
                    p_scale,
                    q_scale,
                    price_lo,
                    price_step,
                    price_span,
                    prices,
                    quantities,
                });
            }
        }
        (p_in, q_in) => {
            let mut per_p_f64: Vec<Vec<f64>> = Vec::new();
            let mut per_p_u64: Vec<Vec<u64>> = Vec::new();
            let p_ticks_scale = match p_in {
                NumericInput::Float64(ps) => {
                    per_p_f64 = book_row_counts
                        .iter()
                        .map(|&c| Vec::with_capacity(c))
                        .collect();
                    for r in 0..rows {
                        per_p_f64[row_book_ids[r] as usize].push(ps[r]);
                    }
                    None
                }
                NumericInput::Ticks { scale, values } => {
                    per_p_u64 = book_row_counts
                        .iter()
                        .map(|&c| Vec::with_capacity(c))
                        .collect();
                    for r in 0..rows {
                        per_p_u64[row_book_ids[r] as usize].push(values[r]);
                    }
                    Some(scale)
                }
            };
            let mut per_q_f64: Vec<Vec<f64>> = Vec::new();
            let mut per_q_u64: Vec<Vec<u64>> = Vec::new();
            let q_ticks_scale = match q_in {
                NumericInput::Float64(qs) => {
                    per_q_f64 = book_row_counts
                        .iter()
                        .map(|&c| Vec::with_capacity(c))
                        .collect();
                    for r in 0..rows {
                        per_q_f64[row_book_ids[r] as usize].push(qs[r]);
                    }
                    None
                }
                NumericInput::Ticks { scale, values } => {
                    per_q_u64 = book_row_counts
                        .iter()
                        .map(|&c| Vec::with_capacity(c))
                        .collect();
                    for r in 0..rows {
                        per_q_u64[row_book_ids[r] as usize].push(values[r]);
                    }
                    Some(scale)
                }
            };
            for (b, frames) in book_frames.into_iter().enumerate() {
                let (p_scale, price_lo, price_step, price_span, prices) = match p_ticks_scale {
                    Some(sc) => scale_book_prices_ticks(sc, &per_p_u64[b], scratch)?,
                    None => scale_book_prices_f64(&per_p_f64[b], scratch)?,
                };
                let (q_scale, quantities) = match q_ticks_scale {
                    Some(sc) => (sc, std::mem::take(&mut per_q_u64[b])),
                    None => scale_book_qtys_f64(&per_q_f64[b])?,
                };
                books.push(MultiBookInput {
                    frames,
                    p_scale,
                    q_scale,
                    price_lo,
                    price_step,
                    price_span,
                    prices,
                    quantities,
                });
            }
        }
    }

    scratch.pack_multi_body(&frame_book_ids, &books, mode, out)?;
    let crc = crc32fast::hash(out);
    out.extend_from_slice(&crc.to_le_bytes());

    Ok(PartStats {
        rows: rows as u32,
        min_ts,
        max_ts,
        symbols,
    })
}

fn parse_part_strings<'a>(
    flags: u8,
    rows: usize,
    layout: &Layout,
    body: &mut &'a [u8],
) -> Result<PartStrings<'a>> {
    if flags == 0 {
        let mut constants = Vec::with_capacity(layout.strings.len());
        for _ in &layout.strings {
            let raw = field_bytes(body)?;
            let value = str::from_utf8(raw)
                .map_err(|_| Error::corrupt("non-UTF-8 constant string in LOBP part"))?;
            constants.push(value);
        }
        return Ok(PartStrings::Single(constants));
    }

    if layout.strings.is_empty() {
        return Err(Error::corrupt(
            "multi-book LOBP part requires at least one extra Utf8 column",
        ));
    }
    let num_books = u32::from_le_bytes(take(body)?) as usize;
    if num_books < 2 || num_books > rows {
        return Err(Error::corrupt("invalid multi-book count in LOBP part"));
    }
    let mut columns = Vec::with_capacity(layout.strings.len());
    let mut has_varying = false;
    for _ in &layout.strings {
        let unique_count = u32::from_le_bytes(take(body)?) as usize;
        if unique_count == 0 || unique_count > num_books {
            return Err(Error::corrupt("invalid multi-book unique string count"));
        }
        if unique_count > 1 {
            has_varying = true;
        }
        let mut unique = Vec::with_capacity(unique_count);
        for _ in 0..unique_count {
            let raw = field_bytes(body)?;
            let value = str::from_utf8(raw)
                .map_err(|_| Error::corrupt("non-UTF-8 metadata string in multi-book LOBP part"))?;
            unique.push(value);
        }
        let map = if unique_count == 1 {
            BookColMap::Constant
        } else {
            let tag = take::<1>(body)?[0];
            match tag {
                0 => {
                    if unique_count != num_books {
                        return Err(Error::corrupt(
                            "identity book string map requires unique_count == num_books",
                        ));
                    }
                    BookColMap::Identity
                }
                1 => {
                    let raw_idx = field_bytes(body)?;
                    let idxs = decode_compact_u32(raw_idx, num_books)?;
                    if idxs.len() != num_books || idxs.iter().any(|&v| v as usize >= unique_count) {
                        return Err(Error::corrupt("invalid multi-book string index map"));
                    }
                    BookColMap::Indexed(idxs)
                }
                _ => return Err(Error::corrupt("invalid multi-book string map tag")),
            }
        };
        columns.push(BookStringCol { unique, map });
    }
    if !has_varying {
        return Err(Error::corrupt(
            "multi-book LOBP part must have at least one varying Utf8 column",
        ));
    }
    Ok(PartStrings::Multi(BookStrings { num_books, columns }))
}

fn parse_part_prefix(bytes: &[u8]) -> Result<(PartHeader, Layout, PartStrings<'_>, &[u8])> {
    let (data, crc) = bytes
        .split_last_chunk::<4>()
        .ok_or_else(|| Error::corrupt("truncated LOBP part checksum"))?;
    if crc32fast::hash(data) != u32::from_le_bytes(*crc) {
        return Err(Error::corrupt("LOBP part checksum mismatch"));
    }
    let mut body = data
        .strip_prefix(PART_MAGIC)
        .ok_or_else(|| Error::corrupt("invalid LOBP part magic"))?;
    let [version, flags, r0, r1] = take(&mut body)?;
    if version != PART_VERSION {
        return Err(Error::corrupt(format!(
            "unsupported LOBP part version {version} (expected {PART_VERSION})"
        )));
    }
    if flags & !PART_FLAG_MULTI_BOOK != 0 || r0 != 0 || r1 != 0 {
        return Err(Error::corrupt("non-zero reserved flags in lobz header"));
    }
    let rows = u32::from_le_bytes(take(&mut body)?);
    if rows == 0 || rows > i32::MAX as u32 {
        return Err(Error::corrupt("invalid lobz row count"));
    }
    let min_ts = i64::from_le_bytes(take(&mut body)?);
    let max_ts = i64::from_le_bytes(take(&mut body)?);
    if min_ts > max_ts {
        return Err(Error::corrupt("lobz header min_ts exceeds max_ts"));
    }
    let schema = Arc::new(try_schema_from_ipc_buffer(field_bytes(&mut body)?)?);
    let layout = Layout::parse(&schema)?;
    let strings = parse_part_strings(flags, rows as usize, &layout, &mut body)?;
    let symbols = strings.symbols(layout.symbol_col);
    Ok((
        PartHeader {
            flags,
            rows,
            min_ts,
            max_ts,
            schema,
            symbols,
        },
        layout,
        strings,
        body,
    ))
}

/// Parses and validates a `LOBP` v1 part header (including its CRC32 check)
/// without decoding the compressed body.
pub(crate) fn inspect_part(bytes: &[u8]) -> Result<PartHeader> {
    let (hdr, _, _, _) = parse_part_prefix(bytes)?;
    Ok(hdr)
}

pub(crate) fn decode(
    bytes: &[u8],
    max_rows: usize,
    max_bytes: usize,
    scratch: &mut Scratch,
) -> Result<(RecordBatch, PartStats)> {
    decode_filtered(bytes, max_rows, max_bytes, None, scratch)
}

pub(crate) fn decode_filtered(
    bytes: &[u8],
    max_rows: usize,
    max_bytes: usize,
    symbol: Option<&str>,
    scratch: &mut Scratch,
) -> Result<(RecordBatch, PartStats)> {
    let (hdr, layout, strings, body) = parse_part_prefix(bytes)?;
    let rows_u32 = hdr.rows;
    let rows = rows_u32 as usize;
    if rows > max_rows {
        return Err(Error::LimitExceeded(
            "LOBP part exceeds configured row limit",
        ));
    }
    if symbol.is_some() && layout.symbol_col.is_none() {
        return Err(Error::InvalidOptions(
            "cannot filter by symbol: schema has no `symbol` column",
        ));
    }
    let stats = PartStats {
        rows: rows_u32,
        min_ts: hdr.min_ts,
        max_ts: hdr.max_ts,
        symbols: hdr.symbols,
    };
    let schema = hdr.schema;
    let ty = |i: usize| schema.field(i).data_type();

    match strings {
        PartStrings::Single(constants) => {
            if let Some(target) = symbol {
                let sym_pos = layout.symbol_col.expect("checked above");
                if constants[sym_pos] != target {
                    let (header, frames) = codec::validate_body_meta(rows, body)?;
                    validate_numeric_scale(ty(layout.price), header.p_scale)?;
                    validate_numeric_scale(ty(layout.qty), header.q_scale)?;
                    let (actual_min, actual_max) = frames_ts_bounds(&frames);
                    if actual_min != hdr.min_ts || actual_max != hdr.max_ts {
                        return Err(Error::corrupt(
                            "lobz header timestamp bounds do not match decoded timestamps",
                        ));
                    }
                    return Ok((RecordBatch::new_empty(schema), stats));
                }
            }

            let mut budget = fixed_logical_bytes(&schema, rows, max_bytes)?;
            for (&i, &value) in layout.strings.iter().zip(&constants) {
                budget = take_bytes(
                    budget,
                    str_col_bytes(ty(i), rows, rows.saturating_mul(value.len()))?,
                )?;
            }

            let (header, frames) = scratch.unpack_body_raw(rows, body)?;
            validate_numeric_scale(ty(layout.price), header.p_scale)?;
            validate_numeric_scale(ty(layout.qty), header.q_scale)?;

            let (actual_min, actual_max) = frames_ts_bounds(&frames);
            if actual_min != hdr.min_ts || actual_max != hdr.max_ts {
                return Err(Error::corrupt(
                    "lobz header timestamp bounds do not match decoded timestamps",
                ));
            }

            let f = expand_frames(rows, &frames);

            let mut columns: Vec<Option<ArrayRef>> = vec![None; schema.fields().len()];
            columns[layout.ts] = Some(integer_array(ty(layout.ts), f.ts)?);
            if let Some(i) = layout.cts {
                columns[i] = Some(integer_array(ty(i), f.cts)?);
            }
            if let Some(i) = layout.u {
                columns[i] = Some(integer_array(ty(i), f.u)?);
            }
            if let Some(i) = layout.seq {
                columns[i] = Some(integer_array(ty(i), f.seq)?);
            }
            if let Some(i) = layout.snap {
                columns[i] = Some(Arc::new(BooleanArray::from(f.is_snapshot)));
            }
            columns[layout.side] = Some(if ty(layout.side) == &DataType::Boolean {
                Arc::new(BooleanArray::from(f.is_bid))
            } else {
                build_side_str_array(ty(layout.side), &f.is_bid)?
            });
            columns[layout.price] = Some(build_price_array(ty(layout.price), header, scratch)?);
            columns[layout.qty] = Some(build_qty_array(ty(layout.qty), header, scratch)?);
            for (&i, value) in layout.strings.iter().zip(constants) {
                columns[i] = Some(build_constant_str_array(ty(i), value, rows)?);
            }

            let arrays = columns
                .into_iter()
                .map(|col| col.ok_or_else(|| Error::corrupt("missing decoded column")))
                .collect::<Result<Vec<_>>>()?;
            let batch = RecordBatch::try_new(schema, arrays)?;
            Ok((batch, stats))
        }
        PartStrings::Multi(book_strings) => {
            let (frame_book_ids, books, rest) =
                codec::parse_multi_body_meta(rows, book_strings.num_books, body)?;
            let mut actual_min = i64::MAX;
            let mut actual_max = i64::MIN;
            for book in &books {
                validate_numeric_scale(ty(layout.price), book.header.p_scale)?;
                validate_numeric_scale(ty(layout.qty), book.header.q_scale)?;
                let (b_min, b_max) = frames_ts_bounds(&book.frames);
                actual_min = actual_min.min(b_min);
                actual_max = actual_max.max(b_max);
            }
            if actual_min != hdr.min_ts || actual_max != hdr.max_ts {
                return Err(Error::corrupt(
                    "lobz header timestamp bounds do not match decoded timestamps",
                ));
            }

            let book_mask = symbol.map(|target| {
                book_strings.matching_books(layout.symbol_col.expect("checked above"), target)
            });
            let out_rows: usize = books
                .iter()
                .enumerate()
                .filter(|&(b, _)| book_mask.as_ref().is_none_or(|m| m[b]))
                .map(|(_, bk)| bk.header.rows)
                .sum();
            if out_rows == 0 {
                // Still validate dictionary + rANS stream envelope fail-closed without decoding rANS.
                let _ = codec::validate_multi_body_meta(rows, book_strings.num_books, body)?;
                return Ok((RecordBatch::new_empty(schema), stats));
            }

            // Budget exact expanded bytes of output rows before allocating output arrays.
            let mut budget = fixed_logical_bytes(&schema, out_rows, max_bytes)?;
            for (&col_idx, col) in layout.strings.iter().zip(&book_strings.columns) {
                let mut total_chars = 0usize;
                for (b, bk) in books.iter().enumerate() {
                    if book_mask.as_ref().is_some_and(|m| !m[b]) {
                        continue;
                    }
                    let add = bk
                        .header
                        .rows
                        .checked_mul(col.get(b).len())
                        .ok_or(Error::LimitExceeded("decoded string buffer exceeds budget"))?;
                    total_chars = total_chars
                        .checked_add(add)
                        .ok_or(Error::LimitExceeded("decoded string column size overflow"))?;
                }
                let col_bytes = str_col_bytes(ty(col_idx), out_rows, total_chars)?;
                budget = take_bytes(budget, col_bytes)?;
            }

            let price_kind = if ty(layout.price) == &DataType::Float64 {
                MultiNumericKind::Float64
            } else {
                MultiNumericKind::Ticks
            };
            let qty_kind = if ty(layout.qty) == &DataType::Float64 {
                MultiNumericKind::Float64
            } else {
                MultiNumericKind::Ticks
            };

            let decoded = scratch.unpack_multi_body(
                &frame_book_ids,
                &books,
                rest,
                book_mask.as_deref(),
                price_kind,
                qty_kind,
            )?;

            let mut columns: Vec<Option<ArrayRef>> = vec![None; schema.fields().len()];
            columns[layout.ts] = Some(integer_array(ty(layout.ts), decoded.ts)?);
            if let Some(i) = layout.cts {
                columns[i] = Some(integer_array(ty(i), decoded.cts)?);
            }
            if let Some(i) = layout.u {
                columns[i] = Some(integer_array(ty(i), decoded.u)?);
            }
            if let Some(i) = layout.seq {
                columns[i] = Some(integer_array(ty(i), decoded.seq)?);
            }
            if let Some(i) = layout.snap {
                columns[i] = Some(Arc::new(BooleanArray::from(decoded.is_snapshot)));
            }
            columns[layout.side] = Some(if ty(layout.side) == &DataType::Boolean {
                Arc::new(BooleanArray::from(decoded.is_bid))
            } else {
                build_side_str_array(ty(layout.side), &decoded.is_bid)?
            });
            columns[layout.price] =
                Some(build_multi_numeric_array(ty(layout.price), decoded.prices)?);
            columns[layout.qty] = Some(build_multi_numeric_array(ty(layout.qty), decoded.qtys)?);
            for (&i, col) in layout.strings.iter().zip(&book_strings.columns) {
                columns[i] = Some(build_indexed_str_array(ty(i), col, &decoded.row_book_ids)?);
            }

            let arrays = columns
                .into_iter()
                .map(|col| col.ok_or_else(|| Error::corrupt("missing decoded column")))
                .collect::<Result<Vec<_>>>()?;
            let batch = RecordBatch::try_new(schema, arrays)?;
            Ok((batch, stats))
        }
    }
}

/// Streams decoded L2 events directly from one `LOBP` v1 part without allocating
/// Arrow column arrays or performing per-row `f64` divisions.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_events(
    bytes: &[u8],
    max_rows: usize,
    scratch: &mut Scratch,
    expected: Option<&PartStats>,
    expected_schema: Option<&SchemaRef>,
    min_ts: Option<i64>,
    max_ts: Option<i64>,
    symbol: Option<&str>,
    consume: impl FnMut(BookEvent) -> Result<()>,
) -> Result<(PartStats, SchemaRef)> {
    let (hdr, layout, strings, body) = parse_part_prefix(bytes)?;
    let rows = hdr.rows as usize;
    if rows > max_rows {
        return Err(Error::LimitExceeded(
            "LOBP part exceeds configured row limit",
        ));
    }
    if symbol.is_some() && layout.symbol_col.is_none() {
        return Err(Error::InvalidOptions(
            "cannot filter by symbol: schema has no `symbol` column",
        ));
    }
    let stats = PartStats {
        rows: hdr.rows,
        min_ts: hdr.min_ts,
        max_ts: hdr.max_ts,
        symbols: hdr.symbols,
    };
    if let Some(exp) = expected
        && (stats.rows != exp.rows
            || stats.min_ts != exp.min_ts
            || stats.max_ts != exp.max_ts
            || (!exp.symbols.is_empty() && stats.symbols != exp.symbols))
    {
        return Err(Error::corrupt(
            "decoded part metadata mismatches LOBZ footer",
        ));
    }
    if let Some(exp_schema) = expected_schema
        && hdr.schema.as_ref() != exp_schema.as_ref()
    {
        return Err(Error::corrupt("inconsistent schemas across LOBP parts"));
    }
    let fully_in_range =
        min_ts.is_none_or(|lo| hdr.min_ts >= lo) && max_ts.is_none_or(|hi| hdr.max_ts <= hi);
    let (eff_min, eff_max) = if fully_in_range {
        (None, None)
    } else {
        (min_ts, max_ts)
    };

    match strings {
        PartStrings::Single(constants) => {
            if let Some(target) = symbol {
                let sym_pos = layout.symbol_col.expect("checked above");
                if constants[sym_pos] != target {
                    let (header, frames) = codec::validate_body_meta(rows, body)?;
                    validate_numeric_scale(
                        hdr.schema.field(layout.price).data_type(),
                        header.p_scale,
                    )?;
                    validate_numeric_scale(
                        hdr.schema.field(layout.qty).data_type(),
                        header.q_scale,
                    )?;
                    let (actual_min, actual_max) = frames_ts_bounds(&frames);
                    if actual_min != hdr.min_ts || actual_max != hdr.max_ts {
                        return Err(Error::corrupt(
                            "lobz header timestamp bounds do not match decoded timestamps",
                        ));
                    }
                    return Ok((stats, hdr.schema));
                }
            }
            let (header, frames, body_flags, rest) = codec::parse_body_meta(rows, body)?;
            validate_numeric_scale(hdr.schema.field(layout.price).data_type(), header.p_scale)?;
            validate_numeric_scale(hdr.schema.field(layout.qty).data_type(), header.q_scale)?;
            let (actual_min, actual_max) = frames_ts_bounds(&frames);
            if actual_min != hdr.min_ts || actual_max != hdr.max_ts {
                return Err(Error::corrupt(
                    "lobz header timestamp bounds do not match decoded timestamps",
                ));
            }
            scratch.unpack_events_range(
                header, &frames, body_flags, rest, eff_min, eff_max, consume,
            )?;
            Ok((stats, hdr.schema))
        }
        PartStrings::Multi(book_strings) => {
            let (frame_book_ids, books, rest) =
                codec::parse_multi_body_meta(rows, book_strings.num_books, body)?;
            let mut actual_min = i64::MAX;
            let mut actual_max = i64::MIN;
            for book in &books {
                validate_numeric_scale(
                    hdr.schema.field(layout.price).data_type(),
                    book.header.p_scale,
                )?;
                validate_numeric_scale(
                    hdr.schema.field(layout.qty).data_type(),
                    book.header.q_scale,
                )?;
                let (b_min, b_max) = frames_ts_bounds(&book.frames);
                actual_min = actual_min.min(b_min);
                actual_max = actual_max.max(b_max);
            }
            if actual_min != hdr.min_ts || actual_max != hdr.max_ts {
                return Err(Error::corrupt(
                    "lobz header timestamp bounds do not match decoded timestamps",
                ));
            }
            let book_mask = symbol.map(|target| {
                book_strings.matching_books(layout.symbol_col.expect("checked above"), target)
            });
            if book_mask.as_ref().is_some_and(|m| !m.iter().any(|&v| v)) {
                let _ = codec::validate_multi_body_meta(rows, book_strings.num_books, body)?;
                return Ok((stats, hdr.schema));
            }
            scratch.unpack_multi_events(
                &frame_book_ids,
                &books,
                rest,
                book_mask.as_deref(),
                eff_min,
                eff_max,
                consume,
            )?;
            Ok((stats, hdr.schema))
        }
    }
}

/// Decodes and validates only the header, schema, price-grid bounds, and `Pcodec`
/// frame metadata of one `LOBP` v1 part without decoding vocabulary or `rANS`.
pub(crate) fn decode_meta(
    bytes: &[u8],
    max_rows: usize,
    symbol: Option<&str>,
) -> Result<(PartStats, SchemaRef, BookHeader, Vec<Frame>)> {
    let (hdr, layout, strings, body) = parse_part_prefix(bytes)?;
    let rows = hdr.rows as usize;
    if rows > max_rows {
        return Err(Error::LimitExceeded(
            "LOBP part exceeds configured row limit",
        ));
    }
    if symbol.is_some() && layout.symbol_col.is_none() {
        return Err(Error::InvalidOptions(
            "cannot filter by symbol: schema has no `symbol` column",
        ));
    }
    let stats = PartStats {
        rows: hdr.rows,
        min_ts: hdr.min_ts,
        max_ts: hdr.max_ts,
        symbols: hdr.symbols,
    };

    match strings {
        PartStrings::Single(constants) => {
            let (header, frames) = codec::validate_body_meta(rows, body)?;
            validate_numeric_scale(hdr.schema.field(layout.price).data_type(), header.p_scale)?;
            validate_numeric_scale(hdr.schema.field(layout.qty).data_type(), header.q_scale)?;
            let (actual_min, actual_max) = frames_ts_bounds(&frames);
            if actual_min != hdr.min_ts || actual_max != hdr.max_ts {
                return Err(Error::corrupt(
                    "lobz header timestamp bounds do not match decoded timestamps",
                ));
            }
            if let Some(target) = symbol {
                let sym_pos = layout.symbol_col.expect("checked above");
                if constants[sym_pos] != target {
                    return Ok((stats, hdr.schema, header, Vec::new()));
                }
            }
            Ok((stats, hdr.schema, header, frames))
        }
        PartStrings::Multi(book_strings) => {
            let (frame_book_ids, books) =
                codec::validate_multi_body_meta(rows, book_strings.num_books, body)?;
            let mut actual_min = i64::MAX;
            let mut actual_max = i64::MIN;
            for book in &books {
                validate_numeric_scale(
                    hdr.schema.field(layout.price).data_type(),
                    book.header.p_scale,
                )?;
                validate_numeric_scale(
                    hdr.schema.field(layout.qty).data_type(),
                    book.header.q_scale,
                )?;
                let (b_min, b_max) = frames_ts_bounds(&book.frames);
                actual_min = actual_min.min(b_min);
                actual_max = actual_max.max(b_max);
            }
            if actual_min != hdr.min_ts || actual_max != hdr.max_ts {
                return Err(Error::corrupt(
                    "lobz header timestamp bounds do not match decoded timestamps",
                ));
            }
            let book_mask = symbol.map(|target| {
                book_strings.matching_books(layout.symbol_col.expect("checked above"), target)
            });
            let mut cursors = vec![0usize; books.len()];
            let mut merged_frames = Vec::new();
            let mut merged_rows = 0usize;
            let mut first_matched: Option<usize> = None;
            for &bid in &frame_book_ids {
                let b = bid as usize;
                let k = cursors[b];
                cursors[b] = k + 1;
                if book_mask.as_ref().is_some_and(|m| !m[b]) {
                    continue;
                }
                if first_matched.is_none() {
                    first_matched = Some(b);
                }
                let f = books[b].frames[k];
                merged_rows += f.bids as usize + f.asks as usize;
                merged_frames.push(f);
            }
            let mut header = books[first_matched.unwrap_or(0)].header;
            header.rows = merged_rows;
            Ok((stats, hdr.schema, header, merged_frames))
        }
    }
}

/// Verifies every `LOBP` v1 part invariant (CRC32, header bounds, schema,
/// logical byte budget, constant/multi-book UTF-8 strings, frame metadata,
/// numeric scales and `Decimal128` precision limits, dictionary, full rANS
/// decoding, and EOF sentinels) without materializing Arrow output arrays.
/// Returns `(PartStats, SchemaRef, part_body_crc32)`.
pub(crate) fn verify_part(
    bytes: &[u8],
    max_rows: usize,
    max_bytes: usize,
    scratch: &mut Scratch,
) -> Result<(PartStats, SchemaRef, u32)> {
    let (hdr, layout, strings, body) = parse_part_prefix(bytes)?;
    let rows = hdr.rows as usize;
    if rows > max_rows {
        return Err(Error::LimitExceeded(
            "LOBP part exceeds configured row limit",
        ));
    }
    let ty = |i: usize| hdr.schema.field(i).data_type();
    let price_limit = match ty(layout.price) {
        DataType::Decimal128(precision, _) => decimal_precision_limit(*precision),
        _ => MAX_TICKS,
    };
    let qty_limit = match ty(layout.qty) {
        DataType::Decimal128(precision, _) => decimal_precision_limit(*precision),
        _ => MAX_TICKS,
    };

    match strings {
        PartStrings::Single(constants) => {
            let mut budget = fixed_logical_bytes(&hdr.schema, rows, max_bytes)?;
            for (&i, value) in layout.strings.iter().zip(&constants) {
                budget = take_bytes(
                    budget,
                    str_col_bytes(ty(i), rows, rows.saturating_mul(value.len()))?,
                )?;
            }
            let (header, frames, body_flags, rest) = codec::parse_body_meta(rows, body)?;
            validate_numeric_scale(ty(layout.price), header.p_scale)?;
            validate_numeric_scale(ty(layout.qty), header.q_scale)?;
            let (actual_min, actual_max) = frames_ts_bounds(&frames);
            if actual_min != hdr.min_ts || actual_max != hdr.max_ts {
                return Err(Error::corrupt(
                    "lobz header timestamp bounds do not match decoded timestamps",
                ));
            }
            if price_limit < MAX_TICKS || qty_limit < MAX_TICKS {
                let mut sink = codec::DecimalCheckSink {
                    price_lo: header.price_lo,
                    price_step: header.price_step,
                    price_limit,
                    qty_limit,
                };
                scratch.unpack_events_from_meta(header, &frames, body_flags, rest, &mut sink)?;
            } else {
                let mut sink = levels::NoopSink;
                scratch.unpack_events_from_meta(header, &frames, body_flags, rest, &mut sink)?;
            }
        }
        PartStrings::Multi(book_strings) => {
            let (_frame_book_ids, books, rest) =
                codec::parse_multi_body_meta(rows, book_strings.num_books, body)?;
            let mut actual_min = i64::MAX;
            let mut actual_max = i64::MIN;
            for book in &books {
                validate_numeric_scale(ty(layout.price), book.header.p_scale)?;
                validate_numeric_scale(ty(layout.qty), book.header.q_scale)?;
                let (b_min, b_max) = frames_ts_bounds(&book.frames);
                actual_min = actual_min.min(b_min);
                actual_max = actual_max.max(b_max);
            }
            if actual_min != hdr.min_ts || actual_max != hdr.max_ts {
                return Err(Error::corrupt(
                    "lobz header timestamp bounds do not match decoded timestamps",
                ));
            }
            let mut budget = fixed_logical_bytes(&hdr.schema, rows, max_bytes)?;
            for (&col_idx, col) in layout.strings.iter().zip(&book_strings.columns) {
                let mut total_chars = 0usize;
                for (b, bk) in books.iter().enumerate() {
                    let add = bk
                        .header
                        .rows
                        .checked_mul(col.get(b).len())
                        .ok_or(Error::LimitExceeded("decoded string buffer exceeds budget"))?;
                    total_chars = total_chars
                        .checked_add(add)
                        .ok_or(Error::LimitExceeded("decoded string column size overflow"))?;
                }
                let col_bytes = str_col_bytes(ty(col_idx), rows, total_chars)?;
                budget = take_bytes(budget, col_bytes)?;
            }
            scratch.verify_multi_body(&books, rest, price_limit, qty_limit)?;
        }
    }

    let part_crc = u32::from_le_bytes(
        *bytes
            .last_chunk::<4>()
            .ok_or_else(|| Error::corrupt("truncated LOBP part checksum"))?,
    );
    Ok((
        PartStats {
            rows: hdr.rows,
            min_ts: hdr.min_ts,
            max_ts: hdr.max_ts,
            symbols: hdr.symbols,
        },
        hdr.schema,
        part_crc,
    ))
}

/// Filters `batch` to rows whose primary timestamp lies within `[min_ts, max_ts]`
/// (inclusive on any specified bound).
pub(crate) fn filter_time_range(
    batch: &RecordBatch,
    min_ts: Option<i64>,
    max_ts: Option<i64>,
) -> Result<RecordBatch> {
    if min_ts.is_none() && max_ts.is_none() {
        return Ok(batch.clone());
    }
    let layout = Layout::parse(batch.schema_ref())?;
    let ts = integer_values(batch.column(layout.ts))?;
    let lo = min_ts.unwrap_or(i64::MIN);
    let hi = max_ts.unwrap_or(i64::MAX);
    if ts.is_sorted() {
        let start = ts.partition_point(|&t| t < lo);
        let end = ts.partition_point(|&t| t <= hi);
        return Ok(batch.slice(start, end.saturating_sub(start)));
    }
    if ts.iter().all(|&t| t >= lo && t <= hi) {
        return Ok(batch.clone());
    }
    let mut mask = BooleanBuilder::with_capacity(ts.len());
    for &t in ts {
        mask.append_value(t >= lo && t <= hi);
    }
    Ok(filter_record_batch(batch, &mask.finish())?)
}

pub(crate) fn check_size(batch: &RecordBatch, limit: usize) -> Result<usize> {
    let rows = batch.num_rows();
    let mut total = 0usize;
    for col in batch.columns() {
        let size = match col.data_type() {
            DataType::Int64 | DataType::UInt64 | DataType::Timestamp(..) | DataType::Float64 => {
                rows.checked_mul(8)
                    .ok_or(Error::LimitExceeded("logical column bytes overflow"))?
            }
            DataType::Decimal128(..) => rows
                .checked_mul(16)
                .ok_or(Error::LimitExceeded("logical column bytes overflow"))?,
            DataType::Boolean => rows,
            DataType::Utf8 => {
                let text = array::<StringArray>(col)?;
                let offsets = text.value_offsets();
                let chars = usize::try_from(offsets[rows] - offsets[0])
                    .map_err(|_| Error::LimitExceeded("string length overflow"))?;
                rows.checked_add(1)
                    .and_then(|n| n.checked_mul(4))
                    .and_then(|n| n.checked_add(chars))
                    .ok_or(Error::LimitExceeded("string column size overflow"))?
            }
            DataType::LargeUtf8 => {
                let text = array::<LargeStringArray>(col)?;
                let offsets = text.value_offsets();
                let chars = usize::try_from(offsets[rows] - offsets[0])
                    .map_err(|_| Error::LimitExceeded("string length overflow"))?;
                rows.checked_add(1)
                    .and_then(|n| n.checked_mul(8))
                    .and_then(|n| n.checked_add(chars))
                    .ok_or(Error::LimitExceeded("string column size overflow"))?
            }
            DataType::Utf8View => {
                let text = array::<StringViewArray>(col)?;
                let mut chars = 0usize;
                for r in 0..rows {
                    let s = text.value(r);
                    if s.len() > 12 {
                        chars = chars
                            .checked_add(s.len())
                            .ok_or(Error::LimitExceeded("string column size overflow"))?;
                    }
                }
                rows.checked_mul(16)
                    .and_then(|n| n.checked_add(chars))
                    .ok_or(Error::LimitExceeded("string column size overflow"))?
            }
            dt => {
                return Err(Error::unsupported_schema(format!(
                    "unsupported lobz column type {dt:?}"
                )));
            }
        };
        total = total
            .checked_add(size)
            .filter(|&n| n <= limit)
            .ok_or(Error::LimitExceeded("part exceeds logical byte limit"))?;
    }
    Ok(total)
}

fn take_bytes(limit: usize, size: usize) -> Result<usize> {
    limit.checked_sub(size).ok_or(Error::LimitExceeded(
        "decoded part exceeds logical byte limit",
    ))
}

fn str_col_bytes(dt: &DataType, rows: usize, total_chars: usize) -> Result<usize> {
    match dt {
        DataType::Utf8 => {
            if i32::try_from(total_chars).is_err() {
                return Err(Error::LimitExceeded(
                    "decoded string buffer exceeds i32::MAX",
                ));
            }
            rows.checked_add(1)
                .and_then(|n| n.checked_mul(4))
                .and_then(|n| n.checked_add(total_chars))
                .ok_or(Error::LimitExceeded("decoded string column size overflow"))
        }
        DataType::LargeUtf8 => rows
            .checked_add(1)
            .and_then(|n| n.checked_mul(8))
            .and_then(|n| n.checked_add(total_chars))
            .ok_or(Error::LimitExceeded("decoded string column size overflow")),
        DataType::Utf8View => rows
            .checked_mul(16)
            .and_then(|n| n.checked_add(total_chars))
            .ok_or(Error::LimitExceeded("decoded string column size overflow")),
        _ => Err(Error::unsupported_schema(format!(
            "unsupported string column type {dt:?}"
        ))),
    }
}

fn fixed_logical_bytes(schema: &Schema, rows: usize, limit: usize) -> Result<usize> {
    let mut left = limit;
    for field in schema.fields() {
        let size = match field.data_type() {
            DataType::Int64 | DataType::UInt64 | DataType::Timestamp(..) | DataType::Float64 => {
                rows.checked_mul(8)
                    .ok_or(Error::LimitExceeded("logical column size overflow"))?
            }
            DataType::Decimal128(..) => rows
                .checked_mul(16)
                .ok_or(Error::LimitExceeded("logical column size overflow"))?,
            DataType::Boolean => rows,
            dt if is_string_type(dt) && field.name() == "side" => {
                str_col_bytes(dt, rows, rows.saturating_mul(3))?
            }
            dt if is_string_type(dt) => 0,
            dt => {
                return Err(Error::unsupported_schema(format!(
                    "unsupported lobz column type {dt:?}"
                )));
            }
        };
        left = take_bytes(left, size)?;
    }
    Ok(left)
}

pub(crate) struct Layout {
    pub(crate) ts: usize,
    cts: Option<usize>,
    u: Option<usize>,
    seq: Option<usize>,
    snap: Option<usize>,
    side: usize,
    price: usize,
    qty: usize,
    strings: Vec<usize>,
    symbol_col: Option<usize>,
}

impl Layout {
    /// Recognizes normalized L2 schemas by standard column roles:
    /// - Required: primary timestamp (`ts` | `timestamp`), side (`side` Utf8 | `side_is_bid` Boolean),
    ///   price (`price` Float64/Int64/UInt64/Decimal128), quantity (`qty` | `size` | `amount`).
    /// - Optional: secondary timestamp (`cts` | `local_timestamp` | `receipt_timestamp`),
    ///   update ID (`u` | `update_id`), sequence (`seq` | `sequence_number`),
    ///   snapshot flag (`is_snapshot` Boolean), and any extra `Utf8` metadata columns
    ///   (such as `exchange`, `symbol` — either constant per part or varying for multi-book parts).
    pub(crate) fn parse(schema: &Schema) -> Result<Self> {
        let mut fields = HashMap::new();
        for (i, field) in schema.fields().iter().enumerate() {
            if fields.insert(field.name().as_str(), i).is_some() {
                return Err(Error::unsupported_schema(format!(
                    "duplicate column name `{}`",
                    field.name()
                )));
            }
        }

        let pick = |fields: &mut HashMap<&str, usize>, candidates: &[&str]| -> Option<usize> {
            for &name in candidates {
                if let Some(idx) = fields.remove(name) {
                    return Some(idx);
                }
            }
            None
        };

        let ts = pick(&mut fields, &["ts", "timestamp"]).ok_or_else(|| {
            Error::unsupported_schema("missing primary timestamp column (`ts` or `timestamp`)")
        })?;
        let cts = pick(
            &mut fields,
            &["cts", "local_timestamp", "receipt_timestamp"],
        );
        let u = pick(&mut fields, &["u", "update_id"]);
        let seq = pick(&mut fields, &["seq", "sequence_number"]);
        let snap = pick(&mut fields, &["is_snapshot"]);
        let side = pick(&mut fields, &["side", "side_is_bid"]).ok_or_else(|| {
            Error::unsupported_schema("missing side column (`side` or `side_is_bid`)")
        })?;
        let price = pick(&mut fields, &["price"])
            .ok_or_else(|| Error::unsupported_schema("missing `price` column"))?;
        let qty = pick(&mut fields, &["qty", "size", "amount"]).ok_or_else(|| {
            Error::unsupported_schema("missing quantity column (`qty`, `size`, or `amount`)")
        })?;

        let ty = |i: usize| schema.field(i).data_type();
        let is_int_or_ts = |dt: &DataType| matches!(dt, DataType::Int64 | DataType::Timestamp(..));

        if !is_int_or_ts(ty(ts))
            || cts.is_some_and(|i| !is_int_or_ts(ty(i)))
            || u.is_some_and(|i| !is_int_or_ts(ty(i)))
            || seq.is_some_and(|i| !is_int_or_ts(ty(i)))
        {
            return Err(Error::unsupported_schema(
                "timestamp and counter columns must be Int64 or Timestamp",
            ));
        }
        if snap.is_some_and(|i| ty(i) != &DataType::Boolean) {
            return Err(Error::unsupported_schema("`is_snapshot` must be Boolean"));
        }
        if schema.field(side).name() == "side" {
            if !is_string_type(ty(side)) {
                return Err(Error::unsupported_schema(format!(
                    "`side` must have type Utf8, LargeUtf8, or Utf8View (got {:?})",
                    ty(side)
                )));
            }
        } else if ty(side) != &DataType::Boolean {
            return Err(Error::unsupported_schema(format!(
                "`{}` must have type Boolean",
                schema.field(side).name()
            )));
        }
        if !is_numeric_book_type(ty(price)) || !is_numeric_book_type(ty(qty)) {
            return Err(Error::unsupported_schema(
                "`price` and quantity columns must be Float64, Int64, UInt64, or Decimal128 with scale 0..=18",
            ));
        }

        let mut strings: Vec<usize> = fields.into_values().collect();
        strings.sort_unstable();
        let mut symbol_col = None;
        for (pos, &i) in strings.iter().enumerate() {
            if !is_string_type(ty(i)) {
                return Err(Error::unsupported_schema(format!(
                    "extra column `{}` must be Utf8, LargeUtf8, or Utf8View (got {:?})",
                    schema.field(i).name(),
                    ty(i)
                )));
            }
            if schema.field(i).name() == "symbol" {
                symbol_col = Some(pos);
            }
        }

        Ok(Self {
            ts,
            cts,
            u,
            seq,
            snap,
            side,
            price,
            qty,
            strings,
            symbol_col,
        })
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn offsets_have_constant_stride_simd<S: Simd>(simd: S, offsets: &[i32], step: i32) -> bool {
    let n = S::i32s::LEN;
    let vstep = S::i32s::splat(simd, step);
    let all_mask = (1u64 << n) - 1;
    let pairs = offsets.len().saturating_sub(1);
    let mut i = 0usize;
    while i + n <= pairs {
        let a = S::i32s::from_slice(simd, &offsets[i..i + n]);
        let b = S::i32s::from_slice(simd, &offsets[i + 1..i + 1 + n]);
        if (b - a).simd_eq(vstep).to_bitmask() != all_mask {
            return false;
        }
        i += n;
    }
    offsets[i..]
        .array_windows::<2>()
        .all(|[a, b]| b - a == step)
}

fn offsets_have_constant_stride(offsets: &[i32], step: i32) -> bool {
    let level = SimdLevel::new();
    dispatch!(level, simd => offsets_have_constant_stride_simd(simd, offsets, step))
}

fn is_constant_utf8(text: &StringArray, first: &str) -> bool {
    let rows = text.len();
    if rows <= 1 {
        return true;
    }
    let step = first.len();
    let offsets = text.value_offsets();
    let base = offsets[0] as usize;
    let Ok(step_i32) = i32::try_from(step) else {
        return false;
    };
    let Some(expected_total) = rows.checked_mul(step) else {
        return false;
    };
    if (offsets[rows] as usize).saturating_sub(base) != expected_total {
        return false;
    }
    if !offsets_have_constant_stride(offsets, step_i32) {
        return false;
    }
    if step == 0 {
        return true;
    }
    let raw = &text.value_data()[base..base + expected_total];
    // Since raw[..step] == first.as_bytes() and every stride equals `step`,
    // periodicity `raw[..N - step] == raw[step..]` proves all `rows` slices equal `first`
    // in a single vectorized memcmp.
    raw[..expected_total - step] == raw[step..]
}

fn parse_side_utf8(sides: &StringArray) -> Result<Vec<bool>> {
    let rows = sides.len();
    let offsets = sides.value_offsets();
    let base = offsets[0] as usize;
    let expected_total = rows * 3;
    if (offsets[rows] as usize).saturating_sub(base) == expected_total
        && offsets_have_constant_stride(offsets, 3)
    {
        let raw = &sides.value_data()[base..base + expected_total];
        let mut out = vec![false; rows];
        for (dst, chunk) in out.iter_mut().zip(raw.as_chunks::<3>().0) {
            match chunk {
                b"bid" => *dst = true,
                b"ask" => {}
                _ => {
                    return Err(Error::invalid_input(
                        "side column must contain only \"bid\" or \"ask\"",
                    ));
                }
            }
        }
        return Ok(out);
    }
    Err(Error::invalid_input(
        "side column must contain only \"bid\" or \"ask\"",
    ))
}

fn build_side_utf8(is_bid: &[bool]) -> Result<StringArray> {
    let rows = is_bid.len();
    let offsets: Vec<i32> = (0..=rows as i32).map(|i| i * 3).collect();
    let mut values = vec![0u8; rows * 3];
    for (dst, &bid) in values.as_chunks_mut::<3>().0.iter_mut().zip(is_bid) {
        *dst = if bid { *b"bid" } else { *b"ask" };
    }
    Ok(StringArray::try_new(
        OffsetBuffer::new(ScalarBuffer::from(offsets)),
        Buffer::from_vec(values),
        None,
    )?)
}

fn build_constant_utf8(value: &str, rows: usize) -> Result<StringArray> {
    let step = value.len();
    let step_i32 = step as i32;
    let offsets: Vec<i32> = (0..=rows as i32).map(|i| i * step_i32).collect();
    let total = rows * step;
    let mut values = vec![0u8; total];
    if step > 0 && rows > 0 {
        values[..step].copy_from_slice(value.as_bytes());
        let mut filled = step;
        while filled < total {
            let copy = filled.min(total - filled);
            values.copy_within(..copy, filled);
            filled += copy;
        }
    }
    Ok(StringArray::try_new(
        OffsetBuffer::new(ScalarBuffer::from(offsets)),
        Buffer::from_vec(values),
        None,
    )?)
}

fn length(src: &mut &[u8]) -> Result<usize> {
    Ok(u32::from_le_bytes(take(src)?) as usize)
}

fn field_bytes<'a>(src: &mut &'a [u8]) -> Result<&'a [u8]> {
    let n = length(src)?;
    let (head, tail) = src
        .split_at_checked(n)
        .ok_or_else(|| Error::corrupt("truncated lobz header field"))?;
    *src = tail;
    Ok(head)
}

fn array<T: 'static>(col: &ArrayRef) -> Result<&T> {
    col.as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| Error::unsupported_schema("unexpected Arrow array type"))
}

fn integer_values(col: &ArrayRef) -> Result<&[i64]> {
    Ok(match col.data_type() {
        DataType::Int64 => array::<Int64Array>(col)?.values(),
        DataType::Timestamp(TimeUnit::Second, _) => array::<TimestampSecondArray>(col)?.values(),
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            array::<TimestampMillisecondArray>(col)?.values()
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            array::<TimestampMicrosecondArray>(col)?.values()
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            array::<TimestampNanosecondArray>(col)?.values()
        }
        dt => {
            return Err(Error::unsupported_schema(format!(
                "expected Int64 or Timestamp, got {dt:?}"
            )));
        }
    })
}

fn integer_array(dt: &DataType, values: Vec<i64>) -> Result<ArrayRef> {
    Ok(match dt {
        DataType::Int64 => Arc::new(Int64Array::from(values)),
        DataType::Timestamp(TimeUnit::Second, tz) => {
            Arc::new(TimestampSecondArray::from(values).with_timezone_opt(tz.clone()))
        }
        DataType::Timestamp(TimeUnit::Millisecond, tz) => {
            Arc::new(TimestampMillisecondArray::from(values).with_timezone_opt(tz.clone()))
        }
        DataType::Timestamp(TimeUnit::Microsecond, tz) => {
            Arc::new(TimestampMicrosecondArray::from(values).with_timezone_opt(tz.clone()))
        }
        DataType::Timestamp(TimeUnit::Nanosecond, tz) => {
            Arc::new(TimestampNanosecondArray::from(values).with_timezone_opt(tz.clone()))
        }
        _ => {
            return Err(Error::unsupported_schema(format!(
                "expected Int64 or Timestamp, got {dt:?}"
            )));
        }
    })
}

fn is_numeric_book_type(dt: &DataType) -> bool {
    match dt {
        DataType::Float64 | DataType::Int64 | DataType::UInt64 => true,
        DataType::Decimal128(precision, scale) => {
            (1..=38).contains(precision) && (0..=MAX_SCALE as i8).contains(scale)
        }
        _ => false,
    }
}

enum ExtractedNumeric<'a> {
    Float64(&'a [f64]),
    TicksRef { scale: u8, values: &'a [u64] },
    TicksOwned { scale: u8, values: Vec<u64> },
}

impl ExtractedNumeric<'_> {
    fn as_input(&self) -> NumericInput<'_> {
        match self {
            Self::Float64(values) => NumericInput::Float64(values),
            Self::TicksRef { scale, values } => NumericInput::Ticks {
                scale: *scale,
                values,
            },
            Self::TicksOwned { scale, values } => NumericInput::Ticks {
                scale: *scale,
                values,
            },
        }
    }
}

fn extract_numeric_column(col: &ArrayRef) -> Result<ExtractedNumeric<'_>> {
    match col.data_type() {
        DataType::Float64 => Ok(ExtractedNumeric::Float64(
            array::<Float64Array>(col)?.values(),
        )),
        DataType::UInt64 => {
            let values = array::<UInt64Array>(col)?.values();
            if values.iter().any(|&v| v >= MAX_TICKS) {
                return Err(Error::invalid_input(
                    "UInt64 price/quantity values must be strictly below 10^18 (MAX_TICKS)",
                ));
            }
            Ok(ExtractedNumeric::TicksRef { scale: 0, values })
        }
        DataType::Int64 => {
            let raw = array::<Int64Array>(col)?.values();
            let mut values = Vec::with_capacity(raw.len());
            for &v in raw {
                if v < 0 || (v as u64) >= MAX_TICKS {
                    return Err(Error::invalid_input(
                        "Int64 price/quantity values must be in 0..10^18",
                    ));
                }
                values.push(v as u64);
            }
            Ok(ExtractedNumeric::TicksOwned { scale: 0, values })
        }
        DataType::Decimal128(_, scale) => {
            let scale_u8 = u8::try_from(*scale)
                .ok()
                .filter(|&s| s <= MAX_SCALE)
                .ok_or_else(|| Error::unsupported_schema("Decimal128 scale must be in 0..=18"))?;
            let raw = array::<Decimal128Array>(col)?.values();
            let mut values = Vec::with_capacity(raw.len());
            for &v in raw {
                if v < 0 || v >= i128::from(MAX_TICKS) {
                    return Err(Error::invalid_input(
                        "Decimal128 price/quantity values must be non-negative and strictly below 10^18 raw ticks",
                    ));
                }
                values.push(v as u64);
            }
            Ok(ExtractedNumeric::TicksOwned {
                scale: scale_u8,
                values,
            })
        }
        dt => Err(Error::unsupported_schema(format!(
            "unsupported numeric book column type {dt:?}"
        ))),
    }
}

fn validate_numeric_scale(dt: &DataType, scale: u8) -> Result<()> {
    match dt {
        DataType::Float64 => Ok(()),
        DataType::Int64 | DataType::UInt64 => {
            if scale != 0 {
                return Err(Error::corrupt(
                    "integer price/quantity schema requires decimal scale 0",
                ));
            }
            Ok(())
        }
        DataType::Decimal128(_, schema_scale) => {
            if i16::from(scale) != i16::from(*schema_scale) {
                return Err(Error::corrupt(
                    "Decimal128 schema scale mismatches decoded block scale",
                ));
            }
            Ok(())
        }
        _ => Err(Error::unsupported_schema(format!(
            "unsupported numeric book column type {dt:?}"
        ))),
    }
}

fn decimal_precision_limit(precision: u8) -> u64 {
    if precision < 18 {
        10u64.pow(u32::from(precision))
    } else {
        MAX_TICKS
    }
}

fn build_price_array(dt: &DataType, header: BookHeader, scratch: &Scratch) -> Result<ArrayRef> {
    let raw = scratch.raw_prices();
    match dt {
        DataType::Float64 => Ok(Arc::new(Float64Array::from(
            scratch.decode_prices_f64(header),
        ))),
        DataType::Int64 => {
            let values: Vec<i64> = raw
                .iter()
                .map(|&idx| (header.price_lo + header.price_step * u64::from(idx)) as i64)
                .collect();
            Ok(Arc::new(Int64Array::from(values)))
        }
        DataType::UInt64 => {
            let values: Vec<u64> = raw
                .iter()
                .map(|&idx| header.price_lo + header.price_step * u64::from(idx))
                .collect();
            Ok(Arc::new(UInt64Array::from(values)))
        }
        DataType::Decimal128(precision, scale) => {
            let limit = decimal_precision_limit(*precision);
            let mut values = Vec::with_capacity(raw.len());
            for &idx in raw {
                let tick = header.price_lo + header.price_step * u64::from(idx);
                if tick >= limit {
                    return Err(Error::corrupt("decoded price exceeds Decimal128 precision"));
                }
                values.push(i128::from(tick));
            }
            Ok(Arc::new(
                Decimal128Array::from(values).with_precision_and_scale(*precision, *scale)?,
            ))
        }
        _ => Err(Error::unsupported_schema(format!(
            "unsupported price column type {dt:?}"
        ))),
    }
}

fn build_qty_array(dt: &DataType, header: BookHeader, scratch: &Scratch) -> Result<ArrayRef> {
    let raw = scratch.raw_quantities();
    match dt {
        DataType::Float64 => Ok(Arc::new(Float64Array::from(
            scratch.decode_qtys_f64(header),
        ))),
        DataType::Int64 => {
            let values: Vec<i64> = raw.iter().map(|&q| q as i64).collect();
            Ok(Arc::new(Int64Array::from(values)))
        }
        DataType::UInt64 => Ok(Arc::new(UInt64Array::from(raw.to_vec()))),
        DataType::Decimal128(precision, scale) => {
            let limit = decimal_precision_limit(*precision);
            let mut values = Vec::with_capacity(raw.len());
            for &q in raw {
                if q >= limit {
                    return Err(Error::corrupt(
                        "decoded quantity exceeds Decimal128 precision",
                    ));
                }
                values.push(i128::from(q));
            }
            Ok(Arc::new(
                Decimal128Array::from(values).with_precision_and_scale(*precision, *scale)?,
            ))
        }
        _ => Err(Error::unsupported_schema(format!(
            "unsupported quantity column type {dt:?}"
        ))),
    }
}

fn build_multi_numeric_array(dt: &DataType, buf: MultiNumericBuf) -> Result<ArrayRef> {
    match (dt, buf) {
        (DataType::Float64, MultiNumericBuf::Float64(values)) => {
            Ok(Arc::new(Float64Array::from(values)))
        }
        (DataType::Int64, MultiNumericBuf::Ticks(values)) => Ok(Arc::new(Int64Array::from(
            values.into_iter().map(|v| v as i64).collect::<Vec<_>>(),
        ))),
        (DataType::UInt64, MultiNumericBuf::Ticks(values)) => {
            Ok(Arc::new(UInt64Array::from(values)))
        }
        (DataType::Decimal128(precision, scale), MultiNumericBuf::Ticks(values)) => {
            let limit = decimal_precision_limit(*precision);
            let mut out = Vec::with_capacity(values.len());
            for v in values {
                if v >= limit {
                    return Err(Error::corrupt("decoded value exceeds Decimal128 precision"));
                }
                out.push(i128::from(v));
            }
            Ok(Arc::new(
                Decimal128Array::from(out).with_precision_and_scale(*precision, *scale)?,
            ))
        }
        _ => Err(Error::unsupported_schema(format!(
            "unsupported numeric book column type {dt:?}"
        ))),
    }
}

fn build_indexed_utf8(col: &BookStringCol<'_>, row_book_ids: &[u32]) -> Result<StringArray> {
    if matches!(col.map, BookColMap::Constant) {
        return build_constant_utf8(col.unique[0], row_book_ids.len());
    }
    let rows = row_book_ids.len();
    let mut total_bytes = 0usize;
    for &bid in row_book_ids {
        total_bytes += col.get(bid as usize).len();
    }
    let mut offsets = Vec::with_capacity(rows + 1);
    let mut values = Vec::with_capacity(total_bytes);
    let mut off = 0i32;
    offsets.push(0);
    for &bid in row_book_ids {
        let s = col.get(bid as usize);
        values.extend_from_slice(s.as_bytes());
        off += s.len() as i32;
        offsets.push(off);
    }
    Ok(StringArray::try_new(
        OffsetBuffer::new(ScalarBuffer::from(offsets)),
        Buffer::from_vec(values),
        None,
    )?)
}

fn is_string_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    )
}

enum StrCol<'a> {
    Utf8(&'a StringArray),
    LargeUtf8(&'a LargeStringArray),
    Utf8View(&'a StringViewArray),
}

impl<'a> StrCol<'a> {
    fn from_array(col: &'a ArrayRef) -> Result<Self> {
        match col.data_type() {
            DataType::Utf8 => Ok(Self::Utf8(array::<StringArray>(col)?)),
            DataType::LargeUtf8 => Ok(Self::LargeUtf8(array::<LargeStringArray>(col)?)),
            DataType::Utf8View => Ok(Self::Utf8View(array::<StringViewArray>(col)?)),
            dt => Err(Error::unsupported_schema(format!(
                "expected Utf8, LargeUtf8, or Utf8View, got {dt:?}"
            ))),
        }
    }

    #[inline]
    fn value(&self, i: usize) -> &'a str {
        match self {
            Self::Utf8(a) => a.value(i),
            Self::LargeUtf8(a) => a.value(i),
            Self::Utf8View(a) => a.value(i),
        }
    }

    fn is_constant(&self) -> bool {
        match self {
            Self::Utf8(a) => is_constant_utf8(a, a.value(0)),
            Self::LargeUtf8(a) => {
                let first = a.value(0);
                (1..a.len()).all(|i| a.value(i) == first)
            }
            Self::Utf8View(a) => {
                let first = a.value(0);
                (1..a.len()).all(|i| a.value(i) == first)
            }
        }
    }
}

fn parse_side_str(col: &ArrayRef) -> Result<Vec<bool>> {
    match col.data_type() {
        DataType::Utf8 => parse_side_utf8(array::<StringArray>(col)?),
        DataType::LargeUtf8 | DataType::Utf8View => {
            let text = StrCol::from_array(col)?;
            let rows = col.len();
            let mut out = Vec::with_capacity(rows);
            for i in 0..rows {
                match text.value(i) {
                    "bid" => out.push(true),
                    "ask" => out.push(false),
                    _ => {
                        return Err(Error::invalid_input(
                            "side column must contain only \"bid\" or \"ask\"",
                        ));
                    }
                }
            }
            Ok(out)
        }
        dt => Err(Error::unsupported_schema(format!(
            "`side` must be Utf8, LargeUtf8, or Utf8View (got {dt:?})"
        ))),
    }
}

fn build_side_str_array(dt: &DataType, is_bid: &[bool]) -> Result<ArrayRef> {
    match dt {
        DataType::Utf8 => Ok(Arc::new(build_side_utf8(is_bid)?)),
        DataType::LargeUtf8 => {
            let rows = is_bid.len();
            let mut offsets = Vec::with_capacity(rows + 1);
            let mut off = 0i64;
            offsets.push(0);
            for _ in 0..rows {
                off += 3;
                offsets.push(off);
            }
            let mut values = vec![0u8; rows * 3];
            for (dst, &bid) in values.as_chunks_mut::<3>().0.iter_mut().zip(is_bid) {
                *dst = if bid { *b"bid" } else { *b"ask" };
            }
            Ok(Arc::new(LargeStringArray::try_new(
                OffsetBuffer::new(ScalarBuffer::from(offsets)),
                Buffer::from_vec(values),
                None,
            )?))
        }
        DataType::Utf8View => {
            let mut builder = StringViewBuilder::with_capacity(is_bid.len());
            for &bid in is_bid {
                builder.append_value(if bid { "bid" } else { "ask" });
            }
            Ok(Arc::new(builder.finish()))
        }
        _ => Err(Error::unsupported_schema(format!(
            "unsupported side string type {dt:?}"
        ))),
    }
}

fn build_constant_str_array(dt: &DataType, value: &str, rows: usize) -> Result<ArrayRef> {
    match dt {
        DataType::Utf8 => Ok(Arc::new(build_constant_utf8(value, rows)?)),
        DataType::LargeUtf8 => {
            let step = value.len();
            let step_i64 = step as i64;
            let mut offsets = Vec::with_capacity(rows + 1);
            let mut off = 0i64;
            offsets.push(0);
            for _ in 0..rows {
                off += step_i64;
                offsets.push(off);
            }
            let total = rows * step;
            let mut values = vec![0u8; total];
            if step > 0 && rows > 0 {
                values[..step].copy_from_slice(value.as_bytes());
                let mut filled = step;
                while filled < total {
                    let copy = filled.min(total - filled);
                    values.copy_within(..copy, filled);
                    filled += copy;
                }
            }
            Ok(Arc::new(LargeStringArray::try_new(
                OffsetBuffer::new(ScalarBuffer::from(offsets)),
                Buffer::from_vec(values),
                None,
            )?))
        }
        DataType::Utf8View => {
            let mut builder = StringViewBuilder::with_capacity(rows);
            for _ in 0..rows {
                builder.append_value(value);
            }
            Ok(Arc::new(builder.finish()))
        }
        _ => Err(Error::unsupported_schema(format!(
            "unsupported string column type {dt:?}"
        ))),
    }
}

fn build_indexed_str_array(
    dt: &DataType,
    col: &BookStringCol<'_>,
    row_book_ids: &[u32],
) -> Result<ArrayRef> {
    match dt {
        DataType::Utf8 => Ok(Arc::new(build_indexed_utf8(col, row_book_ids)?)),
        DataType::LargeUtf8 => {
            if matches!(col.map, BookColMap::Constant) {
                return build_constant_str_array(dt, col.unique[0], row_book_ids.len());
            }
            let rows = row_book_ids.len();
            let mut total_bytes = 0usize;
            for &bid in row_book_ids {
                total_bytes += col.get(bid as usize).len();
            }
            let mut offsets = Vec::with_capacity(rows + 1);
            let mut values = Vec::with_capacity(total_bytes);
            let mut off = 0i64;
            offsets.push(0);
            for &bid in row_book_ids {
                let s = col.get(bid as usize);
                values.extend_from_slice(s.as_bytes());
                off += s.len() as i64;
                offsets.push(off);
            }
            Ok(Arc::new(LargeStringArray::try_new(
                OffsetBuffer::new(ScalarBuffer::from(offsets)),
                Buffer::from_vec(values),
                None,
            )?))
        }
        DataType::Utf8View => {
            let mut builder = StringViewBuilder::with_capacity(row_book_ids.len());
            for &bid in row_book_ids {
                builder.append_value(col.get(bid as usize));
            }
            Ok(Arc::new(builder.finish()))
        }
        _ => Err(Error::unsupported_schema(format!(
            "unsupported string column type {dt:?}"
        ))),
    }
}
