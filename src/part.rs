//! Versioned `LOBP` v1 part framing for Apache Arrow `RecordBatch` tables.

use crate::{
    codec::{
        self, BookEvent, BookHeader, EncodeMode, Frame, RawInput, Scratch, frames_ts_bounds, take,
    },
    error::{Error, Result},
    levels,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray, builder::BooleanBuilder,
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

/// Metadata extracted from a `LOBP` v1 part header without decoding its payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PartHeader {
    pub(crate) rows: u32,
    pub(crate) min_ts: i64,
    pub(crate) max_ts: i64,
    pub(crate) schema: SchemaRef,
}

/// Summary returned by [`encode`] so container writers can build the seekable footer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PartStats {
    pub(crate) rows: u32,
    pub(crate) min_ts: i64,
    pub(crate) max_ts: i64,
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

    let options = IpcWriteOptions::try_new(8, false, MetadataVersion::V5)?;
    let ipc = IpcDataGenerator::default().schema_to_bytes_with_dictionary_tracker(
        schema,
        &mut DictionaryTracker::new(true),
        &options,
    );

    out.extend_from_slice(PART_MAGIC);
    out.extend_from_slice(&[PART_VERSION, 0, 0, 0]);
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

    for &i in &layout.constants {
        let text = array::<StringArray>(batch.column(i))?;
        let first = text.value(0);
        if !is_constant_utf8(text, first) {
            return Err(Error::invalid_input(format!(
                "column `{}` must contain a single constant string per LOBP part",
                schema.field(i).name()
            )));
        }
        let slen = u32::try_from(first.len())
            .map_err(|_| Error::LimitExceeded("constant string exceeds u32 length"))?;
        out.extend_from_slice(&slen.to_le_bytes());
        out.extend_from_slice(first.as_bytes());
    }

    let side_bool_ref: Option<&BooleanArray>;
    let side_flags: Vec<bool>;
    if batch.column(layout.side).data_type() == &DataType::Boolean {
        side_bool_ref = Some(array::<BooleanArray>(batch.column(layout.side))?);
        side_flags = Vec::new();
    } else {
        side_bool_ref = None;
        let sides = array::<StringArray>(batch.column(layout.side))?;
        side_flags = parse_side_utf8(sides)?;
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
    let price = array::<Float64Array>(batch.column(layout.price))?.values();
    let qty = array::<Float64Array>(batch.column(layout.qty))?.values();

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
        price,
        qty,
    };
    scratch.pack_body(&raw, mode, out)?;
    let crc = crc32fast::hash(out);
    out.extend_from_slice(&crc.to_le_bytes());

    Ok(PartStats {
        rows: rows as u32,
        min_ts,
        max_ts,
    })
}

fn parse_part_prefix(bytes: &[u8]) -> Result<(PartHeader, Layout, &[u8])> {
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
    if flags != 0 || r0 != 0 || r1 != 0 {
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
    Ok((
        PartHeader {
            rows,
            min_ts,
            max_ts,
            schema,
        },
        layout,
        body,
    ))
}

/// Parses and validates a `LOBP` v1 part header (including its CRC32 check)
/// without decoding the compressed body.
pub(crate) fn inspect_part(bytes: &[u8]) -> Result<PartHeader> {
    let (hdr, _, _) = parse_part_prefix(bytes)?;
    Ok(hdr)
}

pub(crate) fn decode(
    bytes: &[u8],
    max_rows: usize,
    max_bytes: usize,
    scratch: &mut Scratch,
) -> Result<(RecordBatch, PartStats)> {
    let (hdr, layout, mut body) = parse_part_prefix(bytes)?;
    let rows_u32 = hdr.rows;
    let rows = rows_u32 as usize;
    if rows > max_rows {
        return Err(Error::LimitExceeded(
            "LOBP part exceeds configured row limit",
        ));
    }
    let (min_ts, max_ts, schema) = (hdr.min_ts, hdr.max_ts, hdr.schema);

    // Account for expanded strings before allocating the output or decoding payload.
    let mut budget = fixed_logical_bytes(&schema, rows, max_bytes)?;
    let mut constants = Vec::with_capacity(layout.constants.len());
    for _ in &layout.constants {
        let raw = field_bytes(&mut body)?;
        let value = str::from_utf8(raw)
            .map_err(|_| Error::corrupt("non-UTF-8 constant string in LOBP part"))?;
        budget = take_bytes(budget, string_column_bytes(rows, value.len())?)?;
        constants.push(value);
    }

    let decoded = scratch.unpack_body(rows, body)?;

    // Verify header min_ts/max_ts accurately reflect decoded timestamps.
    let mut actual_min = i64::MAX;
    let mut actual_max = i64::MIN;
    for &t in &decoded.ts {
        actual_min = actual_min.min(t);
        actual_max = actual_max.max(t);
    }
    if actual_min != min_ts || actual_max != max_ts {
        return Err(Error::corrupt(
            "lobz header timestamp bounds do not match decoded timestamps",
        ));
    }

    let mut columns: Vec<Option<ArrayRef>> = vec![None; schema.fields().len()];
    let ty = |i: usize| schema.field(i).data_type();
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
        Arc::new(build_side_utf8(&decoded.is_bid)?)
    });
    columns[layout.price] = Some(Arc::new(Float64Array::from(decoded.price)));
    columns[layout.qty] = Some(Arc::new(Float64Array::from(decoded.qty)));
    for (&i, value) in layout.constants.iter().zip(constants) {
        columns[i] = Some(Arc::new(build_constant_utf8(value, rows)?));
    }

    let arrays = columns
        .into_iter()
        .map(|col| col.ok_or_else(|| Error::corrupt("missing decoded column")))
        .collect::<Result<Vec<_>>>()?;
    let batch = RecordBatch::try_new(schema, arrays)?;
    Ok((
        batch,
        PartStats {
            rows: rows_u32,
            min_ts,
            max_ts,
        },
    ))
}

/// Streams decoded L2 events directly from one `LOBP` v1 part without allocating
/// Arrow column arrays or performing per-row `f64` divisions.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_events(
    bytes: &[u8],
    max_rows: usize,
    scratch: &mut Scratch,
    expected: Option<PartStats>,
    expected_schema: Option<&SchemaRef>,
    min_ts: Option<i64>,
    max_ts: Option<i64>,
    consume: impl FnMut(BookEvent) -> Result<()>,
) -> Result<(PartStats, SchemaRef)> {
    let (hdr, layout, mut body) = parse_part_prefix(bytes)?;
    let rows = hdr.rows as usize;
    if rows > max_rows {
        return Err(Error::LimitExceeded(
            "LOBP part exceeds configured row limit",
        ));
    }
    let stats = PartStats {
        rows: hdr.rows,
        min_ts: hdr.min_ts,
        max_ts: hdr.max_ts,
    };
    if let Some(exp) = expected
        && stats != exp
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
    for _ in &layout.constants {
        let raw = field_bytes(&mut body)?;
        let _ = std::str::from_utf8(raw)
            .map_err(|_| Error::corrupt("non-UTF-8 constant string in LOBP part"))?;
    }
    let (header, frames, rest) = codec::parse_body_meta(rows, body)?;
    let (actual_min, actual_max) = frames_ts_bounds(&frames);
    if actual_min != hdr.min_ts || actual_max != hdr.max_ts {
        return Err(Error::corrupt(
            "lobz header timestamp bounds do not match decoded timestamps",
        ));
    }
    let fully_in_range =
        min_ts.is_none_or(|lo| hdr.min_ts >= lo) && max_ts.is_none_or(|hi| hdr.max_ts <= hi);
    let (eff_min, eff_max) = if fully_in_range {
        (None, None)
    } else {
        (min_ts, max_ts)
    };
    scratch.unpack_events_range(header, &frames, rest, eff_min, eff_max, consume)?;
    Ok((stats, hdr.schema))
}

/// Decodes and validates only the header, schema, price-grid bounds, and `Pcodec`
/// frame metadata of one `LOBP` v1 part without decoding vocabulary or `rANS`.
pub(crate) fn decode_meta(
    bytes: &[u8],
    max_rows: usize,
) -> Result<(PartStats, SchemaRef, BookHeader, Vec<Frame>)> {
    let (hdr, layout, mut body) = parse_part_prefix(bytes)?;
    let rows = hdr.rows as usize;
    if rows > max_rows {
        return Err(Error::LimitExceeded(
            "LOBP part exceeds configured row limit",
        ));
    }
    for _ in &layout.constants {
        let raw = field_bytes(&mut body)?;
        let _ = std::str::from_utf8(raw)
            .map_err(|_| Error::corrupt("non-UTF-8 constant string in LOBP part"))?;
    }
    let (header, frames) = codec::validate_body_meta(rows, body)?;
    let (actual_min, actual_max) = frames_ts_bounds(&frames);
    if actual_min != hdr.min_ts || actual_max != hdr.max_ts {
        return Err(Error::corrupt(
            "lobz header timestamp bounds do not match decoded timestamps",
        ));
    }
    Ok((
        PartStats {
            rows: hdr.rows,
            min_ts: hdr.min_ts,
            max_ts: hdr.max_ts,
        },
        hdr.schema,
        header,
        frames,
    ))
}

/// Verifies every `LOBP` v1 part invariant (CRC32, header bounds, schema,
/// logical byte budget, constant UTF-8 strings, frame metadata, dictionary,
/// full rANS decoding, and EOF sentinels) without materializing Arrow output
/// arrays. Returns `(PartStats, SchemaRef, part_body_crc32)`.
pub(crate) fn verify_part(
    bytes: &[u8],
    max_rows: usize,
    max_bytes: usize,
    scratch: &mut Scratch,
) -> Result<(PartStats, SchemaRef, u32)> {
    let (hdr, layout, mut body) = parse_part_prefix(bytes)?;
    let rows = hdr.rows as usize;
    if rows > max_rows {
        return Err(Error::LimitExceeded(
            "LOBP part exceeds configured row limit",
        ));
    }
    let mut budget = fixed_logical_bytes(&hdr.schema, rows, max_bytes)?;
    for _ in &layout.constants {
        let raw = field_bytes(&mut body)?;
        let value = str::from_utf8(raw)
            .map_err(|_| Error::corrupt("non-UTF-8 constant string in LOBP part"))?;
        budget = take_bytes(budget, string_column_bytes(rows, value.len())?)?;
    }
    let (header, frames, rest) = codec::parse_body_meta(rows, body)?;
    let (actual_min, actual_max) = frames_ts_bounds(&frames);
    if actual_min != hdr.min_ts || actual_max != hdr.max_ts {
        return Err(Error::corrupt(
            "lobz header timestamp bounds do not match decoded timestamps",
        ));
    }
    let mut sink = levels::NoopSink;
    scratch.unpack_events_from_meta(header, &frames, rest, &mut sink)?;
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
            DataType::Int64 | DataType::Timestamp(..) | DataType::Float64 => rows
                .checked_mul(8)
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

fn string_column_bytes(rows: usize, bytes_per_row: usize) -> Result<usize> {
    let chars = rows
        .checked_mul(bytes_per_row)
        .filter(|&n| i32::try_from(n).is_ok())
        .ok_or(Error::LimitExceeded(
            "decoded string buffer exceeds i32::MAX",
        ))?;
    rows.checked_add(1)
        .and_then(|n| n.checked_mul(4))
        .and_then(|n| n.checked_add(chars))
        .ok_or(Error::LimitExceeded("decoded string column size overflow"))
}

fn fixed_logical_bytes(schema: &Schema, rows: usize, limit: usize) -> Result<usize> {
    let mut left = limit;
    for field in schema.fields() {
        let size = match field.data_type() {
            DataType::Int64 | DataType::Timestamp(..) | DataType::Float64 => rows
                .checked_mul(8)
                .ok_or(Error::LimitExceeded("logical column size overflow"))?,
            DataType::Boolean => rows,
            DataType::Utf8 if field.name() == "side" => string_column_bytes(rows, 3)?,
            DataType::Utf8 => 0,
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
    constants: Vec<usize>,
}

impl Layout {
    /// Recognizes normalized L2 schemas by standard column roles:
    /// - Required: primary timestamp (`ts` | `timestamp`), side (`side` Utf8 | `side_is_bid` Boolean),
    ///   price (`price` Float64), quantity (`qty` | `size` | `amount` Float64).
    /// - Optional: secondary timestamp (`cts` | `local_timestamp` | `receipt_timestamp`),
    ///   update ID (`u` | `update_id`), sequence (`seq` | `sequence_number`),
    ///   snapshot flag (`is_snapshot` Boolean), and any constant `Utf8` metadata columns
    ///   (such as `exchange`, `symbol`).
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
        let expected_side = if schema.field(side).name() == "side" {
            DataType::Utf8
        } else {
            DataType::Boolean
        };
        if ty(side) != &expected_side {
            return Err(Error::unsupported_schema(format!(
                "`{}` must have type {expected_side:?}",
                schema.field(side).name()
            )));
        }
        if ty(price) != &DataType::Float64 || ty(qty) != &DataType::Float64 {
            return Err(Error::unsupported_schema(
                "`price` and quantity columns must be Float64",
            ));
        }

        let mut constants: Vec<usize> = fields.into_values().collect();
        constants.sort_unstable();
        for &i in &constants {
            if ty(i) != &DataType::Utf8 {
                return Err(Error::unsupported_schema(format!(
                    "extra column `{}` must be constant Utf8 (got {:?})",
                    schema.field(i).name(),
                    ty(i)
                )));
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
            constants,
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
