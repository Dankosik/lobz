//! Compact columnar side-column and optional-core nullability encoding for
//! `LOBP` v1 parts (`PART_FLAG_SIDE_COLUMNS`).

use crate::{
    codec::{
        decode_book_order, decode_compact_u32, encode_book_order, encode_compact_u32, read_pco,
        read_varint, take, write_varint,
    },
    error::{Error, Result},
    part::{str_col_bytes, take_bytes},
};
use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, Decimal128Array, Float32Array, Float64Array,
    Int8Array, Int16Array, Int32Array, Int64Array, LargeStringArray, PrimitiveArray, RecordBatch,
    StringArray, StringViewArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array,
    UInt64Array,
    builder::StringViewBuilder,
    types::{
        ArrowPrimitiveType, Decimal128Type, Float32Type, Float64Type, Int8Type, Int16Type,
        Int32Type, Int64Type, TimestampMicrosecondType, TimestampMillisecondType,
        TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type, UInt32Type,
        UInt64Type, validate_decimal_precision_and_scale,
    },
};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::{DataType, Schema, TimeUnit};
use pco::{data_types::Number, standalone::FileDecompressor};
use std::{collections::HashMap, sync::Arc};

const CORE_NULL_CTS: u8 = 1 << 0;
const CORE_NULL_U: u8 = 1 << 1;
const CORE_NULL_SEQ: u8 = 1 << 2;
const CORE_NULL_SNAP: u8 = 1 << 3;
const CORE_NULL_KNOWN: u8 = CORE_NULL_CTS | CORE_NULL_U | CORE_NULL_SEQ | CORE_NULL_SNAP;

#[derive(Clone, Copy, Debug)]
pub(crate) struct CoreNullCols {
    pub(crate) cts: Option<usize>,
    pub(crate) u: Option<usize>,
    pub(crate) seq: Option<usize>,
    pub(crate) snap: Option<usize>,
}

#[derive(Default)]
pub(crate) struct CoreNullBuffers {
    pub(crate) cts: Option<NullBuffer>,
    pub(crate) u: Option<NullBuffer>,
    pub(crate) seq: Option<NullBuffer>,
    pub(crate) snap: Option<NullBuffer>,
}

/// Compact 1-bit-per-row selection mask for symbol-filtered multi-book side
/// column decoding, bounded upfront by `max_bytes`.
pub(crate) struct RowMask {
    bits: Vec<u8>,
    len: usize,
}

impl RowMask {
    pub(crate) fn new_within(rows: usize, limit: usize) -> Result<Self> {
        let byte_len = rows.div_ceil(8);
        if byte_len > limit {
            return Err(Error::LimitExceeded(
                "row selection mask exceeds max_bytes budget",
            ));
        }
        Ok(Self {
            bits: vec![0u8; byte_len],
            len: rows,
        })
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn set_range(&mut self, start: usize, len: usize) {
        if len > 0 {
            set_bit_range(&mut self.bits, start, len);
        }
    }

    #[inline]
    pub(crate) fn is_set(&self, r: usize) -> bool {
        (self.bits[r / 8] >> (r % 8)) & 1 != 0
    }
}

pub(crate) fn is_side_column_type(dt: &DataType) -> bool {
    match dt {
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float32
        | DataType::Float64
        | DataType::Boolean
        | DataType::Timestamp(
            TimeUnit::Second | TimeUnit::Millisecond | TimeUnit::Microsecond | TimeUnit::Nanosecond,
            _,
        )
        | DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Binary => true,
        DataType::Decimal128(p, s) => {
            validate_decimal_precision_and_scale::<Decimal128Type>(*p, *s).is_ok()
        }
        _ => false,
    }
}

pub(crate) fn binary_col_bytes(rows: usize, total_bytes: usize) -> Result<usize> {
    if i32::try_from(total_bytes).is_err() {
        return Err(Error::LimitExceeded(
            "decoded binary buffer exceeds i32::MAX",
        ));
    }
    rows.checked_add(1)
        .and_then(|n| n.checked_mul(4))
        .and_then(|n| n.checked_add(total_bytes))
        .ok_or(Error::LimitExceeded("decoded binary column size overflow"))
}

pub(crate) fn compute_core_null_mask(batch: &RecordBatch, core: CoreNullCols) -> u8 {
    let mut mask = 0u8;
    if core.cts.is_some_and(|i| batch.column(i).null_count() > 0) {
        mask |= CORE_NULL_CTS;
    }
    if core.u.is_some_and(|i| batch.column(i).null_count() > 0) {
        mask |= CORE_NULL_U;
    }
    if core.seq.is_some_and(|i| batch.column(i).null_count() > 0) {
        mask |= CORE_NULL_SEQ;
    }
    if core.snap.is_some_and(|i| batch.column(i).null_count() > 0) {
        mask |= CORE_NULL_SNAP;
    }
    mask
}

/// Encodes `side_len: u32 LE` + `side_bytes` into `out` when either
/// `core_null_mask != 0` or `!side_cols.is_empty()`.
pub(crate) fn encode(
    batch: &RecordBatch,
    core: CoreNullCols,
    core_null_mask: u8,
    side_cols: &[usize],
    out: &mut Vec<u8>,
) -> Result<()> {
    debug_assert!(core_null_mask != 0 || !side_cols.is_empty());
    let mut buf = Vec::new();
    buf.push(core_null_mask);

    for (bit, col_opt) in [
        (CORE_NULL_CTS, core.cts),
        (CORE_NULL_U, core.u),
        (CORE_NULL_SEQ, core.seq),
        (CORE_NULL_SNAP, core.snap),
    ] {
        if core_null_mask & bit != 0 {
            let idx = col_opt.expect("core_null_mask bit implies column exists");
            let _ = encode_validity(batch.column(idx), false, &mut buf)?;
        }
    }

    for &col_idx in side_cols {
        let col = batch.column(col_idx);
        let non_null = encode_validity(col, true, &mut buf)?;
        if non_null > 0 {
            encode_value_payload(col, non_null, &mut buf)?;
        }
    }

    let side_len = u32::try_from(buf.len())
        .map_err(|_| Error::LimitExceeded("side columns payload exceeds u32 length"))?;
    out.extend_from_slice(&side_len.to_le_bytes());
    out.extend_from_slice(&buf);
    Ok(())
}

/// Decodes and validates `side_bytes`, materializing optional core `NullBuffer`s
/// and side column arrays for either all `rows` (`row_keep.is_none()`) or only
/// the `out_rows` rows where `row_keep` is set.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode(
    mut src: &[u8],
    rows: usize,
    schema: &Schema,
    core: CoreNullCols,
    side_cols: &[usize],
    row_keep: Option<&RowMask>,
    out_rows: usize,
    budget: &mut usize,
    scratch_limit: usize,
) -> Result<(CoreNullBuffers, Vec<ArrayRef>)> {
    let core_null_mask = validate_core_null_mask(&mut src, core, side_cols)?;
    let mut core_nulls = CoreNullBuffers::default();

    for (bit, col_opt, dst) in [
        (CORE_NULL_CTS, core.cts, &mut core_nulls.cts),
        (CORE_NULL_U, core.u, &mut core_nulls.u),
        (CORE_NULL_SEQ, core.seq, &mut core_nulls.seq),
        (CORE_NULL_SNAP, core.snap, &mut core_nulls.snap),
    ] {
        if core_null_mask & bit != 0 {
            let col_idx = col_opt.expect("validated above");
            if !schema.field(col_idx).is_nullable() {
                return Err(Error::corrupt(
                    "null validity bitmap present for non-nullable core column",
                ));
            }
            let validity = decode_validity(&mut src, rows, false, scratch_limit)?;
            let (nulls, out_non_null) = validity.project(rows, row_keep, out_rows);
            if out_non_null < out_rows {
                *budget = take_bytes(*budget, out_rows.div_ceil(8))?;
            }
            *dst = nulls;
        }
    }

    let mut arrays = Vec::with_capacity(side_cols.len());
    for &col_idx in side_cols {
        let field = schema.field(col_idx);
        let dt = field.data_type();
        let validity = decode_validity(&mut src, rows, true, scratch_limit)?;
        let n = validity.non_null_count(rows);
        if n < rows && !field.is_nullable() {
            return Err(Error::corrupt(
                "null value decoded for non-nullable side column",
            ));
        }
        let (nulls, out_non_null) = validity.project(rows, row_keep, out_rows);
        if out_non_null < out_rows {
            *budget = take_bytes(*budget, out_rows.div_ceil(8))?;
        }
        let arr = if n == 0 {
            build_all_null_array(dt, out_rows, nulls, budget)?
        } else {
            decode_value_payload(
                &mut src,
                dt,
                n,
                &validity,
                row_keep,
                out_rows,
                out_non_null,
                nulls,
                budget,
                scratch_limit,
            )?
        };
        arrays.push(arr);
    }

    if !src.is_empty() {
        return Err(Error::corrupt("trailing bytes in side columns payload"));
    }
    Ok((core_nulls, arrays))
}

/// Fail-closed validation of `side_bytes` without materializing Arrow output
/// arrays, enforcing both logical output `budget` and `scratch_limit`.
pub(crate) fn verify(
    mut src: &[u8],
    rows: usize,
    schema: &Schema,
    core: CoreNullCols,
    side_cols: &[usize],
    budget: &mut usize,
    scratch_limit: usize,
) -> Result<()> {
    let core_null_mask = validate_core_null_mask(&mut src, core, side_cols)?;

    for (bit, col_opt) in [
        (CORE_NULL_CTS, core.cts),
        (CORE_NULL_U, core.u),
        (CORE_NULL_SEQ, core.seq),
        (CORE_NULL_SNAP, core.snap),
    ] {
        if core_null_mask & bit != 0 {
            let col_idx = col_opt.expect("validated above");
            if !schema.field(col_idx).is_nullable() {
                return Err(Error::corrupt(
                    "null validity bitmap present for non-nullable core column",
                ));
            }
            let _ = verify_validity(&mut src, rows, false)?;
            *budget = take_bytes(*budget, rows.div_ceil(8))?;
        }
    }

    for &col_idx in side_cols {
        let field = schema.field(col_idx);
        let dt = field.data_type();
        let n = verify_validity(&mut src, rows, true)?;
        if n < rows {
            if !field.is_nullable() {
                return Err(Error::corrupt(
                    "null value decoded for non-nullable side column",
                ));
            }
            *budget = take_bytes(*budget, rows.div_ceil(8))?;
        }
        if n == 0 {
            charge_var_col_bytes(dt, rows, 0, budget)?;
        } else {
            verify_value_payload(&mut src, dt, rows, n, budget, scratch_limit)?;
        }
    }

    if !src.is_empty() {
        return Err(Error::corrupt("trailing bytes in side columns payload"));
    }
    Ok(())
}

fn validate_core_null_mask(src: &mut &[u8], core: CoreNullCols, side_cols: &[usize]) -> Result<u8> {
    let mask = take::<1>(src)?[0];
    if mask & !CORE_NULL_KNOWN != 0 {
        return Err(Error::corrupt("non-zero reserved bits in core_null_mask"));
    }
    if (mask & CORE_NULL_CTS != 0 && core.cts.is_none())
        || (mask & CORE_NULL_U != 0 && core.u.is_none())
        || (mask & CORE_NULL_SEQ != 0 && core.seq.is_none())
        || (mask & CORE_NULL_SNAP != 0 && core.snap.is_none())
    {
        return Err(Error::corrupt(
            "core_null_mask bit set for absent optional core column",
        ));
    }
    if side_cols.is_empty() && mask == 0 {
        return Err(Error::corrupt(
            "PART_FLAG_SIDE_COLUMNS set with no side columns and zero core_null_mask",
        ));
    }
    Ok(mask)
}

// ---------------------------------------------------------------------------
// Validity bitmaps
// ---------------------------------------------------------------------------

enum DecodedValidity {
    AllValid,
    AllNull,
    Bits { non_null: usize, bits: Vec<u8> },
}

impl DecodedValidity {
    #[inline]
    fn non_null_count(&self, rows: usize) -> usize {
        match self {
            Self::AllValid => rows,
            Self::AllNull => 0,
            Self::Bits { non_null, .. } => *non_null,
        }
    }

    #[inline]
    fn is_valid(&self, r: usize) -> bool {
        match self {
            Self::AllValid => true,
            Self::AllNull => false,
            Self::Bits { bits, .. } => (bits[r / 8] >> (r % 8)) & 1 != 0,
        }
    }

    fn project(
        &self,
        rows: usize,
        row_keep: Option<&RowMask>,
        out_rows: usize,
    ) -> (Option<NullBuffer>, usize) {
        match (self, row_keep) {
            (Self::AllValid, _) => (None, out_rows),
            (Self::AllNull, _) => (Some(NullBuffer::new_null(out_rows)), 0),
            (Self::Bits { non_null, bits }, None) => {
                debug_assert_eq!(rows, out_rows);
                let nulls =
                    NullBuffer::new(BooleanBuffer::new(Buffer::from_slice_ref(bits), 0, rows));
                (Some(nulls), *non_null)
            }
            (Self::Bits { bits, .. }, Some(keep)) => {
                let mut out_bits = vec![0u8; out_rows.div_ceil(8)];
                let mut out_i = 0usize;
                let mut out_non_null = 0usize;
                for r in 0..keep.len() {
                    if keep.is_set(r) {
                        if (bits[r / 8] >> (r % 8)) & 1 != 0 {
                            out_bits[out_i / 8] |= 1u8 << (out_i % 8);
                            out_non_null += 1;
                        }
                        out_i += 1;
                    }
                }
                debug_assert_eq!(out_i, out_rows);
                let nulls = if out_non_null == out_rows {
                    None
                } else {
                    Some(NullBuffer::new(BooleanBuffer::new(
                        Buffer::from_vec(out_bits),
                        0,
                        out_rows,
                    )))
                };
                (nulls, out_non_null)
            }
        }
    }
}

fn encode_validity(col: &ArrayRef, allow_all_valid: bool, out: &mut Vec<u8>) -> Result<usize> {
    let rows = col.len();
    let null_count = col.null_count();
    let non_null = rows - null_count;
    if null_count == 0 {
        debug_assert!(allow_all_valid);
        out.push(0);
        return Ok(rows);
    }
    if null_count == rows {
        out.push(1);
        return Ok(0);
    }

    let non_null_u32 = u32::try_from(non_null)
        .map_err(|_| Error::LimitExceeded("validity non_null count exceeds u32"))?;
    let byte_len = rows.div_ceil(8);
    let mut raw_bits = vec![0u8; byte_len];
    for r in 0..rows {
        if col.is_valid(r) {
            raw_bits[r / 8] |= 1u8 << (r % 8);
        }
    }

    let raw_total = 1 + 4 + byte_len;
    let first_valid = col.is_valid(0);
    let mut runs: Vec<u64> = Vec::new();
    let mut cur = first_valid;
    let mut run_len = 1u64;
    let mut rle_too_big = false;
    for r in 1..rows {
        let v = col.is_valid(r);
        if v == cur {
            run_len += 1;
        } else {
            runs.push(run_len);
            cur = v;
            run_len = 1;
            if 1 + 4 + 1 + 1 + runs.len() >= raw_total {
                rle_too_big = true;
                break;
            }
        }
    }
    if !rle_too_big {
        runs.push(run_len);
        let mut rle = Vec::with_capacity(raw_total);
        rle.push(3);
        rle.extend_from_slice(&non_null_u32.to_le_bytes());
        rle.push(u8::from(first_valid));
        write_varint(&mut rle, runs.len() as u64);
        for run in runs {
            write_varint(&mut rle, run);
        }
        if rle.len() < raw_total {
            out.extend_from_slice(&rle);
            return Ok(non_null);
        }
    }

    out.push(2);
    out.extend_from_slice(&non_null_u32.to_le_bytes());
    out.extend_from_slice(&raw_bits);
    Ok(non_null)
}

fn decode_validity(
    src: &mut &[u8],
    rows: usize,
    allow_all_valid: bool,
    scratch_limit: usize,
) -> Result<DecodedValidity> {
    let tag = take::<1>(src)?[0];
    match tag {
        0 => {
            if !allow_all_valid {
                return Err(Error::corrupt(
                    "all-valid bitmap forbidden for core_null_mask",
                ));
            }
            Ok(DecodedValidity::AllValid)
        }
        1 => Ok(DecodedValidity::AllNull),
        2 => {
            let non_null = u32::from_le_bytes(take(src)?) as usize;
            if non_null == 0 || non_null >= rows {
                return Err(Error::corrupt("invalid raw validity non_null_count"));
            }
            let byte_len = rows.div_ceil(8);
            let (raw, rest) = src
                .split_at_checked(byte_len)
                .ok_or_else(|| Error::corrupt("truncated raw validity bitmap"))?;
            *src = rest;
            check_trailing_zero_bits(raw, rows)?;
            let ones: usize = raw.iter().map(|b| b.count_ones() as usize).sum();
            if ones != non_null {
                return Err(Error::corrupt(
                    "validity bitmap popcount mismatches non_null_count",
                ));
            }
            if byte_len > scratch_limit {
                return Err(Error::LimitExceeded(
                    "decoded validity bitmap exceeds max_bytes budget",
                ));
            }
            Ok(DecodedValidity::Bits {
                non_null,
                bits: raw.to_vec(),
            })
        }
        3 => {
            let non_null = u32::from_le_bytes(take(src)?) as usize;
            if non_null == 0 || non_null >= rows {
                return Err(Error::corrupt("invalid RLE validity non_null_count"));
            }
            let first_valid = take::<1>(src)?[0];
            if first_valid > 1 {
                return Err(Error::corrupt("invalid RLE first_valid flag"));
            }
            let run_count = usize::try_from(read_varint(src)?)
                .map_err(|_| Error::corrupt("RLE validity run_count overflow"))?;
            if run_count < 2 || run_count > rows {
                return Err(Error::corrupt("invalid RLE validity run_count"));
            }
            if src.len() < run_count {
                return Err(Error::corrupt("truncated RLE validity bitmap"));
            }
            let byte_len = rows.div_ceil(8);
            if byte_len > scratch_limit {
                return Err(Error::LimitExceeded(
                    "decoded validity bitmap exceeds max_bytes budget",
                ));
            }
            let mut bits = vec![0u8; byte_len];
            let mut cur_valid = first_valid == 1;
            let mut pos = 0usize;
            let mut valid_sum = 0usize;
            for _ in 0..run_count {
                let run = usize::try_from(read_varint(src)?)
                    .map_err(|_| Error::corrupt("RLE validity run length overflow"))?;
                if run == 0 || pos.checked_add(run).is_none_or(|end| end > rows) {
                    return Err(Error::corrupt("invalid RLE validity run length"));
                }
                if cur_valid {
                    set_bit_range(&mut bits, pos, run);
                    valid_sum += run;
                }
                pos += run;
                cur_valid = !cur_valid;
            }
            if pos != rows || valid_sum != non_null {
                return Err(Error::corrupt(
                    "RLE validity runs mismatch row or non_null count",
                ));
            }
            Ok(DecodedValidity::Bits { non_null, bits })
        }
        _ => Err(Error::corrupt("unknown validity bitmap encoding tag")),
    }
}

fn verify_validity(src: &mut &[u8], rows: usize, allow_all_valid: bool) -> Result<usize> {
    let tag = take::<1>(src)?[0];
    match tag {
        0 => {
            if !allow_all_valid {
                return Err(Error::corrupt(
                    "all-valid bitmap forbidden for core_null_mask",
                ));
            }
            Ok(rows)
        }
        1 => Ok(0),
        2 => {
            let non_null = u32::from_le_bytes(take(src)?) as usize;
            if non_null == 0 || non_null >= rows {
                return Err(Error::corrupt("invalid raw validity non_null_count"));
            }
            let byte_len = rows.div_ceil(8);
            let (raw, rest) = src
                .split_at_checked(byte_len)
                .ok_or_else(|| Error::corrupt("truncated raw validity bitmap"))?;
            *src = rest;
            check_trailing_zero_bits(raw, rows)?;
            let ones: usize = raw.iter().map(|b| b.count_ones() as usize).sum();
            if ones != non_null {
                return Err(Error::corrupt(
                    "validity bitmap popcount mismatches non_null_count",
                ));
            }
            Ok(non_null)
        }
        3 => {
            let non_null = u32::from_le_bytes(take(src)?) as usize;
            if non_null == 0 || non_null >= rows {
                return Err(Error::corrupt("invalid RLE validity non_null_count"));
            }
            let first_valid = take::<1>(src)?[0];
            if first_valid > 1 {
                return Err(Error::corrupt("invalid RLE first_valid flag"));
            }
            let run_count = usize::try_from(read_varint(src)?)
                .map_err(|_| Error::corrupt("RLE validity run_count overflow"))?;
            if run_count < 2 || run_count > rows {
                return Err(Error::corrupt("invalid RLE validity run_count"));
            }
            if src.len() < run_count {
                return Err(Error::corrupt("truncated RLE validity bitmap"));
            }
            let mut cur_valid = first_valid == 1;
            let mut pos = 0usize;
            let mut valid_sum = 0usize;
            for _ in 0..run_count {
                let run = usize::try_from(read_varint(src)?)
                    .map_err(|_| Error::corrupt("RLE validity run length overflow"))?;
                if run == 0 || pos.checked_add(run).is_none_or(|end| end > rows) {
                    return Err(Error::corrupt("invalid RLE validity run length"));
                }
                if cur_valid {
                    valid_sum += run;
                }
                pos += run;
                cur_valid = !cur_valid;
            }
            if pos != rows || valid_sum != non_null {
                return Err(Error::corrupt(
                    "RLE validity runs mismatch row or non_null count",
                ));
            }
            Ok(non_null)
        }
        _ => Err(Error::corrupt("unknown validity bitmap encoding tag")),
    }
}

fn check_trailing_zero_bits(raw: &[u8], bit_len: usize) -> Result<()> {
    let rem = bit_len % 8;
    if rem != 0 && (raw[raw.len() - 1] & !((1u8 << rem) - 1)) != 0 {
        return Err(Error::corrupt(
            "non-zero trailing padding bits in packed bitmap",
        ));
    }
    Ok(())
}

fn set_bit_range(bits: &mut [u8], start: usize, len: usize) {
    let end = start + len;
    let first_byte = start / 8;
    let last_byte = (end - 1) / 8;
    let start_bit = start % 8;
    let end_bit = end % 8;
    if first_byte == last_byte {
        let mask = if end_bit == 0 {
            !((1u8 << start_bit) - 1)
        } else {
            ((1u8 << end_bit) - 1) & !((1u8 << start_bit) - 1)
        };
        bits[first_byte] |= mask;
    } else {
        bits[first_byte] |= !((1u8 << start_bit) - 1);
        bits[first_byte + 1..last_byte].fill(0xFF);
        if end_bit == 0 {
            bits[last_byte] = 0xFF;
        } else {
            bits[last_byte] |= (1u8 << end_bit) - 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Value payloads: encode
// ---------------------------------------------------------------------------

trait SidePrim: Number + Copy + Default {
    const WIDTH: usize;
    fn write_le(self, out: &mut Vec<u8>);
    fn read_le(src: &mut &[u8]) -> Result<Self>;
    fn from_le_slice(chunk: &[u8]) -> Self;
    fn bit_eq(self, other: Self) -> bool;
}

macro_rules! impl_side_prim_int {
    ($t:ty, $w:expr) => {
        impl SidePrim for $t {
            const WIDTH: usize = $w;
            #[inline]
            fn write_le(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            #[inline]
            fn read_le(src: &mut &[u8]) -> Result<Self> {
                Ok(Self::from_le_bytes(take::<$w>(src)?))
            }
            #[inline]
            fn from_le_slice(chunk: &[u8]) -> Self {
                Self::from_le_bytes(chunk.try_into().expect("exact chunk width"))
            }
            #[inline]
            fn bit_eq(self, other: Self) -> bool {
                self == other
            }
        }
    };
}

macro_rules! impl_side_prim_float {
    ($t:ty, $w:expr) => {
        impl SidePrim for $t {
            const WIDTH: usize = $w;
            #[inline]
            fn write_le(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            #[inline]
            fn read_le(src: &mut &[u8]) -> Result<Self> {
                Ok(Self::from_le_bytes(take::<$w>(src)?))
            }
            #[inline]
            fn from_le_slice(chunk: &[u8]) -> Self {
                Self::from_le_bytes(chunk.try_into().expect("exact chunk width"))
            }
            #[inline]
            fn bit_eq(self, other: Self) -> bool {
                self.to_bits() == other.to_bits()
            }
        }
    };
}

impl_side_prim_int!(i8, 1);
impl_side_prim_int!(i16, 2);
impl_side_prim_int!(i32, 4);
impl_side_prim_int!(i64, 8);
impl_side_prim_int!(u8, 1);
impl_side_prim_int!(u16, 2);
impl_side_prim_int!(u32, 4);
impl_side_prim_int!(u64, 8);
impl_side_prim_float!(f32, 4);
impl_side_prim_float!(f64, 8);

fn encode_prim_values<T: SidePrim>(vals: &[T], out: &mut Vec<u8>) -> Result<()> {
    debug_assert_ne!(vals.len(), 0);
    let first = vals[0];
    if vals[1..].iter().all(|&v| v.bit_eq(first)) {
        out.push(0);
        first.write_le(out);
        return Ok(());
    }
    let raw_bytes = vals.len() * T::WIDTH;
    if raw_bytes >= 16 {
        let cfg = pco::ChunkConfig::default().with_enable_8_bit(true);
        let pco_bytes = pco::standalone::simple_compress(vals, &cfg)?;
        if 4 + pco_bytes.len() < raw_bytes {
            let pco_len = u32::try_from(pco_bytes.len())
                .map_err(|_| Error::LimitExceeded("Pcodec side column exceeds u32 length"))?;
            out.push(2);
            out.extend_from_slice(&pco_len.to_le_bytes());
            out.extend_from_slice(&pco_bytes);
            return Ok(());
        }
    }
    out.push(1);
    out.reserve(raw_bytes);
    for &v in vals {
        v.write_le(out);
    }
    Ok(())
}

fn encode_prim_array<A: ArrowPrimitiveType>(
    col: &ArrayRef,
    non_null: usize,
    out: &mut Vec<u8>,
) -> Result<()>
where
    A::Native: SidePrim,
{
    let arr = downcast::<PrimitiveArray<A>>(col)?;
    if arr.null_count() == 0 {
        return encode_prim_values(arr.values(), out);
    }
    let mut vals = Vec::with_capacity(non_null);
    let raw = arr.values();
    for (i, &v) in raw.iter().enumerate() {
        if arr.is_valid(i) {
            vals.push(v);
        }
    }
    debug_assert_eq!(vals.len(), non_null);
    encode_prim_values(&vals, out)
}

fn encode_decimal128(
    col: &ArrayRef,
    precision: u8,
    non_null: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let arr = downcast::<Decimal128Array>(col)?;
    let limit = decimal128_limit(precision);
    let raw = arr.values();
    let mut vals = Vec::with_capacity(non_null);
    let mut all_narrow = true;
    for (i, &v) in raw.iter().enumerate() {
        if arr.is_valid(i) {
            if v.unsigned_abs() >= limit {
                return Err(Error::invalid_input(
                    "Decimal128 side column value exceeds declared precision",
                ));
            }
            if i64::try_from(v).is_err() {
                all_narrow = false;
            }
            vals.push(v);
        }
    }
    debug_assert_eq!(vals.len(), non_null);
    let first = vals[0];
    if vals[1..].iter().all(|&v| v == first) {
        out.push(0);
        out.extend_from_slice(&first.to_le_bytes());
        return Ok(());
    }
    if all_narrow {
        out.push(1);
        let narrow: Vec<i64> = vals.into_iter().map(|v| v as i64).collect();
        return encode_prim_values(&narrow, out);
    }
    out.push(2);
    let mut hi = Vec::with_capacity(non_null);
    let mut lo = Vec::with_capacity(non_null);
    for v in vals {
        hi.push((v >> 64) as i64);
        lo.push(v as u64);
    }
    encode_prim_values(&hi, out)?;
    encode_prim_values(&lo, out)
}

fn encode_bool_payload(col: &ArrayRef, non_null: usize, out: &mut Vec<u8>) -> Result<()> {
    let arr = downcast::<BooleanArray>(col)?;
    let rows = arr.len();
    let mut bits = vec![0u8; non_null.div_ceil(8)];
    let mut first_val = false;
    let mut all_same = true;
    let mut k = 0usize;
    let mut runs: Vec<u64> = Vec::new();
    let mut cur = false;
    let mut run_len = 0u64;
    let raw_total = 1 + bits.len();
    let mut rle_too_big = false;

    for r in 0..rows {
        if !arr.is_valid(r) {
            continue;
        }
        let v = arr.value(r);
        if v {
            bits[k / 8] |= 1u8 << (k % 8);
        }
        if k == 0 {
            first_val = v;
            cur = v;
            run_len = 1;
        } else {
            if v != first_val {
                all_same = false;
            }
            if !rle_too_big {
                if v == cur {
                    run_len += 1;
                } else {
                    runs.push(run_len);
                    cur = v;
                    run_len = 1;
                    if 1 + 1 + 1 + runs.len() >= raw_total {
                        rle_too_big = true;
                    }
                }
            }
        }
        k += 1;
    }
    debug_assert_eq!(k, non_null);

    if all_same {
        out.push(0);
        out.push(u8::from(first_val));
        return Ok(());
    }
    if !rle_too_big {
        runs.push(run_len);
        let mut rle = Vec::with_capacity(raw_total);
        rle.push(2);
        rle.push(u8::from(first_val));
        write_varint(&mut rle, runs.len() as u64);
        for run in runs {
            write_varint(&mut rle, run);
        }
        if rle.len() < raw_total {
            out.extend_from_slice(&rle);
            return Ok(());
        }
    }
    out.push(1);
    out.extend_from_slice(&bits);
    Ok(())
}

fn encode_bytes_slices(items: &[&[u8]], dt: &DataType, out: &mut Vec<u8>) -> Result<()> {
    debug_assert_ne!(items.len(), 0);
    let mut total_data_bytes = 0u64;
    let first = items[0];
    let mut all_same = true;
    for &s in items {
        total_data_bytes = total_data_bytes
            .checked_add(s.len() as u64)
            .ok_or(Error::LimitExceeded("side bytes total length overflow"))?;
        if all_same && s != first {
            all_same = false;
        }
    }
    if matches!(dt, DataType::Utf8 | DataType::Binary) && total_data_bytes > i32::MAX as u64 {
        return Err(Error::LimitExceeded(
            "side Utf8/Binary total bytes exceed i32::MAX",
        ));
    }

    out.extend_from_slice(&total_data_bytes.to_le_bytes());

    if all_same {
        let len = u32::try_from(first.len())
            .map_err(|_| Error::LimitExceeded("constant side entry exceeds u32 length"))?;
        out.push(0);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(first);
        return Ok(());
    }

    // Build plain candidate lengths.
    let mut lens = Vec::with_capacity(items.len());
    for &s in items {
        let l = u32::try_from(s.len())
            .map_err(|_| Error::LimitExceeded("side entry exceeds u32 length"))?;
        lens.push(l);
    }
    let plain_lens_enc = encode_compact_u32(&lens)?;
    let plain_lens_len = u32::try_from(plain_lens_enc.len())
        .map_err(|_| Error::LimitExceeded("side plain lengths exceed u32 length"))?;
    let plain_total = 1u64 + 4 + plain_lens_enc.len() as u64 + total_data_bytes;

    // Try dictionary encoding when cardinality is moderate (<= n / 2 and <= 65_536).
    let max_dict = (items.len() / 2).min(65_536);
    if max_dict >= 2 {
        let mut dict_map: HashMap<&[u8], u32> = HashMap::new();
        let mut dict_vals: Vec<&[u8]> = Vec::new();
        let mut dict_lens: Vec<u32> = Vec::new();
        let mut dict_total_bytes = 0u64;
        let mut indices = Vec::with_capacity(items.len());
        let mut ok = true;
        for &s in items {
            let id = if let Some(&id) = dict_map.get(s) {
                id
            } else {
                if dict_vals.len() >= max_dict {
                    ok = false;
                    break;
                }
                dict_total_bytes = dict_total_bytes.saturating_add(s.len() as u64);
                if dict_total_bytes > u64::from(u32::MAX) || dict_total_bytes >= total_data_bytes {
                    ok = false;
                    break;
                }
                let id = dict_vals.len() as u32;
                dict_vals.push(s);
                dict_lens.push(s.len() as u32);
                dict_map.insert(s, id);
                id
            };
            indices.push(id);
        }
        if ok && dict_vals.len() >= 2 {
            let dl_enc = encode_compact_u32(&dict_lens)?;
            let idx_enc = encode_book_order(&indices)?;
            let dict_total = 1u64
                + 4
                + 4
                + 4
                + dl_enc.len() as u64
                + dict_total_bytes
                + 4
                + idx_enc.len() as u64;
            if dict_total < plain_total {
                let dl_len = u32::try_from(dl_enc.len())
                    .map_err(|_| Error::LimitExceeded("side dict lengths exceed u32"))?;
                let idx_len = u32::try_from(idx_enc.len())
                    .map_err(|_| Error::LimitExceeded("side dict indices exceed u32"))?;
                out.push(1);
                out.extend_from_slice(&(dict_vals.len() as u32).to_le_bytes());
                out.extend_from_slice(&(dict_total_bytes as u32).to_le_bytes());
                out.extend_from_slice(&dl_len.to_le_bytes());
                out.extend_from_slice(&dl_enc);
                for &s in &dict_vals {
                    out.extend_from_slice(s);
                }
                out.extend_from_slice(&idx_len.to_le_bytes());
                out.extend_from_slice(&idx_enc);
                return Ok(());
            }
        }
    }

    // Emit plain encoding (tag 2).
    out.push(2);
    out.extend_from_slice(&plain_lens_len.to_le_bytes());
    out.extend_from_slice(&plain_lens_enc);
    out.reserve(total_data_bytes as usize);
    for &s in items {
        out.extend_from_slice(s);
    }
    Ok(())
}

fn encode_value_payload(col: &ArrayRef, non_null: usize, out: &mut Vec<u8>) -> Result<()> {
    match col.data_type() {
        DataType::Int8 => encode_prim_array::<Int8Type>(col, non_null, out),
        DataType::Int16 => encode_prim_array::<Int16Type>(col, non_null, out),
        DataType::Int32 => encode_prim_array::<Int32Type>(col, non_null, out),
        DataType::Int64 => encode_prim_array::<Int64Type>(col, non_null, out),
        DataType::UInt8 => encode_prim_array::<UInt8Type>(col, non_null, out),
        DataType::UInt16 => encode_prim_array::<UInt16Type>(col, non_null, out),
        DataType::UInt32 => encode_prim_array::<UInt32Type>(col, non_null, out),
        DataType::UInt64 => encode_prim_array::<UInt64Type>(col, non_null, out),
        DataType::Float32 => encode_prim_array::<Float32Type>(col, non_null, out),
        DataType::Float64 => encode_prim_array::<Float64Type>(col, non_null, out),
        DataType::Timestamp(TimeUnit::Second, _) => {
            encode_prim_array::<TimestampSecondType>(col, non_null, out)
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            encode_prim_array::<TimestampMillisecondType>(col, non_null, out)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            encode_prim_array::<TimestampMicrosecondType>(col, non_null, out)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            encode_prim_array::<TimestampNanosecondType>(col, non_null, out)
        }
        DataType::Decimal128(p, _) => encode_decimal128(col, *p, non_null, out),
        DataType::Boolean => encode_bool_payload(col, non_null, out),
        DataType::Utf8 => {
            let arr = downcast::<StringArray>(col)?;
            let mut items = Vec::with_capacity(non_null);
            for r in 0..arr.len() {
                if arr.is_valid(r) {
                    items.push(arr.value(r).as_bytes());
                }
            }
            encode_bytes_slices(&items, col.data_type(), out)
        }
        DataType::LargeUtf8 => {
            let arr = downcast::<LargeStringArray>(col)?;
            let mut items = Vec::with_capacity(non_null);
            for r in 0..arr.len() {
                if arr.is_valid(r) {
                    items.push(arr.value(r).as_bytes());
                }
            }
            encode_bytes_slices(&items, col.data_type(), out)
        }
        DataType::Utf8View => {
            let arr = downcast::<StringViewArray>(col)?;
            let mut items = Vec::with_capacity(non_null);
            for r in 0..arr.len() {
                if arr.is_valid(r) {
                    items.push(arr.value(r).as_bytes());
                }
            }
            encode_bytes_slices(&items, col.data_type(), out)
        }
        DataType::Binary => {
            let arr = downcast::<BinaryArray>(col)?;
            let mut items = Vec::with_capacity(non_null);
            for r in 0..arr.len() {
                if arr.is_valid(r) {
                    items.push(arr.value(r));
                }
            }
            encode_bytes_slices(&items, col.data_type(), out)
        }
        dt => Err(Error::unsupported_schema(format!(
            "unsupported side column type {dt:?}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Value payloads: decode
// ---------------------------------------------------------------------------

enum PrimDecoded<'a, T> {
    Const(T),
    Raw(&'a [u8]),
    Owned(Vec<T>),
}

impl<T: SidePrim> PrimDecoded<'_, T> {
    #[inline]
    fn get(&self, idx: usize) -> T {
        match self {
            Self::Const(v) => *v,
            Self::Raw(raw) => T::from_le_slice(&raw[idx * T::WIDTH..(idx + 1) * T::WIDTH]),
            Self::Owned(vals) => vals[idx],
        }
    }
}

fn decode_pco_exact<T: Number>(
    bytes: &[u8],
    expected: usize,
    scratch_limit: usize,
) -> Result<Vec<T>> {
    let (file, body) = FileDecompressor::new(bytes)?;
    if file.n_hint() != expected {
        return Err(Error::corrupt("Pcodec side column length mismatch"));
    }
    let need = expected
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(Error::LimitExceeded(
            "decoded Pcodec side column exceeds max_bytes budget",
        ))?;
    if need > scratch_limit {
        return Err(Error::LimitExceeded(
            "decoded Pcodec side column exceeds max_bytes budget",
        ));
    }
    let mut values = vec![T::default(); expected];
    read_pco(&file, body, &mut values)?;
    Ok(values)
}

fn decode_prim<'a, T: SidePrim>(
    src: &mut &'a [u8],
    n: usize,
    scratch_limit: usize,
) -> Result<PrimDecoded<'a, T>> {
    let tag = take::<1>(src)?[0];
    match tag {
        0 => Ok(PrimDecoded::Const(T::read_le(src)?)),
        1 => {
            let byte_len = n
                .checked_mul(T::WIDTH)
                .ok_or_else(|| Error::corrupt("raw side primitive byte length overflow"))?;
            let (raw, rest) = src
                .split_at_checked(byte_len)
                .ok_or_else(|| Error::corrupt("truncated raw side primitive column"))?;
            *src = rest;
            Ok(PrimDecoded::Raw(raw))
        }
        2 => {
            let pco_bytes = field_bytes(src)?;
            Ok(PrimDecoded::Owned(decode_pco_exact::<T>(
                pco_bytes,
                n,
                scratch_limit,
            )?))
        }
        _ => Err(Error::corrupt("unknown side primitive encoding tag")),
    }
}

fn materialize_prim<T: SidePrim>(
    decoded: &PrimDecoded<'_, T>,
    validity: &DecodedValidity,
    row_keep: Option<&RowMask>,
    out_rows: usize,
) -> Vec<T> {
    if matches!(validity, DecodedValidity::AllValid) && row_keep.is_none() {
        return match decoded {
            PrimDecoded::Const(v) => vec![*v; out_rows],
            PrimDecoded::Raw(raw) => raw.chunks_exact(T::WIDTH).map(T::from_le_slice).collect(),
            PrimDecoded::Owned(vals) => vals.clone(),
        };
    }
    let mut out = vec![T::default(); out_rows];
    let mut valid_idx = 0usize;
    let mut out_i = 0usize;
    match row_keep {
        None => {
            for (r, slot) in out.iter_mut().enumerate() {
                if validity.is_valid(r) {
                    *slot = decoded.get(valid_idx);
                    valid_idx += 1;
                }
            }
        }
        Some(keep) => {
            for r in 0..keep.len() {
                let valid = validity.is_valid(r);
                if keep.is_set(r) {
                    if valid {
                        out[out_i] = decoded.get(valid_idx);
                    }
                    out_i += 1;
                }
                if valid {
                    valid_idx += 1;
                }
            }
            debug_assert_eq!(out_i, out_rows);
        }
    }
    out
}

fn decode_prim_array<A: ArrowPrimitiveType>(
    src: &mut &[u8],
    n: usize,
    validity: &DecodedValidity,
    row_keep: Option<&RowMask>,
    out_rows: usize,
    nulls: Option<NullBuffer>,
    scratch_limit: usize,
) -> Result<PrimitiveArray<A>>
where
    A::Native: SidePrim,
{
    let decoded = decode_prim::<A::Native>(src, n, scratch_limit)?;
    let values = if matches!(validity, DecodedValidity::AllValid) && row_keep.is_none() {
        match decoded {
            PrimDecoded::Const(v) => vec![v; out_rows],
            PrimDecoded::Raw(raw) => raw
                .chunks_exact(A::Native::WIDTH)
                .map(A::Native::from_le_slice)
                .collect(),
            PrimDecoded::Owned(vals) => vals,
        }
    } else {
        materialize_prim(&decoded, validity, row_keep, out_rows)
    };
    Ok(PrimitiveArray::<A>::new(ScalarBuffer::from(values), nulls))
}

#[allow(clippy::too_many_arguments)]
fn decode_decimal128_array(
    src: &mut &[u8],
    precision: u8,
    scale: i8,
    n: usize,
    validity: &DecodedValidity,
    row_keep: Option<&RowMask>,
    out_rows: usize,
    nulls: Option<NullBuffer>,
    scratch_limit: usize,
) -> Result<ArrayRef> {
    let limit = decimal128_limit(precision);
    let tag = take::<1>(src)?[0];
    let values: Vec<i128> = match tag {
        0 => {
            let v = i128::from_le_bytes(take::<16>(src)?);
            if v.unsigned_abs() >= limit {
                return Err(Error::corrupt(
                    "decoded Decimal128 side value exceeds precision",
                ));
            }
            scatter_values(validity, row_keep, out_rows, |_| v)
        }
        1 => {
            let narrow = decode_prim::<i64>(src, n, scratch_limit)?;
            if precision < 19 {
                for k in 0..n {
                    if i128::from(narrow.get(k)).unsigned_abs() >= limit {
                        return Err(Error::corrupt(
                            "decoded Decimal128 side value exceeds precision",
                        ));
                    }
                }
            }
            scatter_values(validity, row_keep, out_rows, |k| i128::from(narrow.get(k)))
        }
        2 => {
            let hi = decode_prim::<i64>(src, n, scratch_limit)?;
            let lo_limit = if matches!(hi, PrimDecoded::Owned(_)) {
                scratch_limit.saturating_sub(n.saturating_mul(8))
            } else {
                scratch_limit
            };
            let lo = decode_prim::<u64>(src, n, lo_limit)?;
            for k in 0..n {
                let v = (i128::from(hi.get(k)) << 64) | i128::from(lo.get(k));
                if v.unsigned_abs() >= limit {
                    return Err(Error::corrupt(
                        "decoded Decimal128 side value exceeds precision",
                    ));
                }
            }
            scatter_values(validity, row_keep, out_rows, |k| {
                (i128::from(hi.get(k)) << 64) | i128::from(lo.get(k))
            })
        }
        _ => return Err(Error::corrupt("unknown Decimal128 side encoding tag")),
    };
    Ok(Arc::new(
        Decimal128Array::new(ScalarBuffer::from(values), nulls)
            .with_precision_and_scale(precision, scale)?,
    ))
}

fn scatter_values<T: Copy + Default>(
    validity: &DecodedValidity,
    row_keep: Option<&RowMask>,
    out_rows: usize,
    get: impl Fn(usize) -> T,
) -> Vec<T> {
    let mut out = vec![T::default(); out_rows];
    let mut valid_idx = 0usize;
    let mut out_i = 0usize;
    match row_keep {
        None => {
            for (r, slot) in out.iter_mut().enumerate() {
                if validity.is_valid(r) {
                    *slot = get(valid_idx);
                    valid_idx += 1;
                }
            }
        }
        Some(keep) => {
            for r in 0..keep.len() {
                let valid = validity.is_valid(r);
                if keep.is_set(r) {
                    if valid {
                        out[out_i] = get(valid_idx);
                    }
                    out_i += 1;
                }
                if valid {
                    valid_idx += 1;
                }
            }
            debug_assert_eq!(out_i, out_rows);
        }
    }
    out
}

fn decode_bool_array(
    src: &mut &[u8],
    n: usize,
    validity: &DecodedValidity,
    row_keep: Option<&RowMask>,
    out_rows: usize,
    nulls: Option<NullBuffer>,
    scratch_limit: usize,
) -> Result<ArrayRef> {
    enum DecodedBools<'a> {
        Const(bool),
        Raw(&'a [u8]),
        Owned(Vec<u8>),
    }
    impl DecodedBools<'_> {
        #[inline]
        fn get(&self, idx: usize) -> bool {
            match self {
                Self::Const(v) => *v,
                Self::Raw(raw) => (raw[idx / 8] >> (idx % 8)) & 1 != 0,
                Self::Owned(bits) => (bits[idx / 8] >> (idx % 8)) & 1 != 0,
            }
        }
    }

    let tag = take::<1>(src)?[0];
    let decoded = match tag {
        0 => {
            let v = take::<1>(src)?[0];
            if v > 1 {
                return Err(Error::corrupt("invalid constant Boolean side value"));
            }
            DecodedBools::Const(v == 1)
        }
        1 => {
            let byte_len = n.div_ceil(8);
            let (raw, rest) = src
                .split_at_checked(byte_len)
                .ok_or_else(|| Error::corrupt("truncated raw Boolean side column"))?;
            *src = rest;
            check_trailing_zero_bits(raw, n)?;
            DecodedBools::Raw(raw)
        }
        2 => {
            let first_val = take::<1>(src)?[0];
            if first_val > 1 {
                return Err(Error::corrupt("invalid RLE Boolean first value"));
            }
            let run_count = usize::try_from(read_varint(src)?)
                .map_err(|_| Error::corrupt("RLE Boolean run_count overflow"))?;
            if run_count == 0 || run_count > n {
                return Err(Error::corrupt("invalid RLE Boolean run_count"));
            }
            if src.len() < run_count {
                return Err(Error::corrupt("truncated RLE Boolean side column"));
            }
            let byte_len = n.div_ceil(8);
            if byte_len > scratch_limit {
                return Err(Error::LimitExceeded(
                    "decoded Boolean side column exceeds max_bytes budget",
                ));
            }
            let mut bits = vec![0u8; byte_len];
            let mut cur = first_val == 1;
            let mut pos = 0usize;
            for _ in 0..run_count {
                let run = usize::try_from(read_varint(src)?)
                    .map_err(|_| Error::corrupt("RLE Boolean run length overflow"))?;
                if run == 0 || pos.checked_add(run).is_none_or(|end| end > n) {
                    return Err(Error::corrupt("invalid RLE Boolean run length"));
                }
                if cur {
                    set_bit_range(&mut bits, pos, run);
                }
                pos += run;
                cur = !cur;
            }
            if pos != n {
                return Err(Error::corrupt("RLE Boolean runs mismatch value count"));
            }
            DecodedBools::Owned(bits)
        }
        _ => return Err(Error::corrupt("unknown Boolean side encoding tag")),
    };

    let out_buf = if matches!(validity, DecodedValidity::AllValid) && row_keep.is_none() {
        match decoded {
            DecodedBools::Const(v) => {
                if v {
                    BooleanBuffer::new_set(out_rows)
                } else {
                    BooleanBuffer::new_unset(out_rows)
                }
            }
            DecodedBools::Raw(raw) => BooleanBuffer::new(Buffer::from_slice_ref(raw), 0, out_rows),
            DecodedBools::Owned(bits) => BooleanBuffer::new(Buffer::from_vec(bits), 0, out_rows),
        }
    } else {
        let mut out_bits = vec![0u8; out_rows.div_ceil(8)];
        let mut valid_idx = 0usize;
        let mut out_i = 0usize;
        match row_keep {
            None => {
                for r in 0..out_rows {
                    if validity.is_valid(r) {
                        if decoded.get(valid_idx) {
                            out_bits[r / 8] |= 1u8 << (r % 8);
                        }
                        valid_idx += 1;
                    }
                }
            }
            Some(keep) => {
                for r in 0..keep.len() {
                    let valid = validity.is_valid(r);
                    if keep.is_set(r) {
                        if valid && decoded.get(valid_idx) {
                            out_bits[out_i / 8] |= 1u8 << (out_i % 8);
                        }
                        out_i += 1;
                    }
                    if valid {
                        valid_idx += 1;
                    }
                }
                debug_assert_eq!(out_i, out_rows);
            }
        }
        BooleanBuffer::new(Buffer::from_vec(out_bits), 0, out_rows)
    };
    Ok(Arc::new(BooleanArray::new(out_buf, nulls)))
}

#[allow(clippy::too_many_arguments)]
fn decode_bytes_array(
    src: &mut &[u8],
    dt: &DataType,
    n: usize,
    validity: &DecodedValidity,
    row_keep: Option<&RowMask>,
    out_rows: usize,
    out_non_null: usize,
    nulls: Option<NullBuffer>,
    budget: &mut usize,
    scratch_limit: usize,
) -> Result<ArrayRef> {
    enum DecodedSlices<'a> {
        Const(&'a [u8]),
        Dict {
            entries: Vec<&'a [u8]>,
            indices: Vec<u32>,
        },
        Plain {
            lens: Vec<u32>,
            offsets: Vec<usize>,
            raw: &'a [u8],
        },
    }

    let total_data_bytes = u64::from_le_bytes(take(src)?);
    if matches!(dt, DataType::Utf8 | DataType::Binary) && total_data_bytes > i32::MAX as u64 {
        return Err(Error::corrupt(
            "side Utf8/Binary total_data_bytes exceeds i32::MAX",
        ));
    }
    if row_keep.is_none() {
        let total_usize = usize::try_from(total_data_bytes)
            .map_err(|_| Error::LimitExceeded("decoded side bytes buffer overflow"))?;
        charge_var_col_bytes(dt, out_rows, total_usize, budget)?;
    }
    let is_utf8 = !matches!(dt, DataType::Binary);
    let tag = take::<1>(src)?[0];

    let decoded = match tag {
        0 => {
            let len = u32::from_le_bytes(take(src)?) as usize;
            let (raw, rest) = src
                .split_at_checked(len)
                .ok_or_else(|| Error::corrupt("truncated constant side bytes"))?;
            *src = rest;
            if (len as u64).checked_mul(n as u64) != Some(total_data_bytes) {
                return Err(Error::corrupt(
                    "constant side bytes length mismatches total_data_bytes",
                ));
            }
            if is_utf8 && std::str::from_utf8(raw).is_err() {
                return Err(Error::corrupt("non-UTF-8 constant side string"));
            }
            DecodedSlices::Const(raw)
        }
        1 => {
            let dict_count = u32::from_le_bytes(take(src)?) as usize;
            if dict_count < 2 || dict_count > n {
                return Err(Error::corrupt("invalid side dict_count"));
            }
            let dict_total_bytes = u32::from_le_bytes(take(src)?) as usize;
            let dict_lens_raw = field_bytes(src)?;
            let dict_lens = decode_compact_u32_strict(dict_lens_raw, dict_count, scratch_limit)?;
            let dict_sum = dict_lens
                .iter()
                .try_fold(0u64, |acc, &l| acc.checked_add(u64::from(l)));
            if dict_sum != Some(dict_total_bytes as u64) {
                return Err(Error::corrupt(
                    "side dict lengths mismatch dict_total_bytes",
                ));
            }
            let (dict_data, rest) = src
                .split_at_checked(dict_total_bytes)
                .ok_or_else(|| Error::corrupt("truncated side dict data"))?;
            *src = rest;
            if dict_count
                .checked_mul(std::mem::size_of::<&[u8]>())
                .is_none_or(|b| b > scratch_limit)
            {
                return Err(Error::LimitExceeded(
                    "decoded side dictionary exceeds max_bytes budget",
                ));
            }
            let mut entries = Vec::with_capacity(dict_count);
            let mut pos = 0usize;
            for &l in &dict_lens {
                let end = pos + l as usize;
                let slice = &dict_data[pos..end];
                if is_utf8 && std::str::from_utf8(slice).is_err() {
                    return Err(Error::corrupt("non-UTF-8 side dict string"));
                }
                entries.push(slice);
                pos = end;
            }
            let indices_raw = field_bytes(src)?;
            let indices = decode_book_order_strict(indices_raw, n, dict_count, scratch_limit)?;
            let sum = indices.iter().try_fold(0u64, |acc, &idx| {
                acc.checked_add(u64::from(dict_lens[idx as usize]))
            });
            if sum != Some(total_data_bytes) {
                return Err(Error::corrupt("side dict total_data_bytes mismatch"));
            }
            DecodedSlices::Dict { entries, indices }
        }
        2 => {
            let lens_raw = field_bytes(src)?;
            let lens = decode_compact_u32_strict(lens_raw, n, scratch_limit)?;
            let sum = lens
                .iter()
                .try_fold(0u64, |acc, &l| acc.checked_add(u64::from(l)));
            if sum != Some(total_data_bytes) {
                return Err(Error::corrupt(
                    "side plain lengths mismatch total_data_bytes",
                ));
            }
            let total_usize = usize::try_from(total_data_bytes)
                .map_err(|_| Error::corrupt("side plain data length overflow"))?;
            let (raw, rest) = src
                .split_at_checked(total_usize)
                .ok_or_else(|| Error::corrupt("truncated side plain data"))?;
            *src = rest;
            if n.checked_mul(std::mem::size_of::<usize>())
                .is_none_or(|b| b > scratch_limit)
            {
                return Err(Error::LimitExceeded(
                    "decoded side offsets exceed max_bytes budget",
                ));
            }
            let mut offsets = Vec::with_capacity(n);
            let mut pos = 0usize;
            for &l in &lens {
                let end = pos + l as usize;
                if is_utf8 && std::str::from_utf8(&raw[pos..end]).is_err() {
                    return Err(Error::corrupt("non-UTF-8 side plain string"));
                }
                offsets.push(pos);
                pos = end;
            }
            DecodedSlices::Plain { lens, offsets, raw }
        }
        _ => return Err(Error::corrupt("unknown side string/binary encoding tag")),
    };

    let get_slice = |k: usize| -> &[u8] {
        match &decoded {
            DecodedSlices::Const(raw) => raw,
            DecodedSlices::Dict { entries, indices } => entries[indices[k] as usize],
            DecodedSlices::Plain { lens, offsets, raw } => {
                let start = offsets[k];
                &raw[start..start + lens[k] as usize]
            }
        }
    };

    // When `row_keep` is `None`, `total_data_bytes` was already charged above before decoding.
    // When `row_keep` is `Some`, charge exact byte budget ONLY for matching `out_rows` now.
    let out_data_bytes: usize = match row_keep {
        None => total_data_bytes as usize,
        Some(keep) => {
            let bytes = match &decoded {
                DecodedSlices::Const(raw) => out_non_null
                    .checked_mul(raw.len())
                    .ok_or(Error::LimitExceeded("decoded side bytes buffer overflow"))?,
                DecodedSlices::Dict { .. } | DecodedSlices::Plain { .. } => {
                    let mut acc = 0usize;
                    let mut valid_idx = 0usize;
                    for r in 0..keep.len() {
                        let valid = validity.is_valid(r);
                        if keep.is_set(r) && valid {
                            acc = acc.checked_add(get_slice(valid_idx).len()).ok_or(
                                Error::LimitExceeded("decoded side bytes buffer overflow"),
                            )?;
                        }
                        if valid {
                            valid_idx += 1;
                        }
                    }
                    acc
                }
            };
            charge_var_col_bytes(dt, out_rows, bytes, budget)?;
            bytes
        }
    };

    build_bytes_array(
        dt,
        out_rows,
        out_data_bytes,
        validity,
        row_keep,
        nulls,
        get_slice,
    )
}

fn build_bytes_array<'a>(
    dt: &DataType,
    out_rows: usize,
    out_data_bytes: usize,
    validity: &DecodedValidity,
    row_keep: Option<&RowMask>,
    nulls: Option<NullBuffer>,
    get_slice: impl Fn(usize) -> &'a [u8],
) -> Result<ArrayRef> {
    match dt {
        DataType::Utf8 | DataType::Binary => {
            let mut offsets = Vec::with_capacity(out_rows + 1);
            let mut values = Vec::with_capacity(out_data_bytes);
            let mut off = 0i32;
            offsets.push(0);
            let mut valid_idx = 0usize;
            match row_keep {
                None => {
                    for r in 0..out_rows {
                        if validity.is_valid(r) {
                            let s = get_slice(valid_idx);
                            values.extend_from_slice(s);
                            off += s.len() as i32;
                            valid_idx += 1;
                        }
                        offsets.push(off);
                    }
                }
                Some(keep) => {
                    for r in 0..keep.len() {
                        let valid = validity.is_valid(r);
                        if keep.is_set(r) {
                            if valid {
                                let s = get_slice(valid_idx);
                                values.extend_from_slice(s);
                                off += s.len() as i32;
                            }
                            offsets.push(off);
                        }
                        if valid {
                            valid_idx += 1;
                        }
                    }
                }
            }
            if dt == &DataType::Utf8 {
                Ok(Arc::new(StringArray::try_new(
                    OffsetBuffer::new(ScalarBuffer::from(offsets)),
                    Buffer::from_vec(values),
                    nulls,
                )?))
            } else {
                Ok(Arc::new(BinaryArray::try_new(
                    OffsetBuffer::new(ScalarBuffer::from(offsets)),
                    Buffer::from_vec(values),
                    nulls,
                )?))
            }
        }
        DataType::LargeUtf8 => {
            let mut offsets = Vec::with_capacity(out_rows + 1);
            let mut values = Vec::with_capacity(out_data_bytes);
            let mut off = 0i64;
            offsets.push(0);
            let mut valid_idx = 0usize;
            match row_keep {
                None => {
                    for r in 0..out_rows {
                        if validity.is_valid(r) {
                            let s = get_slice(valid_idx);
                            values.extend_from_slice(s);
                            off += s.len() as i64;
                            valid_idx += 1;
                        }
                        offsets.push(off);
                    }
                }
                Some(keep) => {
                    for r in 0..keep.len() {
                        let valid = validity.is_valid(r);
                        if keep.is_set(r) {
                            if valid {
                                let s = get_slice(valid_idx);
                                values.extend_from_slice(s);
                                off += s.len() as i64;
                            }
                            offsets.push(off);
                        }
                        if valid {
                            valid_idx += 1;
                        }
                    }
                }
            }
            Ok(Arc::new(LargeStringArray::try_new(
                OffsetBuffer::new(ScalarBuffer::from(offsets)),
                Buffer::from_vec(values),
                nulls,
            )?))
        }
        DataType::Utf8View => {
            let mut builder = StringViewBuilder::with_capacity(out_rows);
            let mut valid_idx = 0usize;
            match row_keep {
                None => {
                    for r in 0..out_rows {
                        if validity.is_valid(r) {
                            let s = std::str::from_utf8(get_slice(valid_idx))
                                .map_err(|_| Error::corrupt("non-UTF-8 side string"))?;
                            builder.append_value(s);
                            valid_idx += 1;
                        } else {
                            builder.append_null();
                        }
                    }
                }
                Some(keep) => {
                    for r in 0..keep.len() {
                        let valid = validity.is_valid(r);
                        if keep.is_set(r) {
                            if valid {
                                let s = std::str::from_utf8(get_slice(valid_idx))
                                    .map_err(|_| Error::corrupt("non-UTF-8 side string"))?;
                                builder.append_value(s);
                            } else {
                                builder.append_null();
                            }
                        }
                        if valid {
                            valid_idx += 1;
                        }
                    }
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        _ => Err(Error::unsupported_schema(format!(
            "unsupported side bytes type {dt:?}"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_value_payload(
    src: &mut &[u8],
    dt: &DataType,
    n: usize,
    validity: &DecodedValidity,
    row_keep: Option<&RowMask>,
    out_rows: usize,
    out_non_null: usize,
    nulls: Option<NullBuffer>,
    budget: &mut usize,
    scratch_limit: usize,
) -> Result<ArrayRef> {
    match dt {
        DataType::Int8 => Ok(Arc::new(decode_prim_array::<Int8Type>(
            src,
            n,
            validity,
            row_keep,
            out_rows,
            nulls,
            scratch_limit,
        )?)),
        DataType::Int16 => Ok(Arc::new(decode_prim_array::<Int16Type>(
            src,
            n,
            validity,
            row_keep,
            out_rows,
            nulls,
            scratch_limit,
        )?)),
        DataType::Int32 => Ok(Arc::new(decode_prim_array::<Int32Type>(
            src,
            n,
            validity,
            row_keep,
            out_rows,
            nulls,
            scratch_limit,
        )?)),
        DataType::Int64 => Ok(Arc::new(decode_prim_array::<Int64Type>(
            src,
            n,
            validity,
            row_keep,
            out_rows,
            nulls,
            scratch_limit,
        )?)),
        DataType::UInt8 => Ok(Arc::new(decode_prim_array::<UInt8Type>(
            src,
            n,
            validity,
            row_keep,
            out_rows,
            nulls,
            scratch_limit,
        )?)),
        DataType::UInt16 => Ok(Arc::new(decode_prim_array::<UInt16Type>(
            src,
            n,
            validity,
            row_keep,
            out_rows,
            nulls,
            scratch_limit,
        )?)),
        DataType::UInt32 => Ok(Arc::new(decode_prim_array::<UInt32Type>(
            src,
            n,
            validity,
            row_keep,
            out_rows,
            nulls,
            scratch_limit,
        )?)),
        DataType::UInt64 => Ok(Arc::new(decode_prim_array::<UInt64Type>(
            src,
            n,
            validity,
            row_keep,
            out_rows,
            nulls,
            scratch_limit,
        )?)),
        DataType::Float32 => Ok(Arc::new(decode_prim_array::<Float32Type>(
            src,
            n,
            validity,
            row_keep,
            out_rows,
            nulls,
            scratch_limit,
        )?)),
        DataType::Float64 => Ok(Arc::new(decode_prim_array::<Float64Type>(
            src,
            n,
            validity,
            row_keep,
            out_rows,
            nulls,
            scratch_limit,
        )?)),
        DataType::Timestamp(TimeUnit::Second, tz) => Ok(Arc::new(
            decode_prim_array::<TimestampSecondType>(
                src,
                n,
                validity,
                row_keep,
                out_rows,
                nulls,
                scratch_limit,
            )?
            .with_timezone_opt(tz.clone()),
        )),
        DataType::Timestamp(TimeUnit::Millisecond, tz) => Ok(Arc::new(
            decode_prim_array::<TimestampMillisecondType>(
                src,
                n,
                validity,
                row_keep,
                out_rows,
                nulls,
                scratch_limit,
            )?
            .with_timezone_opt(tz.clone()),
        )),
        DataType::Timestamp(TimeUnit::Microsecond, tz) => Ok(Arc::new(
            decode_prim_array::<TimestampMicrosecondType>(
                src,
                n,
                validity,
                row_keep,
                out_rows,
                nulls,
                scratch_limit,
            )?
            .with_timezone_opt(tz.clone()),
        )),
        DataType::Timestamp(TimeUnit::Nanosecond, tz) => Ok(Arc::new(
            decode_prim_array::<TimestampNanosecondType>(
                src,
                n,
                validity,
                row_keep,
                out_rows,
                nulls,
                scratch_limit,
            )?
            .with_timezone_opt(tz.clone()),
        )),
        DataType::Decimal128(p, s) => decode_decimal128_array(
            src,
            *p,
            *s,
            n,
            validity,
            row_keep,
            out_rows,
            nulls,
            scratch_limit,
        ),
        DataType::Boolean => {
            decode_bool_array(src, n, validity, row_keep, out_rows, nulls, scratch_limit)
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Binary => {
            decode_bytes_array(
                src,
                dt,
                n,
                validity,
                row_keep,
                out_rows,
                out_non_null,
                nulls,
                budget,
                scratch_limit,
            )
        }
        _ => Err(Error::unsupported_schema(format!(
            "unsupported side column type {dt:?}"
        ))),
    }
}

fn build_all_null_array(
    dt: &DataType,
    out_rows: usize,
    nulls: Option<NullBuffer>,
    budget: &mut usize,
) -> Result<ArrayRef> {
    charge_var_col_bytes(dt, out_rows, 0, budget)?;
    match dt {
        DataType::Int8 => Ok(Arc::new(Int8Array::new(
            ScalarBuffer::from(vec![0i8; out_rows]),
            nulls,
        ))),
        DataType::Int16 => Ok(Arc::new(Int16Array::new(
            ScalarBuffer::from(vec![0i16; out_rows]),
            nulls,
        ))),
        DataType::Int32 => Ok(Arc::new(Int32Array::new(
            ScalarBuffer::from(vec![0i32; out_rows]),
            nulls,
        ))),
        DataType::Int64 => Ok(Arc::new(Int64Array::new(
            ScalarBuffer::from(vec![0i64; out_rows]),
            nulls,
        ))),
        DataType::UInt8 => Ok(Arc::new(UInt8Array::new(
            ScalarBuffer::from(vec![0u8; out_rows]),
            nulls,
        ))),
        DataType::UInt16 => Ok(Arc::new(UInt16Array::new(
            ScalarBuffer::from(vec![0u16; out_rows]),
            nulls,
        ))),
        DataType::UInt32 => Ok(Arc::new(UInt32Array::new(
            ScalarBuffer::from(vec![0u32; out_rows]),
            nulls,
        ))),
        DataType::UInt64 => Ok(Arc::new(UInt64Array::new(
            ScalarBuffer::from(vec![0u64; out_rows]),
            nulls,
        ))),
        DataType::Float32 => Ok(Arc::new(Float32Array::new(
            ScalarBuffer::from(vec![0.0f32; out_rows]),
            nulls,
        ))),
        DataType::Float64 => Ok(Arc::new(Float64Array::new(
            ScalarBuffer::from(vec![0.0f64; out_rows]),
            nulls,
        ))),
        DataType::Timestamp(TimeUnit::Second, tz) => Ok(Arc::new(
            TimestampSecondArray::new(ScalarBuffer::from(vec![0i64; out_rows]), nulls)
                .with_timezone_opt(tz.clone()),
        )),
        DataType::Timestamp(TimeUnit::Millisecond, tz) => Ok(Arc::new(
            TimestampMillisecondArray::new(ScalarBuffer::from(vec![0i64; out_rows]), nulls)
                .with_timezone_opt(tz.clone()),
        )),
        DataType::Timestamp(TimeUnit::Microsecond, tz) => Ok(Arc::new(
            TimestampMicrosecondArray::new(ScalarBuffer::from(vec![0i64; out_rows]), nulls)
                .with_timezone_opt(tz.clone()),
        )),
        DataType::Timestamp(TimeUnit::Nanosecond, tz) => Ok(Arc::new(
            TimestampNanosecondArray::new(ScalarBuffer::from(vec![0i64; out_rows]), nulls)
                .with_timezone_opt(tz.clone()),
        )),
        DataType::Decimal128(p, s) => Ok(Arc::new(
            Decimal128Array::new(ScalarBuffer::from(vec![0i128; out_rows]), nulls)
                .with_precision_and_scale(*p, *s)?,
        )),
        DataType::Boolean => Ok(Arc::new(BooleanArray::new(
            BooleanBuffer::new_unset(out_rows),
            nulls,
        ))),
        DataType::Utf8 => Ok(Arc::new(StringArray::try_new(
            OffsetBuffer::new(ScalarBuffer::from(vec![0i32; out_rows + 1])),
            Buffer::from_vec(Vec::<u8>::new()),
            nulls,
        )?)),
        DataType::LargeUtf8 => Ok(Arc::new(LargeStringArray::try_new(
            OffsetBuffer::new(ScalarBuffer::from(vec![0i64; out_rows + 1])),
            Buffer::from_vec(Vec::<u8>::new()),
            nulls,
        )?)),
        DataType::Binary => Ok(Arc::new(BinaryArray::try_new(
            OffsetBuffer::new(ScalarBuffer::from(vec![0i32; out_rows + 1])),
            Buffer::from_vec(Vec::<u8>::new()),
            nulls,
        )?)),
        DataType::Utf8View => {
            let mut builder = StringViewBuilder::with_capacity(out_rows);
            for _ in 0..out_rows {
                builder.append_null();
            }
            Ok(Arc::new(builder.finish()))
        }
        _ => Err(Error::unsupported_schema(format!(
            "unsupported side column type {dt:?}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Value payloads: verify
// ---------------------------------------------------------------------------

fn verify_prim<T: SidePrim>(src: &mut &[u8], n: usize, scratch_limit: usize) -> Result<()> {
    let _ = decode_prim::<T>(src, n, scratch_limit)?;
    Ok(())
}

fn verify_decimal128(src: &mut &[u8], precision: u8, n: usize, scratch_limit: usize) -> Result<()> {
    let limit = decimal128_limit(precision);
    let tag = take::<1>(src)?[0];
    match tag {
        0 => {
            let v = i128::from_le_bytes(take::<16>(src)?);
            if v.unsigned_abs() >= limit {
                return Err(Error::corrupt(
                    "decoded Decimal128 side value exceeds precision",
                ));
            }
            Ok(())
        }
        1 => {
            let narrow = decode_prim::<i64>(src, n, scratch_limit)?;
            if precision < 19 {
                for k in 0..n {
                    if i128::from(narrow.get(k)).unsigned_abs() >= limit {
                        return Err(Error::corrupt(
                            "decoded Decimal128 side value exceeds precision",
                        ));
                    }
                }
            }
            Ok(())
        }
        2 => {
            let hi = decode_prim::<i64>(src, n, scratch_limit)?;
            let lo_limit = if matches!(hi, PrimDecoded::Owned(_)) {
                scratch_limit.saturating_sub(n.saturating_mul(8))
            } else {
                scratch_limit
            };
            let lo = decode_prim::<u64>(src, n, lo_limit)?;
            for k in 0..n {
                let v = (i128::from(hi.get(k)) << 64) | i128::from(lo.get(k));
                if v.unsigned_abs() >= limit {
                    return Err(Error::corrupt(
                        "decoded Decimal128 side value exceeds precision",
                    ));
                }
            }
            Ok(())
        }
        _ => Err(Error::corrupt("unknown Decimal128 side encoding tag")),
    }
}

fn verify_bool(src: &mut &[u8], n: usize) -> Result<()> {
    let tag = take::<1>(src)?[0];
    match tag {
        0 => {
            if take::<1>(src)?[0] > 1 {
                return Err(Error::corrupt("invalid constant Boolean side value"));
            }
            Ok(())
        }
        1 => {
            let byte_len = n.div_ceil(8);
            let (raw, rest) = src
                .split_at_checked(byte_len)
                .ok_or_else(|| Error::corrupt("truncated raw Boolean side column"))?;
            *src = rest;
            check_trailing_zero_bits(raw, n)
        }
        2 => {
            if take::<1>(src)?[0] > 1 {
                return Err(Error::corrupt("invalid RLE Boolean first value"));
            }
            let run_count = usize::try_from(read_varint(src)?)
                .map_err(|_| Error::corrupt("RLE Boolean run_count overflow"))?;
            if run_count == 0 || run_count > n {
                return Err(Error::corrupt("invalid RLE Boolean run_count"));
            }
            if src.len() < run_count {
                return Err(Error::corrupt("truncated RLE Boolean side column"));
            }
            let mut pos = 0usize;
            for _ in 0..run_count {
                let run = usize::try_from(read_varint(src)?)
                    .map_err(|_| Error::corrupt("RLE Boolean run length overflow"))?;
                if run == 0 || pos.checked_add(run).is_none_or(|end| end > n) {
                    return Err(Error::corrupt("invalid RLE Boolean run length"));
                }
                pos += run;
            }
            if pos != n {
                return Err(Error::corrupt("RLE Boolean runs mismatch value count"));
            }
            Ok(())
        }
        _ => Err(Error::corrupt("unknown Boolean side encoding tag")),
    }
}

fn verify_bytes(
    src: &mut &[u8],
    dt: &DataType,
    rows: usize,
    n: usize,
    budget: &mut usize,
    scratch_limit: usize,
) -> Result<()> {
    let total_data_bytes = u64::from_le_bytes(take(src)?);
    if matches!(dt, DataType::Utf8 | DataType::Binary) && total_data_bytes > i32::MAX as u64 {
        return Err(Error::corrupt(
            "side Utf8/Binary total_data_bytes exceeds i32::MAX",
        ));
    }
    let total_usize = usize::try_from(total_data_bytes)
        .map_err(|_| Error::LimitExceeded("decoded side bytes buffer overflow"))?;
    charge_var_col_bytes(dt, rows, total_usize, budget)?;

    let is_utf8 = !matches!(dt, DataType::Binary);
    let tag = take::<1>(src)?[0];
    match tag {
        0 => {
            let len = u32::from_le_bytes(take(src)?) as usize;
            let (raw, rest) = src
                .split_at_checked(len)
                .ok_or_else(|| Error::corrupt("truncated constant side bytes"))?;
            *src = rest;
            if (len as u64).checked_mul(n as u64) != Some(total_data_bytes) {
                return Err(Error::corrupt(
                    "constant side bytes length mismatches total_data_bytes",
                ));
            }
            if is_utf8 && std::str::from_utf8(raw).is_err() {
                return Err(Error::corrupt("non-UTF-8 constant side string"));
            }
            Ok(())
        }
        1 => {
            let dict_count = u32::from_le_bytes(take(src)?) as usize;
            if dict_count < 2 || dict_count > n {
                return Err(Error::corrupt("invalid side dict_count"));
            }
            let dict_total_bytes = u32::from_le_bytes(take(src)?) as usize;
            let dict_lens_raw = field_bytes(src)?;
            let dict_lens = decode_compact_u32_strict(dict_lens_raw, dict_count, scratch_limit)?;
            let dict_sum = dict_lens
                .iter()
                .try_fold(0u64, |acc, &l| acc.checked_add(u64::from(l)));
            if dict_sum != Some(dict_total_bytes as u64) {
                return Err(Error::corrupt(
                    "side dict lengths mismatch dict_total_bytes",
                ));
            }
            let (dict_data, rest) = src
                .split_at_checked(dict_total_bytes)
                .ok_or_else(|| Error::corrupt("truncated side dict data"))?;
            *src = rest;
            if is_utf8 {
                let mut pos = 0usize;
                for &l in &dict_lens {
                    let end = pos + l as usize;
                    if std::str::from_utf8(&dict_data[pos..end]).is_err() {
                        return Err(Error::corrupt("non-UTF-8 side dict string"));
                    }
                    pos = end;
                }
            }
            let indices_raw = field_bytes(src)?;
            let indices = decode_book_order_strict(indices_raw, n, dict_count, scratch_limit)?;
            let sum = indices.iter().try_fold(0u64, |acc, &idx| {
                acc.checked_add(u64::from(dict_lens[idx as usize]))
            });
            if sum != Some(total_data_bytes) {
                return Err(Error::corrupt("side dict total_data_bytes mismatch"));
            }
            Ok(())
        }
        2 => {
            let lens_raw = field_bytes(src)?;
            let lens = decode_compact_u32_strict(lens_raw, n, scratch_limit)?;
            let sum = lens
                .iter()
                .try_fold(0u64, |acc, &l| acc.checked_add(u64::from(l)));
            if sum != Some(total_data_bytes) {
                return Err(Error::corrupt(
                    "side plain lengths mismatch total_data_bytes",
                ));
            }
            let (raw, rest) = src
                .split_at_checked(total_usize)
                .ok_or_else(|| Error::corrupt("truncated side plain data"))?;
            *src = rest;
            if is_utf8 {
                let mut pos = 0usize;
                for &l in &lens {
                    let end = pos + l as usize;
                    if std::str::from_utf8(&raw[pos..end]).is_err() {
                        return Err(Error::corrupt("non-UTF-8 side plain string"));
                    }
                    pos = end;
                }
            }
            Ok(())
        }
        _ => Err(Error::corrupt("unknown side string/binary encoding tag")),
    }
}

fn verify_value_payload(
    src: &mut &[u8],
    dt: &DataType,
    rows: usize,
    n: usize,
    budget: &mut usize,
    scratch_limit: usize,
) -> Result<()> {
    match dt {
        DataType::Int8 => verify_prim::<i8>(src, n, scratch_limit),
        DataType::Int16 => verify_prim::<i16>(src, n, scratch_limit),
        DataType::Int32 => verify_prim::<i32>(src, n, scratch_limit),
        DataType::Int64 | DataType::Timestamp(..) => verify_prim::<i64>(src, n, scratch_limit),
        DataType::UInt8 => verify_prim::<u8>(src, n, scratch_limit),
        DataType::UInt16 => verify_prim::<u16>(src, n, scratch_limit),
        DataType::UInt32 => verify_prim::<u32>(src, n, scratch_limit),
        DataType::UInt64 => verify_prim::<u64>(src, n, scratch_limit),
        DataType::Float32 => verify_prim::<f32>(src, n, scratch_limit),
        DataType::Float64 => verify_prim::<f64>(src, n, scratch_limit),
        DataType::Decimal128(p, _) => verify_decimal128(src, *p, n, scratch_limit),
        DataType::Boolean => verify_bool(src, n),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Binary => {
            verify_bytes(src, dt, rows, n, budget, scratch_limit)
        }
        _ => Err(Error::unsupported_schema(format!(
            "unsupported side column type {dt:?}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn charge_var_col_bytes(
    dt: &DataType,
    rows: usize,
    data_bytes: usize,
    budget: &mut usize,
) -> Result<()> {
    match dt {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            let need = str_col_bytes(dt, rows, data_bytes)?;
            *budget = take_bytes(*budget, need)?;
        }
        DataType::Binary => {
            let need = binary_col_bytes(rows, data_bytes)?;
            *budget = take_bytes(*budget, need)?;
        }
        _ => {}
    }
    Ok(())
}

#[inline]
fn decimal128_limit(precision: u8) -> u128 {
    10u128.pow(u32::from(precision))
}

fn field_bytes<'a>(src: &mut &'a [u8]) -> Result<&'a [u8]> {
    let n = u32::from_le_bytes(take(src)?) as usize;
    let (head, tail) = src
        .split_at_checked(n)
        .ok_or_else(|| Error::corrupt("truncated side column section"))?;
    *src = tail;
    Ok(head)
}

fn decode_compact_u32_strict(
    raw: &[u8],
    expected: usize,
    scratch_limit: usize,
) -> Result<Vec<u32>> {
    let need = expected.checked_mul(4).ok_or(Error::LimitExceeded(
        "decoded side compact u32 exceeds max_bytes budget",
    ))?;
    if need > scratch_limit {
        return Err(Error::LimitExceeded(
            "decoded side compact u32 exceeds max_bytes budget",
        ));
    }
    let vals = decode_compact_u32(raw, expected).map_err(|err| match err {
        Error::LimitExceeded(_) => Error::corrupt("side compact u32 length mismatch"),
        other => other,
    })?;
    if vals.len() != expected {
        return Err(Error::corrupt("side compact u32 length mismatch"));
    }
    Ok(vals)
}

fn decode_book_order_strict(
    raw: &[u8],
    expected: usize,
    dict_count: usize,
    scratch_limit: usize,
) -> Result<Vec<u32>> {
    let need = expected.checked_mul(4).ok_or(Error::LimitExceeded(
        "decoded side dict indices exceed max_bytes budget",
    ))?;
    if need > scratch_limit {
        return Err(Error::LimitExceeded(
            "decoded side dict indices exceed max_bytes budget",
        ));
    }
    decode_book_order(raw, expected, dict_count).map_err(|err| match err {
        Error::LimitExceeded(_) => Error::corrupt("side dict index stream length mismatch"),
        other => other,
    })
}

fn downcast<T: 'static>(col: &ArrayRef) -> Result<&T> {
    col.as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| Error::unsupported_schema("unexpected Arrow array type in side column"))
}
