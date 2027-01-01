//! Integration tests for Arrow tables, `LOBZ` v1 seekable containers, `LOBX`
//! time-range queries, flexible schema roles, and fail-closed corruption handling.

#![cfg(feature = "arrow")]

use arrow_array::{
    BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray, TimestampMicrosecondArray,
    TimestampMillisecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use lobz::{Error, Format, Options, Result};
use proptest::prelude::*;
use std::{io::Cursor, sync::Arc};

fn make_bybit_batch(start_ts: i64, rows: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
            false,
        ),
        Field::new(
            "cts",
            DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
            false,
        ),
        Field::new("u", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
        Field::new("is_snapshot", DataType::Boolean, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));
    let ts: Vec<i64> = (0..rows).map(|i| start_ts + (i as i64 / 4) * 50).collect();
    let cts: Vec<i64> = ts.iter().map(|&t| t - 3).collect();
    let u: Vec<i64> = (0..rows).map(|i| 100 + (i as i64 / 4)).collect();
    let seq: Vec<i64> = (0..rows).map(|i| 9000 + (i as i64 / 4) * 11).collect();
    let snap: Vec<bool> = (0..rows).map(|i| i < 4).collect();
    let side: Vec<&str> = (0..rows)
        .map(|i| if i % 4 < 2 { "bid" } else { "ask" })
        .collect();
    let price: Vec<f64> = (0..rows)
        .map(|i| {
            if i % 4 < 2 {
                100.0 - (i % 2) as f64 * 0.05
            } else {
                100.05 + (i % 2) as f64 * 0.05
            }
        })
        .collect();
    let qty: Vec<f64> = (0..rows)
        .map(|i| {
            if i % 7 == 0 {
                0.0
            } else {
                (1 + (i % 9)) as f64 * 1.25
            }
        })
        .collect();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(TimestampMillisecondArray::from(ts).with_timezone("UTC")),
            Arc::new(TimestampMillisecondArray::from(cts).with_timezone("UTC")),
            Arc::new(Int64Array::from(u)),
            Arc::new(Int64Array::from(seq)),
            Arc::new(BooleanArray::from(snap)),
            Arc::new(StringArray::from(side)),
            Arc::new(Float64Array::from(price)),
            Arc::new(Float64Array::from(qty)),
        ],
    )
    .unwrap()
}

fn concat_all(batches: &[RecordBatch]) -> RecordBatch {
    arrow_select::concat::concat_batches(batches[0].schema_ref(), batches).unwrap()
}

#[test]
fn flexible_schemas_roundtrip_exact() -> Result<()> {
    // 1. Minimal 4-column L2 schema (ts, side, price, qty)
    let min_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));
    let min_batch = RecordBatch::try_new(
        min_schema,
        vec![
            Arc::new(Int64Array::from(vec![10, 10, 20, 20])),
            Arc::new(StringArray::from(vec!["bid", "ask", "bid", "ask"])),
            Arc::new(Float64Array::from(vec![10.1, 10.2, 10.0, 10.3])),
            Arc::new(Float64Array::from(vec![5.0, 4.0, 0.0, 6.5])),
        ],
    )?;

    // 2. Tardis-like 8-column schema with constant metadata columns and microsecond timestamps
    let tardis_schema = Arc::new(Schema::new(vec![
        Field::new("exchange", DataType::Utf8, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new(
            "timestamp",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new(
            "local_timestamp",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("is_snapshot", DataType::Boolean, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("amount", DataType::Float64, false),
    ]));
    let tardis_batch = RecordBatch::try_new(
        tardis_schema,
        vec![
            Arc::new(StringArray::from(vec!["bybit"; 4])),
            Arc::new(StringArray::from(vec!["BTCUSDT"; 4])),
            Arc::new(
                TimestampMicrosecondArray::from(vec![1000, 1000, 2000, 2000]).with_timezone("UTC"),
            ),
            Arc::new(
                TimestampMicrosecondArray::from(vec![1050, 1050, 2040, 2040]).with_timezone("UTC"),
            ),
            Arc::new(BooleanArray::from(vec![true, true, false, false])),
            Arc::new(StringArray::from(vec!["ask", "bid", "ask", "bid"])),
            Arc::new(Float64Array::from(vec![
                100_000.5, 99_999.5, 100_001.0, 99_999.5,
            ])),
            Arc::new(Float64Array::from(vec![1.5, 2.25, 0.0, 3.0])),
        ],
    )?;

    // 3. Binance-like 6-column schema with Boolean side_is_bid
    let binance_schema = Arc::new(Schema::new(vec![
        Field::new("timestamp", DataType::Int64, false),
        Field::new("receipt_timestamp", DataType::Int64, false),
        Field::new("sequence_number", DataType::Int64, false),
        Field::new("side_is_bid", DataType::Boolean, false),
        Field::new("price", DataType::Float64, false),
        Field::new("size", DataType::Float64, false),
    ]));
    let binance_batch = RecordBatch::try_new(
        binance_schema,
        vec![
            Arc::new(Int64Array::from(vec![500, 500, 600, 600])),
            Arc::new(Int64Array::from(vec![510, 510, 615, 615])),
            Arc::new(Int64Array::from(vec![1, 1, 2, 2])),
            Arc::new(BooleanArray::from(vec![true, false, true, false])),
            Arc::new(Float64Array::from(vec![54.02, 54.05, 54.01, 54.06])),
            Arc::new(Float64Array::from(vec![10.5, 12.25, 0.0, 8.75])),
        ],
    )?;

    let opts = Options::default();
    for batch in [min_batch, tardis_batch, binance_batch] {
        for fmt in [Format::Single, Format::Blocked] {
            let mut buf = Vec::new();
            opts.encode([Ok(batch.clone())], &mut buf, fmt)?;
            let mut out = Vec::new();
            opts.decode(Cursor::new(&buf), |b| {
                out.push(b);
                Ok(())
            })?;
            assert_eq!(out.len(), 1);
            assert_eq!(out[0], batch);
        }
    }
    Ok(())
}

#[test]
fn blocked_multi_worker_inspect_verify_and_indexed_range_skip() -> Result<()> {
    // 1,000 rows split into 5 parts of 200 rows each.
    // Timestamps span 10_000 ..= 10_000 + 249 * 50 = 22_450.
    let full = make_bybit_batch(10_000, 1_000);
    let slices = [
        full.slice(0, 130),
        full.slice(130, 310),
        full.slice(440, 260),
        full.slice(700, 300),
    ];

    let opts = Options {
        workers: 4,
        rows: 200,
        max_bytes: 16 << 20,
    };
    let mut archive = Vec::new();
    let written_parts = opts.encode(slices.into_iter().map(Ok), &mut archive, Format::Blocked)?;
    assert_eq!(written_parts.len(), 5);

    // O(1) inspect returns exact counts, time range, and schema.
    let info = opts.inspect(Cursor::new(&archive))?;
    assert_eq!(info.format, Format::Blocked);
    assert_eq!(info.total_rows, 1_000);
    assert_eq!(info.parts, written_parts);
    assert_eq!(info.min_ts, 10_000);
    assert_eq!(info.max_ts, 22_450);
    assert_eq!(info.schema, full.schema());

    // Full verify succeeds.
    let verified = opts.verify(Cursor::new(&archive))?;
    assert_eq!(verified, info);

    // Full decode matches exact original batch.
    let mut decoded = Vec::new();
    opts.decode(Cursor::new(&archive), |b| {
        decoded.push(b);
        Ok(())
    })?;
    assert_eq!(concat_all(&decoded), full);

    // Range query crossing parts 1 and 2 (inclusive bounds).
    let lo = 13_000i64;
    let hi = 17_500i64;
    let mut ranged = Vec::new();
    opts.decode_range(Cursor::new(&archive), Some(lo), Some(hi), |b| {
        ranged.push(b);
        Ok(())
    })?;
    let got_range = concat_all(&ranged);

    // Independently compute expected rows from `full`.
    let ts_arr = full
        .column(0)
        .as_any()
        .downcast_ref::<TimestampMillisecondArray>()
        .unwrap();
    let mask = BooleanArray::from_iter((0..full.num_rows()).map(|i| {
        let t = ts_arr.value(i);
        Some(t >= lo && t <= hi)
    }));
    let expected_range = arrow_select::filter::filter_record_batch(&full, &mask)?;
    assert_eq!(got_range, expected_range);
    assert!(got_range.num_rows() > 0 && got_range.num_rows() < full.num_rows());

    // Out-of-range query returns zero batches without error.
    let mut empty = Vec::new();
    opts.decode_range(Cursor::new(&archive), Some(99_000), Some(100_000), |b| {
        empty.push(b);
        Ok(())
    })?;
    assert_eq!(empty.len(), 0);

    // Inverted range fails closed with InvalidOptions.
    assert!(matches!(
        opts.decode_range(Cursor::new(&archive), Some(hi), Some(lo), |_| Ok(())),
        Err(Error::InvalidOptions(_))
    ));

    // Falsifiable proof that `decode_range` genuinely skips non-overlapping parts:
    // corrupt a byte inside part 4 (far after `hi = 17_500`) — `decode_range` for
    // `[lo, hi]` must STILL succeed with identical data, while `verify` / full
    // `decode` must reject the corrupted archive!
    let mut corrupted = archive.clone();
    let p4 = written_parts[4];
    let target = (p4.offset + u64::from(p4.len) / 2) as usize;
    corrupted[target] ^= 0xFF;

    let mut skipped = Vec::new();
    opts.decode_range(Cursor::new(&corrupted), Some(lo), Some(hi), |b| {
        skipped.push(b);
        Ok(())
    })?;
    assert_eq!(concat_all(&skipped), expected_range);
    assert!(matches!(
        opts.verify(Cursor::new(&corrupted)),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        opts.decode(Cursor::new(&corrupted), |_| Ok(())),
        Err(Error::CorruptData(_))
    ));

    // Conversely, corrupting a selected part (part 2) MUST be caught by `decode_range`!
    let mut corrupted_hit = archive.clone();
    let p2 = written_parts[2];
    corrupted_hit[(p2.offset + u64::from(p2.len) / 2) as usize] ^= 0xFF;
    assert!(matches!(
        opts.decode_range(Cursor::new(&corrupted_hit), Some(lo), Some(hi), |_| Ok(())),
        Err(Error::CorruptData(_))
    ));
    Ok(())
}

#[test]
fn footer_tampering_and_limits_fail_closed() -> Result<()> {
    let full = make_bybit_batch(1_000, 120);
    let opts = Options {
        workers: 1,
        rows: 60,
        max_bytes: 8 << 20,
    };
    let mut archive = Vec::new();
    opts.encode([Ok(full)], &mut archive, Format::Blocked)?;

    // Tamper min_ts in the LOBX footer and recompute file CRC:
    // both `inspect` (checks part 0 header) and `decode` (checks every part) must reject!
    let footer_start = archive.len() - 12 - (4 + 2 * 32);
    let mut tampered = archive.clone();
    // Part 0 min_ts lives at footer_start + 4 (part_count) + 16 (offset+len+rows).
    let min_ts_pos = footer_start + 4 + 16;
    tampered[min_ts_pos] ^= 1;
    let body_len = tampered.len() - 4;
    let crc = crc32fast::hash(&tampered[..body_len]);
    tampered[body_len..].copy_from_slice(&crc.to_le_bytes());

    assert!(matches!(
        opts.inspect(Cursor::new(&tampered)),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        opts.decode(Cursor::new(&tampered), |_| Ok(())),
        Err(Error::CorruptData(_))
    ));

    // Tighter row limit on read must fail with LimitExceeded.
    let tight = Options {
        workers: 1,
        rows: 30,
        max_bytes: 8 << 20,
    };
    assert!(matches!(
        tight.decode(Cursor::new(&archive), |_| Ok(())),
        Err(Error::LimitExceeded(_))
    ));
    Ok(())
}

proptest! {
    #[test]
    fn prop_arbitrary_bytes_never_panic_container_apis(data in prop::collection::vec(any::<u8>(), 0..512)) {
        let opts = Options {
            workers: 1,
            rows: 4096,
            max_bytes: 1 << 20,
        };
        let _ = opts.inspect(Cursor::new(&data));
        let _ = opts.decode(Cursor::new(&data), |_| Ok(()));
        let _ = opts.decode_range(Cursor::new(&data), Some(0), Some(1000), |_| Ok(()));
    }
}
