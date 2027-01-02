//! Integration tests for Arrow tables, `LOBZ` v1 seekable containers, `LOBX`
//! time-range queries, flexible schema roles, and fail-closed corruption handling.

#![cfg(feature = "arrow")]

use arrow_array::{
    Array, BinaryArray, BooleanArray, Decimal128Array, Float32Array, Float64Array, Int8Array,
    Int16Array, Int32Array, Int64Array, LargeStringArray, RecordBatch, StringArray,
    StringViewArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array,
    UInt64Array,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use lobz::{
    BookState, CONTAINER_FLAG_SEEDED, EncodeMode, Error, Format, Options, PartFrames, Result,
    core::{BookBbo, BookEvent},
};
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
    let ts: Vec<i64> = Vec::from_fn(rows, |i| start_ts + (i as i64 / 4) * 50);
    let cts: Vec<i64> = ts.iter().map(|&t| t - 3).collect();
    let u: Vec<i64> = Vec::from_fn(rows, |i| 100 + (i as i64 / 4));
    let seq: Vec<i64> = Vec::from_fn(rows, |i| 9000 + (i as i64 / 4) * 11);
    let snap: Vec<bool> = Vec::from_fn(rows, |i| i < 4);
    let side: Vec<&str> = Vec::from_fn(rows, |i| if i % 4 < 2 { "bid" } else { "ask" });
    let price: Vec<f64> = Vec::from_fn(rows, |i| {
        if i % 4 < 2 {
            100.0 - (i % 2) as f64 * 0.05
        } else {
            100.05 + (i % 2) as f64 * 0.05
        }
    });
    let qty: Vec<f64> = Vec::from_fn(rows, |i| {
        if i.is_multiple_of(7) {
            0.0
        } else {
            (1 + (i % 9)) as f64 * 1.25
        }
    });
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
            for mode in [EncodeMode::Optimal, EncodeMode::Fast] {
                let mut buf = Vec::new();
                opts.encode_with_mode([Ok(batch.clone())], &mut buf, fmt, mode)?;
                let mut out = Vec::new();
                opts.decode(Cursor::new(&buf), |b| {
                    out.push(b);
                    Ok(())
                })?;
                assert_eq!(out.len(), 1);
                assert_eq!(out[0], batch);
                let _ = opts.verify(Cursor::new(&buf))?;
            }
        }
    }
    Ok(())
}

fn assert_events_match_bybit_batch(events: &[BookEvent], batch: &RecordBatch) {
    assert_eq!(events.len(), batch.num_rows());
    let ts = batch
        .column(0)
        .as_any()
        .downcast_ref::<TimestampMillisecondArray>()
        .unwrap();
    let cts = batch
        .column(1)
        .as_any()
        .downcast_ref::<TimestampMillisecondArray>()
        .unwrap();
    let u = batch
        .column(2)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let seq = batch
        .column(3)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let snap = batch
        .column(4)
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();
    let side = batch
        .column(5)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let price = batch
        .column(6)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let qty = batch
        .column(7)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();

    for (i, ev) in events.iter().enumerate() {
        assert_eq!(ev.ts, ts.value(i));
        assert_eq!(ev.cts, cts.value(i));
        assert_eq!(ev.u, u.value(i));
        assert_eq!(ev.seq, seq.value(i));
        assert_eq!(ev.is_snapshot, snap.value(i));
        assert_eq!(ev.is_bid, side.value(i) == "bid");
        assert_eq!(ev.price_f64().to_bits(), price.value(i).to_bits());
        assert_eq!(ev.qty_f64().to_bits(), qty.value(i).to_bits());
    }
}

#[test]
fn container_decode_events_and_decode_meta_full_range_workers_and_skip() -> Result<()> {
    let full = make_bybit_batch(10_000, 1_000);
    let lo = 13_000i64;
    let hi = 17_500i64;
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

    for mode in [EncodeMode::Optimal, EncodeMode::Fast] {
        for fmt in [Format::Single, Format::Blocked] {
            let write_opts = Options {
                workers: 2,
                rows: if fmt == Format::Single { 1_000 } else { 200 },
                max_bytes: 16 << 20,
                ..Options::default()
            };
            let mut archive = Vec::new();
            let written_parts =
                write_opts.encode_with_mode([Ok(full.clone())], &mut archive, fmt, mode)?;

            for workers in [1usize, 4] {
                let opts = Options {
                    workers,
                    rows: 1_000,
                    max_bytes: 16 << 20,
                    ..Options::default()
                };

                // Full decode_events matches full batch bit-for-bit.
                let mut events = Vec::new();
                opts.decode_events(Cursor::new(&archive), |ev| {
                    events.push(ev);
                    Ok(())
                })?;
                assert_events_match_bybit_batch(&events, &full);

                // Range decode_events matches filtered batch bit-for-bit.
                let mut ranged_events = Vec::new();
                opts.decode_events_range(Cursor::new(&archive), Some(lo), Some(hi), |ev| {
                    ranged_events.push(ev);
                    Ok(())
                })?;
                assert_events_match_bybit_batch(&ranged_events, &expected_range);

                // Out-of-range yields 0 events; inverted range yields InvalidOptions.
                let mut empty = 0usize;
                opts.decode_events_range(
                    Cursor::new(&archive),
                    Some(99_000),
                    Some(100_000),
                    |_| {
                        empty += 1;
                        Ok(())
                    },
                )?;
                assert_eq!(empty, 0);
                assert!(matches!(
                    opts.decode_events_range(Cursor::new(&archive), Some(hi), Some(lo), |_| Ok(())),
                    Err(Error::InvalidOptions(_))
                ));

                // Early stop propagates caller error cleanly.
                let mut seen = 0usize;
                let stop = opts.decode_events(Cursor::new(&archive), |_| {
                    seen += 1;
                    if seen == 25 {
                        return Err(Error::InvalidOptions("stop"));
                    }
                    Ok(())
                });
                assert!(matches!(stop, Err(Error::InvalidOptions("stop"))));
                assert_eq!(seen, 25);

                // Full decode_meta matches exact parts, frame row counts, and timestamps.
                let mut meta_parts: Vec<PartFrames> = Vec::new();
                opts.decode_meta(Cursor::new(&archive), |pf| {
                    meta_parts.push(pf);
                    Ok(())
                })?;
                assert_eq!(meta_parts.len(), written_parts.len());
                let mut row_cursor = 0usize;
                for (pf, expected_part) in meta_parts.iter().zip(&written_parts) {
                    assert_eq!(&pf.part, expected_part);
                    let mut part_rows = 0usize;
                    for f in &pf.frames {
                        let count = f.bids as usize + f.asks as usize;
                        for j in 0..count {
                            assert_eq!(f.ts as i64, ts_arr.value(row_cursor + j));
                        }
                        row_cursor += count;
                        part_rows += count;
                    }
                    assert_eq!(part_rows as u32, expected_part.rows);
                }
                assert_eq!(row_cursor, full.num_rows());

                // Range decode_meta matches exact filtered rows and timestamps.
                let mut ranged_meta: Vec<PartFrames> = Vec::new();
                opts.decode_meta_range(Cursor::new(&archive), Some(lo), Some(hi), |pf| {
                    ranged_meta.push(pf);
                    Ok(())
                })?;
                let ranged_meta_rows: usize = ranged_meta
                    .iter()
                    .flat_map(|pf| &pf.frames)
                    .map(|f| {
                        assert!((f.ts as i64) >= lo && (f.ts as i64) <= hi);
                        f.bids as usize + f.asks as usize
                    })
                    .sum();
                assert_eq!(ranged_meta_rows, expected_range.num_rows());

                // Inverted range on decode_meta_range fails closed.
                assert!(matches!(
                    opts.decode_meta_range(Cursor::new(&archive), Some(hi), Some(lo), |_| Ok(())),
                    Err(Error::InvalidOptions(_))
                ));
            }

            if fmt == Format::Blocked {
                // Corrupt part 4 (outside [lo, hi]): range queries must skip it and succeed,
                // while full queries must reject with CorruptData.
                let mut corrupted = archive.clone();
                let p4 = written_parts[4];
                corrupted[(p4.offset + u64::from(p4.len) / 2) as usize] ^= 0xFF;

                let opts = Options {
                    workers: 2,
                    rows: 1_000,
                    max_bytes: 16 << 20,
                    ..Options::default()
                };
                let mut ev_skip = Vec::new();
                opts.decode_events_range(Cursor::new(&corrupted), Some(lo), Some(hi), |ev| {
                    ev_skip.push(ev);
                    Ok(())
                })?;
                assert_events_match_bybit_batch(&ev_skip, &expected_range);

                let mut meta_skip = Vec::new();
                opts.decode_meta_range(Cursor::new(&corrupted), Some(lo), Some(hi), |pf| {
                    meta_skip.push(pf);
                    Ok(())
                })?;
                let meta_skip_rows: usize = meta_skip
                    .iter()
                    .flat_map(|pf| &pf.frames)
                    .map(|f| f.bids as usize + f.asks as usize)
                    .sum();
                assert_eq!(meta_skip_rows, expected_range.num_rows());

                assert!(matches!(
                    opts.decode_events(Cursor::new(&corrupted), |_| Ok(())),
                    Err(Error::CorruptData(_))
                ));
                assert!(matches!(
                    opts.decode_meta(Cursor::new(&corrupted), |_| Ok(())),
                    Err(Error::CorruptData(_))
                ));

                // Corrupt selected part 2: both range queries MUST reject with CorruptData!
                let mut corrupted_hit = archive.clone();
                let p2 = written_parts[2];
                corrupted_hit[(p2.offset + u64::from(p2.len) / 2) as usize] ^= 0xFF;
                assert!(matches!(
                    opts.decode_events_range(
                        Cursor::new(&corrupted_hit),
                        Some(lo),
                        Some(hi),
                        |_| { Ok(()) }
                    ),
                    Err(Error::CorruptData(_))
                ));
                assert!(matches!(
                    opts.decode_meta_range(Cursor::new(&corrupted_hit), Some(lo), Some(hi), |_| {
                        Ok(())
                    }),
                    Err(Error::CorruptData(_))
                ));
            }
        }
    }
    Ok(())
}

#[test]
fn decode_events_preserves_exact_f64_across_parts_with_different_scales() -> Result<()> {
    // Part 0 needs p_scale = 2, q_scale = 3; Part 1 needs p_scale = 1, q_scale = 0.
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));
    let prices = [100.05, 100.15, 101.5, 102.0];
    let qtys = [1.125, 2.375, 5.0, 9.0];
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![10, 10, 20, 20])),
            Arc::new(StringArray::from(vec!["bid", "ask", "bid", "ask"])),
            Arc::new(Float64Array::from(prices.to_vec())),
            Arc::new(Float64Array::from(qtys.to_vec())),
        ],
    )?;

    let opts = Options {
        workers: 1,
        rows: 2,
        max_bytes: 1 << 20,
        ..Options::default()
    };
    let mut archive = Vec::new();
    let parts = opts.encode([Ok(batch)], &mut archive, Format::Blocked)?;
    assert_eq!(parts.len(), 2);

    let mut events = Vec::new();
    opts.decode_events(Cursor::new(&archive), |ev| {
        events.push(ev);
        Ok(())
    })?;
    assert_eq!(events.len(), 4);
    assert_eq!((events[0].p_scale, events[0].q_scale), (2, 3));
    assert_eq!((events[2].p_scale, events[2].q_scale), (1, 0));
    for (i, ev) in events.iter().enumerate() {
        assert_eq!(ev.price_f64().to_bits(), prices[i].to_bits());
        assert_eq!(ev.qty_f64().to_bits(), qtys[i].to_bits());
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
        ..Options::default()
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
    std::assert_matches!(
        opts.decode_range(Cursor::new(&archive), Some(hi), Some(lo), |_| Ok(())),
        Err(Error::InvalidOptions(_))
    );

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
    std::assert_matches!(
        opts.verify(Cursor::new(&corrupted)),
        Err(Error::CorruptData(_))
    );
    std::assert_matches!(
        opts.decode(Cursor::new(&corrupted), |_| Ok(())),
        Err(Error::CorruptData(_))
    );

    // Conversely, corrupting a selected part (part 2) MUST be caught by `decode_range`!
    let mut corrupted_hit = archive.clone();
    let p2 = written_parts[2];
    corrupted_hit[(p2.offset + u64::from(p2.len) / 2) as usize] ^= 0xFF;
    std::assert_matches!(
        opts.decode_range(Cursor::new(&corrupted_hit), Some(lo), Some(hi), |_| Ok(())),
        Err(Error::CorruptData(_))
    );
    Ok(())
}

#[test]
fn footer_tampering_and_limits_fail_closed() -> Result<()> {
    let full = make_bybit_batch(1_000, 120);
    let opts = Options {
        workers: 1,
        rows: 60,
        max_bytes: 8 << 20,
        ..Options::default()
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

    std::assert_matches!(
        opts.inspect(Cursor::new(&tampered)),
        Err(Error::CorruptData(_))
    );
    std::assert_matches!(
        opts.decode(Cursor::new(&tampered), |_| Ok(())),
        Err(Error::CorruptData(_))
    );
    let mut emitted_on_tampered = 0usize;
    std::assert_matches!(
        opts.decode_events(Cursor::new(&tampered), |_| {
            emitted_on_tampered += 1;
            Ok(())
        }),
        Err(Error::CorruptData(_))
    );
    assert_eq!(emitted_on_tampered, 0);
    std::assert_matches!(
        opts.decode_meta(Cursor::new(&tampered), |_| Ok(())),
        Err(Error::CorruptData(_))
    );

    // Forged LOBX footer with `rows = u32::MAX` and valid container CRC32 must
    // fail closed without attempting a giant pre-allocation (including workers > 1).
    let mut forged_rows = archive.clone();
    // Part 0 `rows` lives at footer_start + 4 (part_count) + 12 (offset + len).
    let rows_pos = footer_start + 4 + 12;
    forged_rows[rows_pos..rows_pos + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    let body_len = forged_rows.len() - 4;
    let crc = crc32fast::hash(&forged_rows[..body_len]);
    forged_rows[body_len..].copy_from_slice(&crc.to_le_bytes());

    for workers in [1usize, 2] {
        let par_opts = Options {
            workers,
            rows: 60,
            max_bytes: 8 << 20,
            ..Options::default()
        };
        let mut emitted = 0usize;
        std::assert_matches!(
            par_opts.decode_events(Cursor::new(&forged_rows), |_| {
                emitted += 1;
                Ok(())
            }),
            Err(Error::CorruptData(_))
        );
        assert_eq!(emitted, 0);
        std::assert_matches!(
            par_opts.decode_events_range(
                Cursor::new(&forged_rows),
                Some(1_000),
                Some(10_000),
                |_| {
                    emitted += 1;
                    Ok(())
                }
            ),
            Err(Error::CorruptData(_))
        );
        assert_eq!(emitted, 0);
        std::assert_matches!(
            par_opts.decode_meta(Cursor::new(&forged_rows), |_| Ok(())),
            Err(Error::CorruptData(_))
        );
        std::assert_matches!(
            par_opts.decode_meta_range(
                Cursor::new(&forged_rows),
                Some(1_000),
                Some(10_000),
                |_| Ok(())
            ),
            Err(Error::CorruptData(_))
        );
    }

    // Tighter row limit on read must fail with LimitExceeded.
    let tight = Options {
        workers: 1,
        rows: 30,
        max_bytes: 8 << 20,
        ..Options::default()
    };
    std::assert_matches!(
        tight.decode(Cursor::new(&archive), |_| Ok(())),
        Err(Error::LimitExceeded(_))
    );
    std::assert_matches!(
        tight.verify(Cursor::new(&archive)),
        Err(Error::LimitExceeded(_))
    );
    std::assert_matches!(
        tight.decode_events(Cursor::new(&archive), |_| Ok(())),
        Err(Error::LimitExceeded(_))
    );
    std::assert_matches!(
        tight.decode_meta(Cursor::new(&archive), |_| Ok(())),
        Err(Error::LimitExceeded(_))
    );
    Ok(())
}

#[test]
fn verify_single_pass_catches_trailer_crc_prefix_budget_and_recycles_events() -> Result<()> {
    let full = make_bybit_batch(10_000, 600);
    let encode_opts = Options {
        workers: 4,
        rows: 100,
        max_bytes: 8 << 20,
        ..Options::default()
    };
    let mut archive = Vec::new();
    let written = encode_opts.encode([Ok(full.clone())], &mut archive, Format::Blocked)?;
    assert_eq!(written.len(), 6);

    let info = encode_opts.inspect(Cursor::new(&archive))?;
    for workers in [1usize, 4] {
        let opts = Options {
            workers,
            rows: 100,
            max_bytes: 8 << 20,
            ..Options::default()
        };
        assert_eq!(opts.verify(Cursor::new(&archive))?, info);
    }

    // Flip only the trailing whole-file CRC32 while every part CRC remains intact.
    let mut bad_trailer = archive.clone();
    let last = bad_trailer.len() - 1;
    bad_trailer[last] ^= 0x01;
    for workers in [1usize, 4] {
        let opts = Options {
            workers,
            rows: 100,
            max_bytes: 8 << 20,
            ..Options::default()
        };
        std::assert_matches!(
            opts.verify(Cursor::new(&bad_trailer)),
            Err(Error::CorruptData(_))
        );
    }

    // Flip only an inline part length prefix immediately before part 3.
    let mut bad_prefix = archive.clone();
    bad_prefix[written[3].offset as usize - 4] ^= 0x01;
    std::assert_matches!(
        encode_opts.verify(Cursor::new(&bad_prefix)),
        Err(Error::CorruptData(_))
    );

    // Logical Arrow byte limit smaller than expanded columns (but larger than compressed part).
    let max_compressed = written.iter().map(|p| p.len as usize).max().unwrap_or(0);
    let tight_budget = Options {
        workers: 2,
        rows: 100,
        max_bytes: max_compressed + 64,
        ..Options::default()
    };
    std::assert_matches!(
        tight_budget.verify(Cursor::new(&archive)),
        Err(Error::LimitExceeded(_))
    );

    // Parallel `decode_events` recycling buffers across 6 parts must match single-worker output.
    let mut ev_1 = Vec::new();
    Options {
        workers: 1,
        rows: 100,
        max_bytes: 8 << 20,
        ..Options::default()
    }
    .decode_events(Cursor::new(&archive), |ev| {
        ev_1.push(ev);
        Ok(())
    })?;
    let mut ev_4 = Vec::new();
    encode_opts.decode_events(Cursor::new(&archive), |ev| {
        ev_4.push(ev);
        Ok(())
    })?;
    assert_eq!(ev_4, ev_1);
    assert_events_match_bybit_batch(&ev_4, &full);
    Ok(())
}

#[test]
fn decode_range_handles_sorted_and_unsorted_timestamps() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("side_is_bid", DataType::Boolean, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![200, 200, 100, 300, 150, 250, 100])),
            Arc::new(BooleanArray::from(vec![
                true, false, true, false, true, false, true,
            ])),
            Arc::new(Float64Array::from(vec![
                100.0, 100.5, 99.5, 101.0, 100.0, 100.5, 99.0,
            ])),
            Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])),
        ],
    )?;
    let opts = Options {
        workers: 1,
        rows: 16,
        max_bytes: 1 << 20,
        ..Options::default()
    };
    let mut archive = Vec::new();
    opts.encode([Ok(batch)], &mut archive, Format::Single)?;

    let mut filtered = Vec::new();
    opts.decode_range(Cursor::new(&archive), Some(150), Some(250), |b| {
        filtered.push(b);
        Ok(())
    })?;
    let got = concat_all(&filtered);
    let ts = got.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
    assert_eq!(ts.values(), &[200, 200, 150, 250]);
    Ok(())
}

proptest! {
    #[test]
    fn prop_arbitrary_bytes_never_panic_container_apis(data in prop::collection::vec(any::<u8>(), 0..512)) {
        let opts = Options {
            workers: 1,
            rows: 4096,
            max_bytes: 1 << 20,
            ..Options::default()
        };
        let _ = opts.inspect(Cursor::new(&data));
        let _ = opts.verify(Cursor::new(&data));
        let _ = opts.decode(Cursor::new(&data), |_| Ok(()));
        let _ = opts.decode_range(Cursor::new(&data), Some(0), Some(1000), |_| Ok(()));
        let _ = opts.decode_events(Cursor::new(&data), |_| Ok(()));
        let _ = opts.decode_events_range(Cursor::new(&data), Some(0), Some(1000), |_| Ok(()));
        let _ = opts.decode_meta(Cursor::new(&data), |_| Ok(()));
        let _ = opts.decode_meta_range(Cursor::new(&data), Some(0), Some(1000), |_| Ok(()));
        let _ = opts.decode_filtered(Cursor::new(&data), Some(0), Some(1000), Some("BTC"), |_| Ok(()));
        let _ = opts.decode_events_filtered(Cursor::new(&data), Some(0), Some(1000), Some("BTC"), |_| Ok(()));
        let _ = opts.decode_meta_filtered(Cursor::new(&data), Some(0), Some(1000), Some("BTC"), |_| Ok(()));
        let _ = opts.decode_seed_filtered(Cursor::new(&data), Some(0), None);
        let _ = opts.decode_seed_filtered(Cursor::new(&data), Some(0), Some("BTC"));
        let _ = opts.decode_events_with_bbo_filtered(Cursor::new(&data), Some(0), Some(1000), None, |_, _| Ok(()));
        let _ = opts.decode_events_with_bbo_filtered(Cursor::new(&data), Some(0), Some(1000), Some("BTC"), |_, _| Ok(()));
        let _ = opts.decode_events_with_book_filtered(Cursor::new(&data), Some(0), Some(1000), None, |_, _| Ok(()));
        let mut salvaged = Vec::new();
        let _ = opts.salvage(Cursor::new(&data), &mut salvaged);
    }
}

#[test]
fn arrow_int64_uint64_and_decimal128_roundtrip_and_reject_invalid() -> Result<()> {
    let opts = Options {
        workers: 2,
        rows: 100,
        max_bytes: 16 << 20,
        ..Options::default()
    };

    // 1. Decimal128(20, 8) price + Decimal128(24, 12) qty with exact values exceeding f64 precision.
    let dec_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Decimal128(20, 8), false),
        Field::new("qty", DataType::Decimal128(24, 12), false),
    ]));
    let dec_batch = RecordBatch::try_new(
        dec_schema,
        vec![
            Arc::new(Int64Array::from(vec![1000, 1000, 2000, 2000])),
            Arc::new(StringArray::from(vec!["bid", "ask", "bid", "ask"])),
            Arc::new(
                Decimal128Array::from(vec![
                    9_000_000_000_001i128,
                    9_000_000_000_005,
                    9_000_000_000_002,
                    9_000_000_000_009,
                ])
                .with_precision_and_scale(20, 8)?,
            ),
            Arc::new(
                Decimal128Array::from(vec![
                    900_000_000_000_000_007i128,
                    123_456_789_012_345,
                    0,
                    999_999_999_999_999_999,
                ])
                .with_precision_and_scale(24, 12)?,
            ),
        ],
    )?;

    for fmt in [Format::Single, Format::Blocked] {
        let mut buf = Vec::new();
        opts.encode([Ok(dec_batch.clone())], &mut buf, fmt)?;
        opts.verify(Cursor::new(&buf))?;
        let mut out = Vec::new();
        opts.decode(Cursor::new(&buf), |b| {
            out.push(b);
            Ok(())
        })?;
        assert_eq!(concat_all(&out), dec_batch);

        let mut events = Vec::new();
        opts.decode_events(Cursor::new(&buf), |ev| {
            events.push(ev);
            Ok(())
        })?;
        assert_eq!(events.len(), 4);
        assert_eq!((events[0].p_scale, events[0].q_scale), (8, 12));
        assert_eq!(events[0].price_ticks, 9_000_000_000_001);
        assert_eq!(events[3].qty_lots, 999_999_999_999_999_999);
    }

    // 1b. Decimal128 with precision < 18 exercises DecimalCheckSink in verify_part.
    let small_dec_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Decimal128(10, 4), false),
        Field::new("qty", DataType::Decimal128(8, 3), false),
    ]));
    let small_dec_batch = RecordBatch::try_new(
        small_dec_schema,
        vec![
            Arc::new(Int64Array::from(vec![100, 100, 200, 200])),
            Arc::new(StringArray::from(vec!["AAA", "AAA", "BBB", "BBB"])),
            Arc::new(StringArray::from(vec!["bid", "ask", "bid", "ask"])),
            Arc::new(
                Decimal128Array::from(vec![123_4500i128, 123_5000, 99_1000, 99_2000])
                    .with_precision_and_scale(10, 4)?,
            ),
            Arc::new(
                Decimal128Array::from(vec![1_000i128, 2_500, 0, 99_999_999])
                    .with_precision_and_scale(8, 3)?,
            ),
        ],
    )?;
    for fmt in [Format::Single, Format::Blocked] {
        let mut buf = Vec::new();
        opts.encode([Ok(small_dec_batch.clone())], &mut buf, fmt)?;
        let info = opts.inspect(Cursor::new(&buf))?;
        assert_eq!(opts.verify(Cursor::new(&buf))?, info);
    }

    // 2. Mixed Int64 price + UInt64 qty.
    let int_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("side_is_bid", DataType::Boolean, false),
        Field::new("price", DataType::Int64, false),
        Field::new("qty", DataType::UInt64, false),
    ]));
    let int_batch = RecordBatch::try_new(
        int_schema,
        vec![
            Arc::new(Int64Array::from(vec![10, 10, 20, 20])),
            Arc::new(BooleanArray::from(vec![true, false, true, false])),
            Arc::new(Int64Array::from(vec![500_000, 500_010, 499_995, 500_020])),
            Arc::new(UInt64Array::from(vec![
                100u64,
                250,
                0,
                999_999_999_999_999_999,
            ])),
        ],
    )?;
    let mut buf = Vec::new();
    opts.encode([Ok(int_batch.clone())], &mut buf, Format::Blocked)?;
    let mut out = Vec::new();
    opts.decode(Cursor::new(&buf), |b| {
        out.push(b);
        Ok(())
    })?;
    assert_eq!(concat_all(&out), int_batch);

    // 3. Negative Int64 qty, UInt64 >= 10^18, and Decimal128 scale > 18 are rejected cleanly;
    //    negative Int64/Decimal128/Float64 prices (e.g. calendar spreads) roundtrip losslessly.
    let neg_qty_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("side_is_bid", DataType::Boolean, false),
        Field::new("price", DataType::Int64, false),
        Field::new("qty", DataType::Int64, false),
    ]));
    let neg_batch = RecordBatch::try_new(
        neg_qty_schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![10])),
            Arc::new(BooleanArray::from(vec![true])),
            Arc::new(Int64Array::from(vec![100])),
            Arc::new(Int64Array::from(vec![-1])),
        ],
    )?;
    assert!(matches!(
        opts.encode([Ok(neg_batch)], &mut Vec::new(), Format::Single),
        Err(Error::InvalidInput(_))
    ));

    let neg_price_batch = RecordBatch::try_new(
        neg_qty_schema,
        vec![
            Arc::new(Int64Array::from(vec![10, 10, 20, 20])),
            Arc::new(BooleanArray::from(vec![true, false, true, false])),
            Arc::new(Int64Array::from(vec![-50, 25, -100, 0])),
            Arc::new(Int64Array::from(vec![10, 20, 0, 30])),
        ],
    )?;
    let mut neg_price_buf = Vec::new();
    opts.encode(
        [Ok(neg_price_batch.clone())],
        &mut neg_price_buf,
        Format::Blocked,
    )?;
    opts.verify(Cursor::new(&neg_price_buf))?;
    let mut neg_price_out = Vec::new();
    opts.decode(Cursor::new(&neg_price_buf), |b| {
        neg_price_out.push(b);
        Ok(())
    })?;
    assert_eq!(concat_all(&neg_price_out), neg_price_batch);

    let neg_dec_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("side_is_bid", DataType::Boolean, false),
        Field::new("price", DataType::Decimal128(10, 2), false),
        Field::new("qty", DataType::Decimal128(10, 2), false),
    ]));
    let neg_dec_batch = RecordBatch::try_new(
        neg_dec_schema,
        vec![
            Arc::new(Int64Array::from(vec![10, 10, 20, 20])),
            Arc::new(BooleanArray::from(vec![true, false, true, false])),
            Arc::new(
                Decimal128Array::from(vec![-5025i128, -4975, 0, 1250])
                    .with_precision_and_scale(10, 2)?,
            ),
            Arc::new(
                Decimal128Array::from(vec![100i128, 250, 0, 500])
                    .with_precision_and_scale(10, 2)?,
            ),
        ],
    )?;
    let mut neg_dec_buf = Vec::new();
    opts.encode(
        [Ok(neg_dec_batch.clone())],
        &mut neg_dec_buf,
        Format::Single,
    )?;
    opts.verify(Cursor::new(&neg_dec_buf))?;
    let mut neg_dec_out = Vec::new();
    opts.decode(Cursor::new(&neg_dec_buf), |b| {
        neg_dec_out.push(b);
        Ok(())
    })?;
    assert_eq!(concat_all(&neg_dec_out), neg_dec_batch);

    let overflow_batch = RecordBatch::try_new(
        int_batch.schema(),
        vec![
            Arc::new(Int64Array::from(vec![10])),
            Arc::new(BooleanArray::from(vec![true])),
            Arc::new(Int64Array::from(vec![100])),
            Arc::new(UInt64Array::from(vec![1_000_000_000_000_000_000u64])),
        ],
    )?;
    assert!(matches!(
        opts.encode([Ok(overflow_batch)], &mut Vec::new(), Format::Single),
        Err(Error::InvalidInput(_))
    ));

    let bad_dec_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("side_is_bid", DataType::Boolean, false),
        Field::new("price", DataType::Decimal128(30, 19), false),
        Field::new("qty", DataType::Float64, false),
    ]));
    let bad_dec_batch = RecordBatch::try_new(
        bad_dec_schema,
        vec![
            Arc::new(Int64Array::from(vec![10])),
            Arc::new(BooleanArray::from(vec![true])),
            Arc::new(Decimal128Array::from(vec![100i128]).with_precision_and_scale(30, 19)?),
            Arc::new(Float64Array::from(vec![1.0])),
        ],
    )?;
    assert!(matches!(
        opts.encode([Ok(bad_dec_batch)], &mut Vec::new(), Format::Single),
        Err(Error::UnsupportedSchema(_))
    ));
    Ok(())
}

#[test]
fn multi_symbol_interleaved_mixed_modes_and_o1_seek_skip() -> Result<()> {
    // Mix 3 books in ONE interleaved table:
    // - (binance, BTC-USDT): periodic top-10 snapshots (triggers Snapshot-Diff!)
    // - (okx, ETH-USDT): delta updates with qty == 0 (Delta mode!)
    // - (kraken, PEPE-USDT): 12-decimal meme-coin prices (completely different p_scale & price_lo!)
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("exchange", DataType::Utf8, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("is_snapshot", DataType::Boolean, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));

    let mut ts = Vec::new();
    let mut exch = Vec::new();
    let mut sym = Vec::new();
    let mut snap = Vec::new();
    let mut side = Vec::new();
    let mut price = Vec::new();
    let mut qty = Vec::new();

    for f in 0..30usize {
        let t = 10_000 + (f as i64) * 100;
        // 1. BTC periodic top-10 snapshot (strictly sorted, qty > 0)
        for lvl in 0..10usize {
            ts.push(t);
            exch.push("binance");
            sym.push("BTC-USDT");
            snap.push(true);
            side.push("bid");
            price.push(90_000.0 - (lvl as f64) * 0.5);
            qty.push(if lvl == 0 && f % 4 == 0 {
                2.5 + (f % 3) as f64 * 0.25
            } else {
                1.0 + (lvl as f64) * 0.1
            });
        }
        for lvl in 0..10usize {
            ts.push(t);
            exch.push("binance");
            sym.push("BTC-USDT");
            snap.push(true);
            side.push("ask");
            price.push(90_000.5 + (lvl as f64) * 0.5);
            qty.push(3.0 + (lvl as f64) * 0.2);
        }
        // 2. ETH delta updates (includes qty == 0 removals)
        ts.extend_from_slice(&[t + 10, t + 10]);
        exch.extend_from_slice(&["okx", "okx"]);
        sym.extend_from_slice(&["ETH-USDT", "ETH-USDT"]);
        snap.extend_from_slice(&[f == 0, f == 0]);
        side.extend_from_slice(&["bid", "ask"]);
        price.extend_from_slice(&[
            3_200.0 + (f % 5) as f64 * 0.05,
            3_200.5 + (f % 4) as f64 * 0.05,
        ]);
        qty.extend_from_slice(&[
            if f % 3 == 2 {
                0.0
            } else {
                12.5 + (f % 7) as f64
            },
            8.75,
        ]);

        // 3. PEPE 12-decimal meme-coin updates
        ts.extend_from_slice(&[t + 20, t + 20]);
        exch.extend_from_slice(&["kraken", "kraken"]);
        sym.extend_from_slice(&["PEPE-USDT", "PEPE-USDT"]);
        snap.extend_from_slice(&[f == 0, f == 0]);
        side.extend_from_slice(&["bid", "ask"]);
        price.extend_from_slice(&[
            0.000_000_009_120 + (f % 4) as f64 * 0.000_000_000_001,
            0.000_000_009_130 + (f % 3) as f64 * 0.000_000_000_001,
        ]);
        qty.extend_from_slice(&[5_000_000.0, 7_500_000.0]);
    }

    let full = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(ts.clone())),
            Arc::new(StringArray::from(exch.clone())),
            Arc::new(StringArray::from(sym.clone())),
            Arc::new(BooleanArray::from(snap.clone())),
            Arc::new(StringArray::from(side.clone())),
            Arc::new(Float64Array::from(price.clone())),
            Arc::new(Float64Array::from(qty.clone())),
        ],
    )?;

    for (fmt, rows_per_part, workers) in [(Format::Single, 10_000, 1), (Format::Blocked, 250, 2)] {
        let opts = Options {
            workers,
            rows: rows_per_part,
            max_bytes: 16 << 20,
            ..Options::default()
        };
        for mode in [EncodeMode::Optimal, EncodeMode::Fast] {
            let mut archive = Vec::new();
            opts.encode_with_mode([Ok(full.clone())], &mut archive, fmt, mode)?;

            let info = opts.inspect(Cursor::new(&archive))?;
            assert_eq!(info.symbols, vec!["BTC-USDT", "ETH-USDT", "PEPE-USDT"]);
            assert_eq!(info.total_rows, full.num_rows() as u64);

            // Full decode preserves EXACT original interleaved row order bit-for-bit!
            let mut decoded = Vec::new();
            opts.decode(Cursor::new(&archive), |b| {
                decoded.push(b);
                Ok(())
            })?;
            assert_eq!(concat_all(&decoded), full);

            // Verify succeeds and matches O(1) inspect metadata (including symbols).
            assert_eq!(opts.verify(Cursor::new(&archive))?, info);

            // Filtered decode by symbol + time range.
            let mut pepe_batches = Vec::new();
            opts.decode_filtered(
                Cursor::new(&archive),
                Some(10_500),
                Some(12_000),
                Some("PEPE-USDT"),
                |b| {
                    pepe_batches.push(b);
                    Ok(())
                },
            )?;
            let got_pepe = concat_all(&pepe_batches);
            let expected_idx: Vec<usize> = (0..ts.len())
                .filter(|&i| sym[i] == "PEPE-USDT" && ts[i] >= 10_500 && ts[i] <= 12_000)
                .collect();
            assert_eq!(got_pepe.num_rows(), expected_idx.len());
            let got_p = got_pepe
                .column(5)
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap();
            for (row_i, &orig_i) in expected_idx.iter().enumerate() {
                assert_eq!(got_p.value(row_i).to_bits(), price[orig_i].to_bits());
            }

            // Unfiltered decode_events matches exact interleaved order!
            let mut all_events = Vec::new();
            opts.decode_events(Cursor::new(&archive), |ev| {
                all_events.push(ev);
                Ok(())
            })?;
            assert_eq!(all_events.len(), full.num_rows());
            for (i, ev) in all_events.iter().enumerate() {
                assert_eq!(ev.ts, ts[i]);
                assert_eq!(ev.price_f64().to_bits(), price[i].to_bits());
                assert_eq!(ev.qty_f64().to_bits(), qty[i].to_bits());
            }

            // Symbol-filtered decode_events streams exact ETH-USDT events.
            let mut eth_events = Vec::new();
            opts.decode_events_filtered(
                Cursor::new(&archive),
                None,
                None,
                Some("ETH-USDT"),
                |ev| {
                    eth_events.push(ev);
                    Ok(())
                },
            )?;
            let exp_eth: Vec<usize> = (0..ts.len()).filter(|&i| sym[i] == "ETH-USDT").collect();
            assert_eq!(eth_events.len(), exp_eth.len());
            for (ev, &orig_i) in eth_events.iter().zip(&exp_eth) {
                assert_eq!(ev.ts, ts[orig_i]);
                assert_eq!(ev.price_f64().to_bits(), price[orig_i].to_bits());
                assert_eq!(ev.qty_f64().to_bits(), qty[orig_i].to_bits());
            }

            // Symbol-filtered decode_meta counts exact BTC-USDT rows and frames
            // (a mid-frame part boundary at rows=250 splits one BTC frame across parts).
            let mut btc_frames = 0usize;
            let mut btc_meta_rows = 0usize;
            opts.decode_meta_filtered(Cursor::new(&archive), None, None, Some("BTC-USDT"), |pf| {
                btc_frames += pf.frames.len();
                btc_meta_rows += pf
                    .frames
                    .iter()
                    .map(|f| f.bids as usize + f.asks as usize)
                    .sum::<usize>();
                Ok(())
            })?;
            assert_eq!(btc_meta_rows, 30 * 20);
            if fmt == Format::Single {
                assert_eq!(btc_frames, 30);
            } else {
                assert!(btc_frames >= 30);
            }

            // Missing symbol returns 0 rows cleanly.
            let mut missing_rows = 0usize;
            opts.decode_filtered(Cursor::new(&archive), None, None, Some("DOGE-USDT"), |b| {
                missing_rows += b.num_rows();
                Ok(())
            })?;
            assert_eq!(missing_rows, 0);
        }
    }

    // Prove O(1) symbol part skipping via LOBX index:
    // Build a 3-part LOBZ where Part 0 = BTC, Part 1 = ETH, Part 2 = SOL,
    // corrupt Part 1's payload bytes, and verify BTC, SOL, and UNKNOWN skip Part 1!
    let make_sym_part = |symbol_name: &str, base_ts: i64| -> RecordBatch {
        let s = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Int64, false),
            Field::new("symbol", DataType::Utf8, false),
            Field::new("side", DataType::Utf8, false),
            Field::new("price", DataType::Float64, false),
            Field::new("qty", DataType::Float64, false),
        ]));
        RecordBatch::try_new(
            s,
            vec![
                Arc::new(Int64Array::from(vec![
                    base_ts,
                    base_ts,
                    base_ts + 10,
                    base_ts + 10,
                ])),
                Arc::new(StringArray::from(vec![symbol_name; 4])),
                Arc::new(StringArray::from(vec!["bid", "ask", "bid", "ask"])),
                Arc::new(Float64Array::from(vec![100.0, 100.5, 100.25, 100.75])),
                Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0, 4.0])),
            ],
        )
        .unwrap()
    };
    let part_opts = Options {
        workers: 1,
        rows: 4,
        max_bytes: 1 << 20,
        ..Options::default()
    };
    let mut three_parts = Vec::new();
    let written = part_opts.encode(
        [
            Ok(make_sym_part("BTC", 100)),
            Ok(make_sym_part("ETH", 200)),
            Ok(make_sym_part("SOL", 300)),
        ],
        &mut three_parts,
        Format::Blocked,
    )?;
    assert_eq!(written.len(), 3);
    let info3 = part_opts.inspect(Cursor::new(&three_parts))?;
    assert_eq!(info3.symbols, vec!["BTC", "ETH", "SOL"]);

    // Corrupt a byte inside Part 1 ("ETH") payload.
    let mut corrupt_mid = three_parts.clone();
    let mid_off = written[1].offset as usize + written[1].len as usize / 2;
    corrupt_mid[mid_off] ^= 0xFF;

    // Querying BTC, SOL, or UNKNOWN never touches Part 1 -> succeeds!
    let mut btc_count = 0usize;
    part_opts.decode_filtered(Cursor::new(&corrupt_mid), None, None, Some("BTC"), |b| {
        btc_count += b.num_rows();
        Ok(())
    })?;
    assert_eq!(btc_count, 4);

    let mut sol_count = 0usize;
    part_opts.decode_filtered(Cursor::new(&corrupt_mid), None, None, Some("SOL"), |b| {
        sol_count += b.num_rows();
        Ok(())
    })?;
    assert_eq!(sol_count, 4);

    let mut unk_count = 0usize;
    part_opts.decode_filtered(Cursor::new(&corrupt_mid), None, None, Some("XRP"), |b| {
        unk_count += b.num_rows();
        Ok(())
    })?;
    assert_eq!(unk_count, 0);

    // Querying ETH or running verify hits Part 1 -> fails closed with CorruptData!
    assert!(matches!(
        part_opts.decode_filtered(Cursor::new(&corrupt_mid), None, None, Some("ETH"), |_| Ok(
            ()
        )),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        part_opts.verify(Cursor::new(&corrupt_mid)),
        Err(Error::CorruptData(_))
    ));

    // Querying `--symbol` on an archive with NO `symbol` column returns InvalidOptions.
    let no_sym = make_bybit_batch(1000, 16);
    let mut no_sym_buf = Vec::new();
    part_opts.encode([Ok(no_sym)], &mut no_sym_buf, Format::Blocked)?;
    assert!(matches!(
        part_opts.decode_filtered(
            Cursor::new(&no_sym_buf),
            None,
            None,
            Some("BTC"),
            |_| Ok(())
        ),
        Err(Error::InvalidOptions(_))
    ));
    Ok(())
}

#[test]
fn side_columns_all_types_nullability_and_bit_exact_roundtrip() -> Result<()> {
    let rows = 96usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
        // All integer widths (const, raw, pco, nullable RLE / bitpack / all-null)
        Field::new("c_i8", DataType::Int8, false),
        Field::new("c_i16", DataType::Int16, true),
        Field::new("c_i32", DataType::Int32, true),
        Field::new("c_i64", DataType::Int64, false),
        Field::new("c_u8", DataType::UInt8, false),
        Field::new("c_u16", DataType::UInt16, true),
        Field::new("c_u32", DataType::UInt32, true),
        Field::new("c_u64", DataType::UInt64, false),
        // Float32 & Float64 with -0.0, +0.0, NaN payloads, infinities, and constant -0.0
        Field::new("c_f32", DataType::Float32, true),
        Field::new("c_f64", DataType::Float64, true),
        Field::new("c_f64_const_neg0", DataType::Float64, false),
        // Booleans (constant, bitpack, RLE)
        Field::new("c_bool_const", DataType::Boolean, false),
        Field::new("c_bool_rle", DataType::Boolean, true),
        Field::new("c_bool_pack", DataType::Boolean, false),
        // Timestamps (all 4 units, with and without tz)
        Field::new("c_ts_s", DataType::Timestamp(TimeUnit::Second, None), false),
        Field::new(
            "c_ts_ms",
            DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
            true,
        ),
        Field::new(
            "c_ts_us",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        ),
        Field::new(
            "c_ts_ns",
            DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
            true,
        ),
        // Decimal128: narrow i64, wide > i64::MAX (precision 38), negative scale, constant
        Field::new("c_dec_narrow", DataType::Decimal128(10, 2), true),
        Field::new("c_dec_wide", DataType::Decimal128(38, 10), true),
        Field::new("c_dec_neg_scale", DataType::Decimal128(10, -2), false),
        Field::new("c_dec_const", DataType::Decimal128(18, 4), false),
        // Strings & Binary: const, dict, plain, all-null, Utf8/LargeUtf8/Utf8View/Binary
        Field::new("c_utf8_const", DataType::Utf8, false),
        Field::new("c_utf8_dict", DataType::Utf8, true),
        Field::new("c_large_plain", DataType::LargeUtf8, true),
        Field::new("c_view_mixed", DataType::Utf8View, true),
        Field::new("c_bin", DataType::Binary, true),
        Field::new("c_all_null_str", DataType::Utf8, true),
    ]));

    let f32_vals: Vec<Option<f32>> = (0..rows)
        .map(|i| match i % 8 {
            0 => None,
            1 => Some(-0.0f32),
            2 => Some(0.0f32),
            3 => Some(f32::from_bits(0x7fc0_1234)),
            4 => Some(f32::INFINITY),
            5 => Some(f32::NEG_INFINITY),
            _ => Some((i as f32) * 0.25 - 10.0),
        })
        .collect();
    let f64_vals: Vec<Option<f64>> = (0..rows)
        .map(|i| match i % 9 {
            0 => None,
            1 => Some(-0.0f64),
            2 => Some(0.0f64),
            3 => Some(f64::from_bits(0x7ff8_0000_0000_1234)),
            4 => Some(f64::INFINITY),
            5 => Some(f64::NEG_INFINITY),
            _ => Some((i as f64) * 1.125 - 50.0),
        })
        .collect();
    let wide_base = 99_999_999_999_999_999_999_999_999_999_999_999_000i128; // near 10^38 - 1

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from_iter_values(
                (0..rows).map(|i| 10_000 + (i as i64 / 2) * 10),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..rows).map(|i| if i.is_multiple_of(2) { "bid" } else { "ask" }),
            )),
            Arc::new(Float64Array::from_iter_values(
                (0..rows).map(|i| 100.0 + (i % 4) as f64 * 0.25),
            )),
            Arc::new(Float64Array::from_iter_values(
                (0..rows).map(|i| (1 + (i % 5)) as f64),
            )),
            Arc::new(Int8Array::from_iter_values(
                (0..rows).map(|i| (i as i8).wrapping_mul(3).wrapping_sub(60)),
            )),
            // Long-run RLE nulls (first 40 valid, next 30 null, rest valid)
            Arc::new(Int16Array::from_iter((0..rows).map(|i| {
                (!(40..70).contains(&i)).then_some((i as i16) * 7 - 200)
            }))),
            // All-null Int32
            Arc::new(Int32Array::from_iter((0..rows).map(|_| None::<i32>))),
            // Constant Int64
            Arc::new(Int64Array::from(vec![42_000_000_000i64; rows])),
            Arc::new(UInt8Array::from_iter_values((0..rows).map(|i| i as u8))),
            // Sparse alternating bitpack nulls
            Arc::new(UInt16Array::from_iter((0..rows).map(|i| {
                if i % 3 == 0 {
                    None
                } else {
                    Some((i as u16) * 13)
                }
            }))),
            Arc::new(UInt32Array::from_iter((0..rows).map(|i| {
                if i % 5 == 1 {
                    None
                } else {
                    Some(1_000_000 + (i as u32) * 17)
                }
            }))),
            Arc::new(UInt64Array::from_iter_values(
                (0..rows).map(|i| u64::MAX - (i as u64) * 999),
            )),
            Arc::new(Float32Array::from(f32_vals.clone())),
            Arc::new(Float64Array::from(f64_vals.clone())),
            Arc::new(Float64Array::from(vec![-0.0f64; rows])),
            Arc::new(BooleanArray::from(vec![true; rows])),
            Arc::new(BooleanArray::from_iter(
                (0..rows).map(|i| (i != 17 && i != 80).then_some(i >= 48)),
            )),
            Arc::new(BooleanArray::from(
                (0..rows).map(|i| (i * 7 + 3) % 3 == 0).collect::<Vec<_>>(),
            )),
            Arc::new(TimestampSecondArray::from_iter_values(
                (0..rows).map(|i| 1_700_000_000 + i as i64),
            )),
            Arc::new(
                TimestampMillisecondArray::from_iter(
                    (0..rows).map(|i| (i % 4 != 0).then_some(1_700_000_000_000 + i as i64 * 10)),
                )
                .with_timezone("UTC"),
            ),
            Arc::new(TimestampMicrosecondArray::from_iter_values(
                (0..rows).map(|i| 1_700_000_000_000_000 + i as i64 * 100),
            )),
            Arc::new(
                TimestampNanosecondArray::from_iter(
                    (0..rows).map(|i| (i >= 10).then_some(1_700_000_000_000_000_000 + i as i64)),
                )
                .with_timezone("UTC"),
            ),
            Arc::new(
                Decimal128Array::from_iter(
                    (0..rows).map(|i| (i % 6 != 0).then_some((i as i128 - 40) * 125)),
                )
                .with_precision_and_scale(10, 2)?,
            ),
            Arc::new(
                Decimal128Array::from_iter((0..rows).map(|i| {
                    if i % 7 == 0 {
                        None
                    } else if i % 2 == 0 {
                        Some(wide_base + i as i128)
                    } else {
                        Some(-(wide_base + i as i128))
                    }
                }))
                .with_precision_and_scale(38, 10)?,
            ),
            Arc::new(
                Decimal128Array::from_iter_values((0..rows).map(|i| (i as i128) * 100))
                    .with_precision_and_scale(10, -2)?,
            ),
            Arc::new(
                Decimal128Array::from(vec![123_456_789i128; rows])
                    .with_precision_and_scale(18, 4)?,
            ),
            Arc::new(StringArray::from(vec!["CONSTANT_TAG"; rows])),
            Arc::new(StringArray::from_iter((0..rows).map(|i| {
                if i % 11 == 0 {
                    None
                } else {
                    Some(match i % 3 {
                        0 => "MAKER_EXECUTION_TYPE_ALPHA_LONG",
                        1 => "TAKER_EXECUTION_TYPE_BETA_LONG",
                        _ => "AUCTION_EXECUTION_TYPE_GAMMA_LONG",
                    })
                }
            }))),
            Arc::new(LargeStringArray::from_iter((0..rows).map(|i| {
                if i % 13 == 0 {
                    None
                } else {
                    Some(format!("unique-order-id-{i:06}-payload-{}", i * 31))
                }
            }))),
            Arc::new(StringViewArray::from_iter((0..rows).map(|i| {
                if i % 5 == 0 {
                    None
                } else if i % 2 == 0 {
                    Some("short".to_string())
                } else {
                    Some(format!("long-view-string-value-number-{i:04}"))
                }
            }))),
            Arc::new(BinaryArray::from_iter((0..rows).map(|i| {
                if i % 9 == 0 {
                    None
                } else {
                    Some(vec![0u8, 0xFF, (i & 0xFF) as u8, 0x80, 0xFE])
                }
            }))),
            Arc::new(StringArray::from_iter((0..rows).map(|_| None::<&str>))),
        ],
    )?;

    // Also test a sliced input (non-zero Arrow bit offset for NullBuffers!).
    let sliced = batch.slice(5, rows - 10);

    for input in [&batch, &sliced] {
        for (fmt, part_rows, workers) in [(Format::Single, 256, 1), (Format::Blocked, 31, 2)] {
            let opts = Options {
                workers,
                rows: part_rows,
                max_bytes: 16 << 20,
                ..Options::default()
            };
            for mode in [EncodeMode::Optimal, EncodeMode::Fast] {
                let mut buf = Vec::new();
                opts.encode_with_mode([Ok(input.clone())], &mut buf, fmt, mode)?;

                let info = opts.inspect(Cursor::new(&buf))?;
                assert_eq!(opts.verify(Cursor::new(&buf))?, info);

                let mut out = Vec::new();
                opts.decode(Cursor::new(&buf), |b| {
                    out.push(b);
                    Ok(())
                })?;
                let got = concat_all(&out);
                assert_eq!(got.num_rows(), input.num_rows());
                assert_eq!(got.schema(), input.schema());

                // Compare every non-float column via Arrow equality, and float columns bit-for-bit!
                for c in 0..got.num_columns() {
                    match got.schema().field(c).data_type() {
                        DataType::Float32 => {
                            let a = got
                                .column(c)
                                .as_any()
                                .downcast_ref::<Float32Array>()
                                .unwrap();
                            let b = input
                                .column(c)
                                .as_any()
                                .downcast_ref::<Float32Array>()
                                .unwrap();
                            for r in 0..got.num_rows() {
                                assert_eq!(a.is_valid(r), b.is_valid(r));
                                if a.is_valid(r) {
                                    assert_eq!(
                                        a.value(r).to_bits(),
                                        b.value(r).to_bits(),
                                        "f32 bit mismatch col {c} row {r}"
                                    );
                                }
                            }
                        }
                        DataType::Float64 => {
                            let a = got
                                .column(c)
                                .as_any()
                                .downcast_ref::<Float64Array>()
                                .unwrap();
                            let b = input
                                .column(c)
                                .as_any()
                                .downcast_ref::<Float64Array>()
                                .unwrap();
                            for r in 0..got.num_rows() {
                                assert_eq!(a.is_valid(r), b.is_valid(r));
                                if a.is_valid(r) {
                                    assert_eq!(
                                        a.value(r).to_bits(),
                                        b.value(r).to_bits(),
                                        "f64 bit mismatch col {c} row {r}"
                                    );
                                }
                            }
                        }
                        _ => assert_eq!(
                            got.column(c).as_ref(),
                            input.column(c).as_ref(),
                            "mismatch in column `{}`",
                            got.schema().field(c).name()
                        ),
                    }
                }

                // decode_meta and decode_events skip side_bytes in O(1) and still decode core cleanly.
                let mut ev_count = 0usize;
                opts.decode_events(Cursor::new(&buf), |_| {
                    ev_count += 1;
                    Ok(())
                })?;
                assert_eq!(ev_count, input.num_rows());

                let mut meta_rows = 0usize;
                opts.decode_meta(Cursor::new(&buf), |pf| {
                    meta_rows += pf
                        .frames
                        .iter()
                        .map(|f| f.bids as usize + f.asks as usize)
                        .sum::<usize>();
                    Ok(())
                })?;
                assert_eq!(meta_rows, input.num_rows());
            }
        }
    }
    Ok(())
}

#[test]
fn nullable_optional_core_columns_cme_and_required_null_rejection() -> Result<()> {
    // 1. Nullable optional core columns (`cts`, `u`, `seq`, `is_snapshot`) across
    //    both single-book and multi-book parts, where Part 0 has nulls and Part 1 has zero nulls.
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("cts", DataType::Int64, true),
        Field::new("u", DataType::Int64, true),
        Field::new("seq", DataType::Int64, true),
        Field::new("is_snapshot", DataType::Boolean, true),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));
    let n = 64usize;
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(
                (0..n).map(|i| 1000 + (i as i64 / 4) * 10),
            )),
            // Nulls only in first half (Part 0), all valid in second half (Part 1)
            Arc::new(Int64Array::from_iter((0..n).map(|i| {
                if i < 32 && i % 3 == 0 {
                    None
                } else {
                    Some(995 + (i as i64 / 4) * 10)
                }
            }))),
            // All-null in Part 0, valid in Part 1
            Arc::new(Int64Array::from_iter(
                (0..n).map(|i| (i >= 32).then_some(500 + i as i64)),
            )),
            // Sparse nulls in Part 0
            Arc::new(Int64Array::from_iter((0..n).map(|i| {
                if i == 5 || i == 27 {
                    None
                } else {
                    Some(10_000 + i as i64)
                }
            }))),
            // Nullable is_snapshot
            Arc::new(BooleanArray::from_iter((0..n).map(|i| {
                if i < 32 && i % 7 == 0 {
                    None
                } else {
                    Some(i < 4)
                }
            }))),
            Arc::new(StringArray::from_iter_values(
                (0..n).map(|i| if (i / 2) % 2 == 0 { "BTC" } else { "ETH" }),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..n).map(|i| if i % 2 == 0 { "bid" } else { "ask" }),
            )),
            Arc::new(Float64Array::from_iter_values(
                (0..n).map(|i| 100.0 + (i % 4) as f64 * 0.5),
            )),
            Arc::new(Float64Array::from_iter_values(
                (0..n).map(|i| (1 + i % 5) as f64),
            )),
        ],
    )?;

    let opts = Options {
        workers: 2,
        rows: 32,
        max_bytes: 8 << 20,
        ..Options::default()
    };
    let mut archive = Vec::new();
    let parts = opts.encode([Ok(batch.clone())], &mut archive, Format::Blocked)?;
    assert_eq!(parts.len(), 2);
    // Part 0 has core nulls -> PART_FLAG_SIDE_COLUMNS (bit 1) set; Part 1 has zero nulls and no side cols -> bit 1 clear!
    assert_ne!(archive[parts[0].offset as usize + 5] & (1 << 1), 0);
    assert_eq!(archive[parts[1].offset as usize + 5] & (1 << 1), 0);

    opts.verify(Cursor::new(&archive))?;
    let mut full_out = Vec::new();
    opts.decode(Cursor::new(&archive), |b| {
        full_out.push(b);
        Ok(())
    })?;
    assert_eq!(concat_all(&full_out), batch);

    // Symbol-filtered decode preserves exact NullBuffers for optional core columns!
    let mut eth_out = Vec::new();
    opts.decode_filtered(Cursor::new(&archive), None, None, Some("ETH"), |b| {
        eth_out.push(b);
        Ok(())
    })?;
    let eth_mask = BooleanArray::from_iter((0..n).map(|i| Some((i / 2) % 2 == 1)));
    let expected_eth = arrow_select::filter::filter_record_batch(&batch, &eth_mask)?;
    assert_eq!(concat_all(&eth_out), expected_eth);

    // 2. CME schema with `orders: Int64` side column.
    let cme_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Int64, false),
        Field::new("qty", DataType::UInt64, false),
        Field::new("orders", DataType::Int64, false),
    ]));
    let cme_batch = RecordBatch::try_new(
        cme_schema,
        vec![
            Arc::new(Int64Array::from(vec![100, 100, 200, 200])),
            Arc::new(StringArray::from(vec!["ESH6"; 4])),
            Arc::new(StringArray::from(vec!["bid", "ask", "bid", "ask"])),
            Arc::new(Int64Array::from(vec![600_000, 600_025, 599_975, 600_050])),
            Arc::new(UInt64Array::from(vec![120, 85, 45, 200])),
            Arc::new(Int64Array::from(vec![14, 9, 6, 23])),
        ],
    )?;
    let mut cme_buf = Vec::new();
    opts.encode([Ok(cme_batch.clone())], &mut cme_buf, Format::Blocked)?;
    opts.verify(Cursor::new(&cme_buf))?;
    let mut cme_out = Vec::new();
    opts.decode(Cursor::new(&cme_buf), |b| {
        cme_out.push(b);
        Ok(())
    })?;
    assert_eq!(concat_all(&cme_out), cme_batch);

    // 3. Required core columns & book-key columns with nulls MUST fail with InvalidInput.
    let bad_ts_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, true),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));
    let bad_ts = RecordBatch::try_new(
        bad_ts_schema,
        vec![
            Arc::new(Int64Array::from(vec![Some(10), None])),
            Arc::new(StringArray::from(vec!["bid", "ask"])),
            Arc::new(Float64Array::from(vec![100.0, 100.5])),
            Arc::new(Float64Array::from(vec![1.0, 2.0])),
        ],
    )?;
    assert!(matches!(
        opts.encode([Ok(bad_ts)], &mut Vec::new(), Format::Single),
        Err(Error::InvalidInput(_))
    ));

    let bad_sym_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("symbol", DataType::Utf8, true),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));
    let bad_sym = RecordBatch::try_new(
        bad_sym_schema,
        vec![
            Arc::new(Int64Array::from(vec![10, 10])),
            Arc::new(StringArray::from(vec![Some("BTC"), None])),
            Arc::new(StringArray::from(vec!["bid", "ask"])),
            Arc::new(Float64Array::from(vec![100.0, 100.5])),
            Arc::new(Float64Array::from(vec![1.0, 2.0])),
        ],
    )?;
    assert!(matches!(
        opts.encode([Ok(bad_sym)], &mut Vec::new(), Format::Single),
        Err(Error::InvalidInput(_))
    ));

    // 4. Unsupported side column type (e.g. Float16) or non-string `symbol` -> UnsupportedSchema.
    let bad_sym_type_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("symbol", DataType::Int32, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));
    let bad_sym_type = RecordBatch::try_new(
        bad_sym_type_schema,
        vec![
            Arc::new(Int64Array::from(vec![10])),
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(StringArray::from(vec!["bid"])),
            Arc::new(Float64Array::from(vec![100.0])),
            Arc::new(Float64Array::from(vec![1.0])),
        ],
    )?;
    assert!(matches!(
        opts.encode([Ok(bad_sym_type)], &mut Vec::new(), Format::Single),
        Err(Error::UnsupportedSchema(_))
    ));
    Ok(())
}

#[test]
fn side_columns_multibook_filtered_zip_bomb_and_corrupt_side_rejection() -> Result<()> {
    // 1. Multi-book part where BTC has 500 rows × 4096B repeated string (~2 MB logical, ~8 KB compressed)
    //    and ETH has 10 rows × 4B string + all-null side column.
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
        Field::new("blob", DataType::Utf8, true),
        Field::new("note", DataType::Utf8, true),
    ]));
    let big_a = "A".repeat(4096);
    let big_b = "B".repeat(4096);
    let total = 510usize;
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from_iter_values(
                (0..total).map(|i| 1000 + i as i64),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..total).map(|i| if i < 500 { "BTC" } else { "ETH" }),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..total).map(|i| if i % 2 == 0 { "bid" } else { "ask" }),
            )),
            Arc::new(Float64Array::from_iter_values(
                (0..total).map(|i| if i < 500 { 90_000.0 } else { 3_000.0 }),
            )),
            Arc::new(Float64Array::from(vec![1.0; total])),
            Arc::new(StringArray::from_iter((0..total).map(|i| {
                if i < 500 {
                    Some(if i % 2 == 0 {
                        big_a.as_str()
                    } else {
                        big_b.as_str()
                    })
                } else {
                    Some("tiny")
                }
            }))),
            Arc::new(StringArray::from_iter(
                (0..total).map(|i| (i < 500).then_some("btc-note")),
            )),
        ],
    )?;

    let write_opts = Options {
        workers: 1,
        rows: 1000,
        max_bytes: 16 << 20,
        ..Options::default()
    };
    let mut part = Vec::new();
    write_opts.encode([Ok(batch.clone())], &mut part, Format::Single)?;
    assert!(
        part.len() < 32 * 1024,
        "dict-compressed side column should be tiny on wire, got {} bytes",
        part.len()
    );

    // Tight budget (128 KiB): full verify & full decode MUST reject the 2 MB zip-bomb!
    let tight = Options {
        workers: 1,
        rows: 1000,
        max_bytes: 128 * 1024,
        ..Options::default()
    };
    assert!(matches!(
        tight.verify(Cursor::new(&part)),
        Err(Error::LimitExceeded(_))
    ));
    assert!(matches!(
        tight.decode(Cursor::new(&part), |_| Ok(())),
        Err(Error::LimitExceeded(_))
    ));

    // Symbol-filtered decode for ETH MUST SUCCEED under tight 128 KiB budget (only 10 output rows)!
    let mut eth_out = Vec::new();
    tight.decode_filtered(Cursor::new(&part), None, None, Some("ETH"), |b| {
        eth_out.push(b);
        Ok(())
    })?;
    let got_eth = concat_all(&eth_out);
    assert_eq!(got_eth, batch.slice(500, 10));

    // 2. Corrupt `core_null_mask` reserved bit inside `side_bytes`, recompute part CRC32:
    //    BOTH `verify`, `decode`, AND `decode_filtered` with non-matching symbol (out_rows == 0)
    //    MUST fail closed with CorruptData!
    //    Locate `side_bytes` in a simple single-book part (no book strings, 1 side col):
    let simple_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
        Field::new("orders", DataType::Int64, false),
    ]));
    let simple = RecordBatch::try_new(
        simple_schema,
        vec![
            Arc::new(Int64Array::from(vec![10, 10])),
            Arc::new(StringArray::from(vec!["BTC", "BTC"])),
            Arc::new(StringArray::from(vec!["bid", "ask"])),
            Arc::new(Float64Array::from(vec![100.0, 100.5])),
            Arc::new(Float64Array::from(vec![1.0, 2.0])),
            Arc::new(Int64Array::from(vec![5, 5])),
        ],
    )?;
    let mut simple_part = Vec::new();
    write_opts.encode([Ok(simple)], &mut simple_part, Format::Single)?;

    // Parse header offset to reach `side_bytes`:
    // 4 magic + 4 ver/flags + 4 rows + 8 min_ts + 8 max_ts = 28, then schema_len u32 + schema + sym_len u32 + "BTC" + side_len u32 + side_bytes[0] (core_null_mask).
    let schema_len = u32::from_le_bytes(simple_part[28..32].try_into().unwrap()) as usize;
    let sym_pos = 32 + schema_len;
    let sym_len =
        u32::from_le_bytes(simple_part[sym_pos..sym_pos + 4].try_into().unwrap()) as usize;
    let side_pos = sym_pos + 4 + sym_len;
    let side_bytes_start = side_pos + 4;

    let mut bad_mask = simple_part.clone();
    bad_mask[side_bytes_start] |= 0x80; // set reserved bit 7 in core_null_mask
    let body_len = bad_mask.len() - 4;
    let new_crc = crc32fast::hash(&bad_mask[..body_len]);
    bad_mask[body_len..].copy_from_slice(&new_crc.to_le_bytes());

    assert!(matches!(
        write_opts.verify(Cursor::new(&bad_mask)),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        write_opts.decode(Cursor::new(&bad_mask), |_| Ok(())),
        Err(Error::CorruptData(_))
    ));
    // Trailing byte inside `side_bytes` (recomputed `side_len` + part CRC32) -> CorruptData!
    let orig_side_len =
        u32::from_le_bytes(simple_part[side_pos..side_pos + 4].try_into().unwrap()) as usize;
    let mut trailing_side = Vec::with_capacity(simple_part.len() + 1);
    trailing_side.extend_from_slice(&simple_part[..side_pos]);
    trailing_side.extend_from_slice(&((orig_side_len + 1) as u32).to_le_bytes());
    trailing_side
        .extend_from_slice(&simple_part[side_bytes_start..side_bytes_start + orig_side_len]);
    trailing_side.push(0x00); // forbidden trailing byte
    trailing_side
        .extend_from_slice(&simple_part[side_bytes_start + orig_side_len..simple_part.len() - 4]);
    let trail_crc = crc32fast::hash(&trailing_side);
    trailing_side.extend_from_slice(&trail_crc.to_le_bytes());
    assert!(matches!(
        write_opts.verify(Cursor::new(&trailing_side)),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        write_opts.decode(Cursor::new(&trailing_side), |_| Ok(())),
        Err(Error::CorruptData(_))
    ));

    // Wrap `bad_mask` in a LOBZ without `LOBX_EXT_SYMBOLS` so `decode_filtered(..., Some("DOGE"))`
    // enters `part::decode_filtered` with `out_rows == 0` and still verifies `side_bytes` fail-closed!
    let mut legacy_lobz = Vec::new();
    legacy_lobz.extend_from_slice(b"LOBZ");
    legacy_lobz.extend_from_slice(&[1, 0, 0, 0]);
    legacy_lobz.extend_from_slice(&(bad_mask.len() as u32).to_le_bytes());
    let part_off = legacy_lobz.len() as u64;
    legacy_lobz.extend_from_slice(&bad_mask);
    let mut footer = Vec::new();
    footer.extend_from_slice(&1u32.to_le_bytes());
    footer.extend_from_slice(&part_off.to_le_bytes());
    footer.extend_from_slice(&(bad_mask.len() as u32).to_le_bytes());
    footer.extend_from_slice(&2u32.to_le_bytes());
    footer.extend_from_slice(&10i64.to_le_bytes());
    footer.extend_from_slice(&10i64.to_le_bytes());
    legacy_lobz.extend_from_slice(&footer);
    legacy_lobz.extend_from_slice(&(footer.len() as u32).to_le_bytes());
    legacy_lobz.extend_from_slice(b"LOBX");
    let file_crc = crc32fast::hash(&legacy_lobz);
    legacy_lobz.extend_from_slice(&file_crc.to_le_bytes());
    assert!(matches!(
        write_opts.decode_filtered(Cursor::new(&legacy_lobz), None, None, Some("DOGE"), |_| Ok(
            ()
        )),
        Err(Error::CorruptData(_))
    ));
    Ok(())
}

#[test]
fn container_seeding_mid_file_bbo_mixed_scales_negative_tardis_and_multisymbol() -> Result<()> {
    type TruthRow = (BookEvent, Option<(f64, f64)>, Option<(f64, f64)>);

    // 1. Multi-part delta stream with single initial snapshot at t=0.
    //    Deep resting bid at 98.0 (qty 50.0) and resting ask at 102.0 (qty 60.0) placed at t=0
    //    and NEVER re-quoted until later parts touch closer levels that get cancelled!
    let delta_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("cts", DataType::Int64, false),
        Field::new("u", DataType::Int64, false),
        Field::new("is_snapshot", DataType::Boolean, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));
    let mut ts = Vec::new();
    let mut cts = Vec::new();
    let mut u = Vec::new();
    let mut snap = Vec::new();
    let mut side = Vec::new();
    let mut price = Vec::new();
    let mut qty = Vec::new();

    // Initial snapshot at t=1000 (20 levels: 10 bids 99.0..99.9, 10 asks 100.1..101.0)
    for k in 0..10usize {
        ts.push(1000);
        cts.push(999);
        u.push(1);
        snap.push(true);
        side.push("bid");
        price.push((999 - k) as f64 / 10.0);
        qty.push(10.0 + k as f64);
    }
    for k in 0..10usize {
        ts.push(1000);
        cts.push(999);
        u.push(1);
        snap.push(true);
        side.push("ask");
        price.push((1001 + k) as f64 / 10.0);
        qty.push(20.0 + k as f64);
    }
    // 240 delta frames (480 rows) toggling top-of-book levels (cancel 99.9 -> reveals 99.8 from t=0!)
    for f in 1..=240usize {
        let t = 1000 + (f as i64) * 10;
        // Bid delta
        ts.push(t);
        cts.push(t - 1);
        u.push(1 + f as i64);
        snap.push(false);
        side.push("bid");
        price.push(if f % 4 == 0 { 99.9 } else { 99.95 });
        qty.push(if f % 2 == 0 {
            0.0
        } else {
            3.25 + (f % 5) as f64 * 0.5
        });
        // Ask delta
        ts.push(t);
        cts.push(t - 1);
        u.push(1 + f as i64);
        snap.push(false);
        side.push("ask");
        price.push(if f % 6 == 0 { 100.1 } else { 100.05 });
        qty.push(if f % 3 == 0 {
            0.0
        } else {
            4.5 + (f % 4) as f64 * 0.25
        });
    }
    let delta_batch = RecordBatch::try_new(
        delta_schema,
        vec![
            Arc::new(Int64Array::from(ts)),
            Arc::new(Int64Array::from(cts)),
            Arc::new(Int64Array::from(u)),
            Arc::new(BooleanArray::from(snap)),
            Arc::new(StringArray::from(side)),
            Arc::new(Float64Array::from(price)),
            Arc::new(Float64Array::from(qty)),
        ],
    )?;

    let seed_opts = Options {
        workers: 2,
        rows: 100,
        max_bytes: 16 << 20,
        seed: true,
    };
    let unseeded_opts = Options {
        seed: false,
        ..seed_opts
    };

    let mut seeded_buf = Vec::new();
    let seeded_parts =
        seed_opts.encode([Ok(delta_batch.clone())], &mut seeded_buf, Format::Blocked)?;
    assert_eq!(seeded_parts.len(), 5);
    assert_ne!(seeded_buf[5] & CONTAINER_FLAG_SEEDED, 0);

    let mut unseeded_buf = Vec::new();
    unseeded_opts.encode(
        [Ok(delta_batch.clone())],
        &mut unseeded_buf,
        Format::Blocked,
    )?;
    assert_eq!(unseeded_buf[5] & CONTAINER_FLAG_SEEDED, 0);

    // O(1) inspect & full verify report exact `seeded` flag!
    let info_s = seed_opts.inspect(Cursor::new(&seeded_buf))?;
    assert!(info_s.seeded);
    assert_eq!(seed_opts.verify(Cursor::new(&seeded_buf))?, info_s);

    let info_u = unseeded_opts.inspect(Cursor::new(&unseeded_buf))?;
    assert!(!info_u.seeded);
    assert_eq!(unseeded_opts.verify(Cursor::new(&unseeded_buf))?, info_u);

    // Compute exact ground-truth full-prefix live BBO by replaying from t=0.
    let mut truth_book = BookState::new();
    let mut truth_rows: Vec<TruthRow> = Vec::new();
    seed_opts.decode_events(Cursor::new(&seeded_buf), |ev| {
        truth_book.apply(ev);
        truth_rows.push((ev, truth_book.best_bid(), truth_book.best_ask()));
        Ok(())
    })?;

    // Seek mid-file into Part 3 (rows 300..400) starting mid-part at `mid_ts`.
    let p3 = seeded_parts[3];
    let mid_ts = i64::midpoint(p3.min_ts, p3.max_ts);
    let end_ts = seeded_parts[4].min_ts + 100;

    // O(1) decode_seed_filtered on Part 3 (even when Part 0 and Part 4 are corrupted!).
    let mut corrupted_others = seeded_buf.clone();
    corrupted_others[seeded_parts[0].offset as usize + seeded_parts[0].len as usize / 2] ^= 0xFF;
    corrupted_others[seeded_parts[4].offset as usize + seeded_parts[4].len as usize / 2] ^= 0xFF;
    let p3_seed = seed_opts
        .decode_seed_filtered(Cursor::new(&corrupted_others), Some(mid_ts), None)?
        .expect("Part 3 must have an embedded seed");
    assert_eq!(p3_seed.part, p3);
    assert_eq!(p3_seed.seeds.len(), 1);
    assert!(!p3_seed.seeds[0].seed.continues_snapshot);
    assert!(p3_seed.seeds[0].seed.bids.len() >= 9);
    assert!(p3_seed.seeds[0].seed.asks.len() >= 9);

    // Unseeded archive returns None from decode_seed_filtered.
    assert!(
        unseeded_opts
            .decode_seed_filtered(Cursor::new(&unseeded_buf), Some(mid_ts), None)?
            .is_none()
    );

    // Replay [mid_ts, end_ts] with workers=1 and workers=4 -> MUST match full-prefix truth 100%!
    let expected_slice: Vec<_> = truth_rows
        .iter()
        .filter(|(ev, _, _)| ev.ts >= mid_ts && ev.ts <= end_ts)
        .copied()
        .collect();
    assert_ne!(expected_slice.len(), 0);

    for workers in [1usize, 4] {
        let ropts = Options {
            workers,
            rows: 100,
            max_bytes: 16 << 20,
            ..Options::default()
        };
        let mut got_book = Vec::new();
        ropts.decode_events_with_book_filtered(
            Cursor::new(&seeded_buf),
            Some(mid_ts),
            Some(end_ts),
            None,
            |ev, book| {
                got_book.push((ev, book.best_bid(), book.best_ask()));
                Ok(())
            },
        )?;
        assert_eq!(got_book.len(), expected_slice.len());
        for ((ev_g, bb_g, ba_g), (ev_e, bb_e, ba_e)) in got_book.iter().zip(&expected_slice) {
            assert_eq!(ev_g, ev_e);
            assert_eq!(bb_g, bb_e);
            assert_eq!(ba_g, ba_e);
        }

        let mut got_bbo: Vec<(BookEvent, BookBbo)> = Vec::new();
        ropts.decode_events_with_bbo_filtered(
            Cursor::new(&seeded_buf),
            Some(mid_ts),
            Some(end_ts),
            None,
            |ev, bbo| {
                got_bbo.push((ev, bbo));
                Ok(())
            },
        )?;
        assert_eq!(got_bbo.len(), expected_slice.len());
        for ((ev_g, bbo_g), (_, bb_e, ba_e)) in got_bbo.iter().zip(&expected_slice) {
            assert_eq!(bbo_g.best_bid_f64(ev_g.p_scale), bb_e.map(|(p, _)| p));
            assert_eq!(bbo_g.best_ask_f64(ev_g.p_scale), ba_e.map(|(p, _)| p));
        }
    }

    // Falsifiability check: the EXACT same query on the unseeded archive MUST differ
    // (because deep resting levels from t=0 are unknown when seeking straight to Part 3!).
    let mut unseeded_bbo = Vec::new();
    unseeded_opts.decode_events_with_book_filtered(
        Cursor::new(&unseeded_buf),
        Some(mid_ts),
        Some(end_ts),
        None,
        |ev, book| {
            unseeded_bbo.push((ev, book.best_bid(), book.best_ask()));
            Ok(())
        },
    )?;
    assert_ne!(
        unseeded_bbo, expected_slice,
        "unseeded mid-file seek should miss deep t=0 resting levels!"
    );

    // 2. Mixed cross-part Float64 scales + negative prices seeded across parts.
    let mixed_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));
    // Part 0: scale (2, 3), negative prices (-50.25 bid, -49.75 ask)
    // Part 1: scale (1, 0), updates -50.5 bid & -49.5 ask (worse than Part 0 BBO!)
    // Part 2: scale (3, 1), cancels -50.25 -> reveals -50.5!
    let mixed_batch = RecordBatch::try_new(
        mixed_schema,
        vec![
            Arc::new(Int64Array::from(vec![10, 10, 20, 20, 30, 30])),
            Arc::new(StringArray::from(vec![
                "bid", "ask", "bid", "ask", "bid", "ask",
            ])),
            Arc::new(Float64Array::from(vec![
                -50.25, -49.75, -50.5, -49.5, -50.25, -49.125,
            ])),
            Arc::new(Float64Array::from(vec![1.125, 2.375, 5.0, 6.0, 0.0, 3.5])),
        ],
    )?;
    let small_seed_opts = Options {
        workers: 1,
        rows: 2,
        max_bytes: 1 << 20,
        seed: true,
    };
    let mut mixed_buf = Vec::new();
    let mixed_parts = small_seed_opts.encode([Ok(mixed_batch)], &mut mixed_buf, Format::Blocked)?;
    assert_eq!(mixed_parts.len(), 3);
    small_seed_opts.verify(Cursor::new(&mixed_buf))?;

    let mut p2_bbo = Vec::new();
    small_seed_opts.decode_events_with_bbo_filtered(
        Cursor::new(&mixed_buf),
        Some(30),
        Some(30),
        None,
        |ev, bbo| {
            p2_bbo.push((
                ev.price_f64(),
                bbo.best_bid_f64(ev.p_scale),
                bbo.best_ask_f64(ev.p_scale),
            ));
            Ok(())
        },
    )?;
    // Row 4 cancels -50.25 -> best bid falls back to -50.5, best ask stays -49.75!
    assert_eq!(p2_bbo[0], (-50.25, Some(-50.5), Some(-49.75)));
    assert_eq!(p2_bbo[1], (-49.125, Some(-50.5), Some(-49.75)));

    // 3. Tardis ask-before-bid snapshot + mid-snapshot part split (`continues_snapshot == true`).
    let tardis_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("cts", DataType::Int64, false),
        Field::new("is_snapshot", DataType::Boolean, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));
    // Snapshot 1 at ts=1000: 10 asks (101.0..101.9), then 10 bids (99.9..99.0) = 20 rows.
    // Part size = 14 -> Part 0 has 10 asks + 4 bids (99.9..99.6);
    // Part 1 starts mid-snapshot with remaining 6 bids (99.5..99.0), then 8 deltas at ts=1010..1040;
    // Part 2 starts with fresh Snapshot 2 at ts=2000 (1 ask 201.0, 1 bid 199.0) -> resets book!
    let mut t_ts = Vec::new();
    let mut t_cts = Vec::new();
    let mut t_snap = Vec::new();
    let mut t_side = Vec::new();
    let mut t_p = Vec::new();
    let mut t_q = Vec::new();
    for k in 0usize..10 {
        t_ts.push(1000);
        t_cts.push(1005);
        t_snap.push(true);
        t_side.push("ask");
        t_p.push((1010 + k) as f64 / 10.0);
        t_q.push(5.0);
    }
    for k in 0usize..10 {
        t_ts.push(1000);
        t_cts.push(1005);
        t_snap.push(true);
        t_side.push("bid");
        t_p.push((999 - k) as f64 / 10.0);
        t_q.push(4.0);
    }
    // 8 delta rows cancelling top 4 bids (99.9..99.6) and top 4 asks (101.0..101.3)
    for k in 0usize..4 {
        t_ts.push(1010 + k as i64 * 10);
        t_cts.push(1015 + k as i64 * 10);
        t_snap.push(false);
        t_side.push("bid");
        t_p.push((999 - k) as f64 / 10.0);
        t_q.push(0.0);

        t_ts.push(1010 + k as i64 * 10);
        t_cts.push(1015 + k as i64 * 10);
        t_snap.push(false);
        t_side.push("ask");
        t_p.push((1010 + k) as f64 / 10.0);
        t_q.push(0.0);
    }
    // Fresh snapshot at ts=2000 (starts at row 28 = Part 2 boundary!)
    t_ts.extend_from_slice(&[2000, 2000]);
    t_cts.extend_from_slice(&[2005, 2005]);
    t_snap.extend_from_slice(&[true, true]);
    t_side.extend_from_slice(&["ask", "bid"]);
    t_p.extend_from_slice(&[201.0, 199.0]);
    t_q.extend_from_slice(&[7.0, 8.0]);

    let tardis_batch = RecordBatch::try_new(
        tardis_schema,
        vec![
            Arc::new(Int64Array::from(t_ts)),
            Arc::new(Int64Array::from(t_cts)),
            Arc::new(BooleanArray::from(t_snap)),
            Arc::new(StringArray::from(t_side)),
            Arc::new(Float64Array::from(t_p)),
            Arc::new(Float64Array::from(t_q)),
        ],
    )?;
    let tardis_opts = Options {
        workers: 1,
        rows: 14,
        max_bytes: 1 << 20,
        seed: true,
    };
    let mut tardis_buf = Vec::new();
    let tardis_parts = tardis_opts.encode([Ok(tardis_batch)], &mut tardis_buf, Format::Blocked)?;
    assert_eq!(tardis_parts.len(), 3);
    tardis_opts.verify(Cursor::new(&tardis_buf))?;

    // Part 1 starts mid-snapshot -> `continues_snapshot == true` with 10 asks and 4 bids!
    let p1_seed = tardis_opts
        .decode_seed_filtered(Cursor::new(&tardis_buf), Some(1010), None)?
        .expect("Part 1 must carry mid-snapshot continuation seed");
    assert_eq!(p1_seed.part, tardis_parts[1]);
    assert!(p1_seed.seeds[0].seed.continues_snapshot);
    assert_eq!(p1_seed.seeds[0].seed.asks.len(), 10);
    assert_eq!(p1_seed.seeds[0].seed.bids.len(), 4);

    // Part 2 starts with a NEW snapshot at ts=2000 -> NO seed embedded!
    assert!(
        tardis_opts
            .decode_seed_filtered(Cursor::new(&tardis_buf), Some(2000), None)?
            .is_none()
    );

    // Seeking into Part 1 at ts=1010..=2000:
    // After cancelling bids 99.9..99.6 and asks 101.0..101.3, best bid MUST be 99.5 (from Part 1
    // continuation) and best ask MUST be 101.4 (from Part 0 seed — NOT wiped out by Part 1's snapshot rows!).
    // Then at ts=2000 fresh snapshot resets book to bid 199.0 / ask 201.0!
    let mut tardis_bbo = Vec::new();
    tardis_opts.decode_events_with_book_filtered(
        Cursor::new(&tardis_buf),
        Some(1010),
        Some(2000),
        None,
        |ev, book| {
            tardis_bbo.push((ev.ts, book.best_bid(), book.best_ask()));
            Ok(())
        },
    )?;
    // After last delta (index 7, ts=1040): best_bid = 99.5, best_ask = 101.4!
    assert_eq!(tardis_bbo[7].0, 1040);
    assert_eq!(tardis_bbo[7].1, Some((99.5, 4.0)));
    assert_eq!(tardis_bbo[7].2, Some((101.4, 5.0)));
    // After fresh snapshot (last row, ts=2000): best_bid = 199.0, best_ask = 201.0!
    assert_eq!(tardis_bbo.last().unwrap().0, 2000);
    assert_eq!(tardis_bbo.last().unwrap().1, Some((199.0, 8.0)));
    assert_eq!(tardis_bbo.last().unwrap().2, Some((201.0, 7.0)));

    // 4. Periodic Top-N snapshot feed with `seed: true` keeps Snapshot-Diff active!
    let snap_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("is_snapshot", DataType::Boolean, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));
    let mut s_ts = Vec::new();
    let mut s_snap = Vec::new();
    let mut s_side = Vec::new();
    let mut s_p = Vec::new();
    let mut s_q = Vec::new();
    for f in 0..30usize {
        let t = 5000 + f as i64 * 100;
        for lvl in 0usize..10 {
            s_ts.push(t);
            s_snap.push(true);
            s_side.push("bid");
            s_p.push(100.0 - lvl as f64 * 0.5);
            s_q.push(if lvl == 0 && f % 5 == 0 {
                2.5 + (f % 3) as f64
            } else {
                (10 + lvl) as f64 / 10.0
            });
        }
        for lvl in 0usize..10 {
            s_ts.push(t);
            s_snap.push(true);
            s_side.push("ask");
            s_p.push(100.5 + lvl as f64 * 0.5);
            s_q.push((30 + lvl * 2) as f64 / 10.0);
        }
    }
    let snap_batch = RecordBatch::try_new(
        snap_schema,
        vec![
            Arc::new(Int64Array::from(s_ts)),
            Arc::new(BooleanArray::from(s_snap)),
            Arc::new(StringArray::from(s_side)),
            Arc::new(Float64Array::from(s_p)),
            Arc::new(Float64Array::from(s_q)),
        ],
    )?;
    let snap_seed_opts = Options {
        workers: 1,
        rows: 200, // exact frame boundary (10 frames per part)
        max_bytes: 1 << 20,
        seed: true,
    };
    let snap_unseeded_opts = Options {
        seed: false,
        ..snap_seed_opts
    };
    let mut snap_seeded_buf = Vec::new();
    let mut snap_unseeded_buf = Vec::new();
    let sp = snap_seed_opts.encode(
        [Ok(snap_batch.clone())],
        &mut snap_seeded_buf,
        Format::Blocked,
    )?;
    snap_unseeded_opts.encode([Ok(snap_batch)], &mut snap_unseeded_buf, Format::Blocked)?;
    assert_eq!(sp.len(), 3);
    assert!(
        snap_seed_opts
            .inspect(Cursor::new(&snap_seeded_buf))?
            .seeded
    );
    // Every part starts with a new snapshot -> NO redundant BODY_FLAG_BOOK_SEED -> exact same byte size!
    assert_eq!(snap_seeded_buf.len(), snap_unseeded_buf.len());
    assert!(
        snap_seed_opts
            .decode_seed_filtered(Cursor::new(&snap_seeded_buf), Some(sp[1].min_ts), None)?
            .is_none()
    );

    // 5. Multi-symbol seeded container + `--symbol` BBO replay & multi-book-without-symbol rejection.
    let ms_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("is_snapshot", DataType::Boolean, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));
    let mut m_ts = Vec::new();
    let mut m_sym = Vec::new();
    let mut m_snap = Vec::new();
    let mut m_side = Vec::new();
    let mut m_p = Vec::new();
    let mut m_q = Vec::new();
    // Snapshot at t=0 for BTC (90000/90001, 89999/90002) and ETH (3000/3001, 2999/3002)
    for (sym, bp1, bp2, ap1, ap2) in [
        ("BTC", 90_000.0, 89_999.0, 90_001.0, 90_002.0),
        ("ETH", 3_000.0, 2_999.0, 3_001.0, 3_002.0),
    ] {
        for (sd, p, q) in [
            ("bid", bp1, 1.0),
            ("bid", bp2, 2.0),
            ("ask", ap1, 3.0),
            ("ask", ap2, 4.0),
        ] {
            m_ts.push(1000);
            m_sym.push(sym);
            m_snap.push(true);
            m_side.push(sd);
            m_p.push(p);
            m_q.push(q);
        }
    }
    for f in 1..=40usize {
        let t = 1000 + f as i64 * 10;
        m_ts.extend_from_slice(&[t, t, t + 1, t + 1]);
        m_sym.extend_from_slice(&["BTC", "BTC", "ETH", "ETH"]);
        m_snap.extend_from_slice(&[false, false, false, false]);
        m_side.extend_from_slice(&["bid", "ask", "bid", "ask"]);
        m_p.extend_from_slice(&[90_000.0, 90_001.0, 3_000.0, 3_001.0]);
        let q = if f % 2 == 0 { 0.0 } else { 5.0 + f as f64 };
        m_q.extend_from_slice(&[q, q, q, q]);
    }
    let ms_batch = RecordBatch::try_new(
        ms_schema,
        vec![
            Arc::new(Int64Array::from(m_ts)),
            Arc::new(StringArray::from(m_sym)),
            Arc::new(BooleanArray::from(m_snap)),
            Arc::new(StringArray::from(m_side)),
            Arc::new(Float64Array::from(m_p)),
            Arc::new(Float64Array::from(m_q)),
        ],
    )?;
    let ms_opts = Options {
        workers: 2,
        rows: 40,
        max_bytes: 1 << 20,
        seed: true,
    };
    let mut ms_buf = Vec::new();
    let ms_parts = ms_opts.encode([Ok(ms_batch)], &mut ms_buf, Format::Blocked)?;
    assert!(ms_parts.len() >= 4);
    ms_opts.verify(Cursor::new(&ms_buf))?;

    // Calling BBO replay WITHOUT symbol on multi-symbol container MUST fail with InvalidInput!
    assert!(matches!(
        ms_opts
            .decode_events_with_bbo_filtered(Cursor::new(&ms_buf), None, None, None, |_, _| Ok(())),
        Err(Error::InvalidInput(_))
    ));

    // O(1) decode_seed_filtered for ETH at Part 2 returns ONLY ETH's seed.
    let eth_seed = ms_opts
        .decode_seed_filtered(Cursor::new(&ms_buf), Some(ms_parts[2].min_ts), Some("ETH"))?
        .expect("ETH must have seed in Part 2");
    assert_eq!(eth_seed.seeds.len(), 1);
    assert_eq!(eth_seed.seeds[0].symbol.as_deref(), Some("ETH"));

    // Verify ETH BBO replay starting mid-file (Part 2) matches full-prefix ETH replay!
    let mut eth_truth = BookState::new();
    let mut eth_expected = Vec::new();
    ms_opts.decode_events_filtered(Cursor::new(&ms_buf), None, None, Some("ETH"), |ev| {
        eth_truth.apply(ev);
        if ev.ts >= ms_parts[2].min_ts {
            eth_expected.push((ev, eth_truth.best_bid(), eth_truth.best_ask()));
        }
        Ok(())
    })?;
    for workers in [1usize, 4] {
        let mut eth_got = Vec::new();
        Options {
            workers,
            rows: 40,
            max_bytes: 1 << 20,
            ..Options::default()
        }
        .decode_events_with_book_filtered(
            Cursor::new(&ms_buf),
            Some(ms_parts[2].min_ts),
            None,
            Some("ETH"),
            |ev, book| {
                eth_got.push((ev, book.best_bid(), book.best_ask()));
                Ok(())
            },
        )?;
        assert_eq!(eth_got, eth_expected);
    }
    Ok(())
}

#[test]
fn salvage_truncated_corrupted_intact_multisymbol_seeded_and_budget_guard() -> Result<()> {
    let full = make_bybit_batch(10_000, 1_000);
    let opts = Options {
        workers: 2,
        rows: 200,
        max_bytes: 16 << 20,
        seed: true,
    };
    let mut archive = Vec::new();
    let parts = opts.encode([Ok(full.clone())], &mut archive, Format::Blocked)?;
    assert_eq!(parts.len(), 5);

    // 1. Already-intact seeded LOBZ -> was_intact == true, discarded_bytes == 0, preserves seeded!
    for workers in [1usize, 4] {
        let mut out = Vec::new();
        let report = Options { workers, ..opts }.salvage(Cursor::new(&archive), &mut out)?;
        assert!(report.was_intact);
        assert_eq!(report.discarded_bytes, 0);
        assert_eq!(report.recovered_parts, 5);
        assert_eq!(report.recovered_rows, 1_000);
        assert!(report.seeded);
        assert_eq!(report.output_bytes, out.len() as u64);
        let info = opts.verify(Cursor::new(&out))?;
        assert!(info.seeded);
        assert_eq!(info.total_rows, 1_000);
    }

    // 2. Truncated mid-Part 3 -> recovers Parts 0, 1, 2 cleanly!
    let cut_mid_p3 = (parts[3].offset + u64::from(parts[3].len) / 2) as usize;
    let truncated_p3 = &archive[..cut_mid_p3];
    let mut recovered_p3 = Vec::new();
    let rep_p3 =
        Options { workers: 4, ..opts }.salvage(Cursor::new(truncated_p3), &mut recovered_p3)?;
    assert!(!rep_p3.was_intact);
    assert_eq!(rep_p3.recovered_parts, 3);
    assert_eq!(rep_p3.recovered_rows, 600);
    assert_eq!(rep_p3.stopped_at_offset, parts[3].offset - 4);
    assert_eq!(
        rep_p3.discarded_bytes,
        truncated_p3.len() as u64 - rep_p3.stopped_at_offset
    );
    assert!(rep_p3.seeded);
    let ver_p3 = opts.verify(Cursor::new(&recovered_p3))?;
    assert!(ver_p3.seeded);
    let mut dec_p3 = Vec::new();
    opts.decode(Cursor::new(&recovered_p3), |b| {
        dec_p3.push(b);
        Ok(())
    })?;
    assert_eq!(concat_all(&dec_p3), full.slice(0, 600));
    // Seeded mid-file BBO still works on salvaged file!
    assert!(
        opts.decode_seed_filtered(Cursor::new(&recovered_p3), Some(parts[2].min_ts), None)?
            .is_some()
    );

    // 3. Truncated inside LOBX footer -> recovers ALL 5 parts!
    let cut_footer = archive.len() - 20;
    let mut recovered_footer = Vec::new();
    let rep_footer = opts.salvage(Cursor::new(&archive[..cut_footer]), &mut recovered_footer)?;
    assert!(!rep_footer.was_intact);
    assert_eq!(rep_footer.recovered_parts, 5);
    assert_eq!(rep_footer.recovered_rows, 1_000);
    assert!(rep_footer.discarded_bytes > 0);
    let mut dec_all = Vec::new();
    opts.decode(Cursor::new(&recovered_footer), |b| {
        dec_all.push(b);
        Ok(())
    })?;
    assert_eq!(concat_all(&dec_all), full);

    // 4. Corrupted middle Part 2 -> recovers prefix Parts 0 & 1 (both workers=1 and workers=4)!
    let mut corrupt_p2 = archive.clone();
    corrupt_p2[(parts[2].offset + u64::from(parts[2].len) / 2) as usize] ^= 0xFF;
    for workers in [1usize, 4] {
        let mut out = Vec::new();
        let rep = Options { workers, ..opts }.salvage(Cursor::new(&corrupt_p2), &mut out)?;
        assert!(!rep.was_intact);
        assert_eq!(rep.recovered_parts, 2);
        assert_eq!(rep.recovered_rows, 400);
        assert_eq!(rep.stopped_at_offset, parts[2].offset - 4);
        assert_eq!(
            rep.discarded_bytes,
            corrupt_p2.len() as u64 - rep.stopped_at_offset
        );
        opts.verify(Cursor::new(&out))?;
    }

    // 5. Budget-too-small LimitExceeded guard (MUST NOT silently drop valid parts!):
    // (a) tight rows (< 200)
    let mut out_tight_rows = Vec::new();
    assert!(matches!(
        Options {
            workers: 2,
            rows: 100,
            max_bytes: 16 << 20,
            ..Options::default()
        }
        .salvage(Cursor::new(&archive), &mut out_tight_rows),
        Err(Error::LimitExceeded(_))
    ));
    assert_eq!(out_tight_rows.len(), 0);

    // (b) tight max_bytes smaller than Part 0 encoded byte length (triggers b"LOBP" magic guard!)
    let mut out_tight_enc = Vec::new();
    assert!(matches!(
        Options {
            workers: 1,
            rows: 200,
            max_bytes: (parts[0].len as usize) - 1,
            ..Options::default()
        }
        .salvage(Cursor::new(&archive), &mut out_tight_enc),
        Err(Error::LimitExceeded(_))
    ));
    assert_eq!(out_tight_enc.len(), 0);

    // (c) tight max_bytes larger than encoded Part 0 but smaller than logical Arrow bytes!
    let mut out_tight_log = Vec::new();
    assert!(matches!(
        Options {
            workers: 2,
            rows: 200,
            max_bytes: parts[0].len as usize + 64,
            ..Options::default()
        }
        .salvage(Cursor::new(&archive), &mut out_tight_log),
        Err(Error::LimitExceeded(_))
    ));
    assert_eq!(out_tight_log.len(), 0);

    // 6. 0-part failure (corrupted Part 0) -> CorruptData and writes 0 bytes!
    let mut corrupt_p0 = archive.clone();
    corrupt_p0[(parts[0].offset + u64::from(parts[0].len) / 2) as usize] ^= 0xFF;
    let mut out_zero = Vec::new();
    assert!(matches!(
        opts.salvage(Cursor::new(&corrupt_p0), &mut out_zero),
        Err(Error::CorruptData(_))
    ));
    assert_eq!(out_zero.len(), 0);

    // 7. Standalone LOBP rejected with InvalidInput and 0 bytes written!
    let mut single_lobp = Vec::new();
    Options::default().encode([Ok(full.slice(0, 20))], &mut single_lobp, Format::Single)?;
    let mut out_single = Vec::new();
    assert!(matches!(
        opts.salvage(Cursor::new(&single_lobp), &mut out_single),
        Err(Error::InvalidInput(_))
    ));
    assert_eq!(out_single.len(), 0);

    // 8. Multi-symbol salvage preserves LOBX_EXT_SYMBOLS for recovered symbols only.
    let make_sym_part = |sym: &str, base_ts: i64| -> RecordBatch {
        let s = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Int64, false),
            Field::new("symbol", DataType::Utf8, false),
            Field::new("side", DataType::Utf8, false),
            Field::new("price", DataType::Float64, false),
            Field::new("qty", DataType::Float64, false),
        ]));
        RecordBatch::try_new(
            s,
            vec![
                Arc::new(Int64Array::from(vec![base_ts, base_ts])),
                Arc::new(StringArray::from(vec![sym, sym])),
                Arc::new(StringArray::from(vec!["bid", "ask"])),
                Arc::new(Float64Array::from(vec![100.0, 100.5])),
                Arc::new(Float64Array::from(vec![1.0, 2.0])),
            ],
        )
        .unwrap()
    };
    let ms_opts = Options {
        workers: 1,
        rows: 2,
        max_bytes: 1 << 20,
        ..Options::default()
    };
    let mut ms_archive = Vec::new();
    let ms_parts = ms_opts.encode(
        [
            Ok(make_sym_part("BTC", 100)),
            Ok(make_sym_part("ETH", 200)),
            Ok(make_sym_part("SOL", 300)),
        ],
        &mut ms_archive,
        Format::Blocked,
    )?;
    let cut_sol = (ms_parts[2].offset + u64::from(ms_parts[2].len) / 2) as usize;
    let mut ms_salvaged = Vec::new();
    let ms_rep = ms_opts.salvage(Cursor::new(&ms_archive[..cut_sol]), &mut ms_salvaged)?;
    assert_eq!(ms_rep.recovered_parts, 2);
    assert_eq!(ms_rep.symbols, vec!["BTC", "ETH"]);
    let ms_info = ms_opts.verify(Cursor::new(&ms_salvaged))?;
    assert_eq!(ms_info.symbols, vec!["BTC", "ETH"]);
    Ok(())
}

fn push_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn read_u32_le(src: &[u8], pos: &mut usize) -> u32 {
    let val = u32::from_le_bytes(src[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    val
}

fn skip_lobp_prefix(part: &[u8], has_multi: bool) -> usize {
    assert_eq!(&part[..4], b"LOBP");
    let mut pos = 28; // magic(4) + ver/flags/res(4) + rows(4) + min_ts(8) + max_ts(8)
    let schema_len = read_u32_le(part, &mut pos) as usize;
    pos += schema_len;
    if has_multi {
        // Multi-book with 1 varying string column (`symbol`): num_books + unique strings + map_tag(0).
        let _num_books = read_u32_le(part, &mut pos);
        let uniq = read_u32_le(part, &mut pos) as usize;
        for _ in 0..uniq {
            let slen = read_u32_le(part, &mut pos) as usize;
            pos += slen;
        }
        if uniq > 1 {
            let map_tag = part[pos];
            pos += 1;
            if map_tag == 1 {
                let idx_len = read_u32_le(part, &mut pos) as usize;
                pos += idx_len;
            }
        }
    } else {
        // Single-book with 1 string column (`symbol`): len + utf8.
        let slen = read_u32_le(part, &mut pos) as usize;
        pos += slen;
    }
    pos
}

fn make_const_seed_bytes(levels: u64) -> Vec<u8> {
    let mut seed = Vec::new();
    seed.push(0); // seed_flags = 0
    push_varint(&mut seed, levels); // bid_count
    push_varint(&mut seed, 0); // ask_count
    push_varint(&mut seed, 0); // first_slot = 0
    if levels > 1 {
        seed.push(0); // Tag 0x00 constant slot_gaps
        push_varint(&mut seed, 0); // gap = 0 -> consecutive slots 0..levels
    }
    seed.push(0); // Tag 0x00 constant qtys
    push_varint(&mut seed, 1); // qty = 1
    seed
}

fn inject_const_seed_bomb(base_lobp: &[u8], num_books: usize, with_ptable: bool) -> Vec<u8> {
    let seed_levels = lobz::core::MAX_SEED_LEVELS as u64;
    let seed_bytes = make_const_seed_bytes(seed_levels);
    let ptable_bytes = [0u8, 0u8]; // Tag 0x00 constant gap = 0
    let body_end = base_lobp.len() - 4;
    let prefix_end = skip_lobp_prefix(base_lobp, num_books > 1);

    let mut out = Vec::with_capacity(base_lobp.len() + num_books * 32);
    out.extend_from_slice(&base_lobp[..prefix_end]);

    let mut pos = prefix_end;
    if num_books > 1 {
        let total_frames = read_u32_le(base_lobp, &mut pos);
        let order_len = read_u32_le(base_lobp, &mut pos) as usize;
        out.extend_from_slice(&total_frames.to_le_bytes());
        out.extend_from_slice(&(order_len as u32).to_le_bytes());
        out.extend_from_slice(&base_lobp[pos..pos + order_len]);
        pos += order_len;
    }

    for _ in 0..num_books {
        if num_books > 1 {
            let book_rows = read_u32_le(base_lobp, &mut pos);
            out.extend_from_slice(&book_rows.to_le_bytes());
        }
        let orig_flags = base_lobp[pos];
        assert_eq!(orig_flags, 0, "base book must have plain flags == 0");
        let p_scale = base_lobp[pos + 1];
        let q_scale = base_lobp[pos + 2];
        pos += 3;
        pos += 8 + 8 + 4; // skip orig price_lo, price_step, price_span
        let meta_len = read_u32_le(base_lobp, &mut pos) as usize;
        let meta_slice = &base_lobp[pos..pos + meta_len];
        pos += meta_len;

        let new_flags = if with_ptable { 0x02 | 0x04 } else { 0x02 };
        let price_lo: i64 = if with_ptable { -100 } else { 0 };
        let price_step: u64 = 1;
        let price_span: u32 = seed_levels as u32;
        out.extend_from_slice(&[new_flags, p_scale, q_scale]);
        out.extend_from_slice(&price_lo.to_le_bytes());
        out.extend_from_slice(&price_step.to_le_bytes());
        out.extend_from_slice(&price_span.to_le_bytes());
        if with_ptable {
            out.extend_from_slice(&(ptable_bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(&ptable_bytes);
        }
        out.extend_from_slice(&(meta_len as u32).to_le_bytes());
        out.extend_from_slice(meta_slice);
        out.extend_from_slice(&(seed_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&seed_bytes);
    }

    // Copy untouched dict_len + dict_bytes + model_bytes and append fresh CRC-32.
    out.extend_from_slice(&base_lobp[pos..body_end]);
    let crc = crc32fast::hash(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    out
}

#[test]
fn multi_and_single_book_seed_and_ptable_dos_budget_enforced() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));

    // 1. Multi-book Tag 0x00 bomb: 32 books x 1 row each, each carrying a 65,536-level seed
    //    (32 MiB seed-only, or 48 MiB with 65,536-entry price_table) from a < 4 KiB wire payload!
    let n_books = 32usize;
    let syms: Vec<String> = (0..n_books).map(|i| format!("S{i:02}")).collect();
    let multi_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(
                (0..n_books).map(|i| 1000 + i as i64),
            )),
            Arc::new(StringArray::from_iter_values(
                syms.iter().map(String::as_str),
            )),
            Arc::new(StringArray::from(vec!["bid"; n_books])),
            Arc::new(Float64Array::from(vec![0.0; n_books])),
            Arc::new(Float64Array::from(vec![1.0; n_books])),
        ],
    )?;
    let mut base_multi = Vec::new();
    Options::default().encode([Ok(multi_batch)], &mut base_multi, Format::Single)?;

    for with_ptable in [false, true] {
        let bomb = inject_const_seed_bomb(&base_multi, n_books, with_ptable);
        assert!(
            bomb.len() < 4096,
            "crafted multi-book bomb must be compact (< 4 KiB), got {} B",
            bomb.len()
        );

        let tight = Options {
            workers: 1,
            rows: 1024,
            max_bytes: 2 << 20, // 2 MiB << 32 MiB / 48 MiB logical seed+ptable
            seed: false,
        };
        assert!(matches!(
            tight.decode(Cursor::new(&bomb), |_| Ok(())),
            Err(Error::LimitExceeded(_))
        ));
        assert!(matches!(
            tight.verify(Cursor::new(&bomb)),
            Err(Error::LimitExceeded(_))
        ));
        assert!(matches!(
            tight.decode_seed_filtered(Cursor::new(&bomb), None, None),
            Err(Error::LimitExceeded(_))
        ));
        assert!(matches!(
            tight.decode_seed_filtered(Cursor::new(&bomb), None, Some("S00")),
            Err(Error::LimitExceeded(_))
        ));
        assert!(matches!(
            tight.decode_events(Cursor::new(&bomb), |_| Ok(())),
            Err(Error::LimitExceeded(_))
        ));
        assert!(matches!(
            tight.decode_meta(Cursor::new(&bomb), |_| Ok(())),
            Err(Error::LimitExceeded(_))
        ));
        assert!(matches!(
            tight.decode_events_with_bbo_filtered(
                Cursor::new(&bomb),
                None,
                None,
                Some("S00"),
                |_, _| Ok(()),
            ),
            Err(Error::LimitExceeded(_))
        ));

        // Falsifiable positive control: with a 64 MiB budget, metadata + seed envelope parse cleanly!
        let generous = Options {
            max_bytes: 64 << 20,
            ..tight
        };
        let seeds = generous
            .decode_seed_filtered(Cursor::new(&bomb), None, None)?
            .expect("crafted bomb must be structurally valid under generous budget");
        assert_eq!(seeds.seeds.len(), n_books);
        assert_eq!(seeds.seeds[0].seed.bids.len(), lobz::core::MAX_SEED_LEVELS);
        let mut frame_count = 0usize;
        generous.decode_meta(Cursor::new(&bomb), |pf| {
            frame_count += pf.frames.len();
            Ok(())
        })?;
        assert_eq!(frame_count, n_books);
    }

    // 2. Single-book Tag 0x00 bomb: 1 row + 65,536-level seed (1 MiB) + 65,536-entry ptable (512 KiB)
    //    = 1.5 MiB aux logical bytes from < 1 KiB wire payload.
    let single_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1000])),
            Arc::new(StringArray::from(vec!["BTCUSDT"])),
            Arc::new(StringArray::from(vec!["bid"])),
            Arc::new(Float64Array::from(vec![0.0])),
            Arc::new(Float64Array::from(vec![1.0])),
        ],
    )?;
    let mut base_single = Vec::new();
    Options::default().encode([Ok(single_batch)], &mut base_single, Format::Single)?;
    let single_bomb = inject_const_seed_bomb(&base_single, 1, true);
    assert!(single_bomb.len() < 1024);

    // Reject both when seed alone exceeds budget (512 KiB) AND when seed + ptable cumulatively exceed (1.2 MiB).
    for limit in [512 << 10, 1_200_000] {
        let tight = Options {
            workers: 1,
            rows: 1024,
            max_bytes: limit,
            seed: false,
        };
        assert!(matches!(
            tight.decode(Cursor::new(&single_bomb), |_| Ok(())),
            Err(Error::LimitExceeded(_))
        ));
        assert!(matches!(
            tight.verify(Cursor::new(&single_bomb)),
            Err(Error::LimitExceeded(_))
        ));
        assert!(matches!(
            tight.decode_seed_filtered(Cursor::new(&single_bomb), None, None),
            Err(Error::LimitExceeded(_))
        ));
        assert!(matches!(
            tight.decode_events(Cursor::new(&single_bomb), |_| Ok(())),
            Err(Error::LimitExceeded(_))
        ));
        assert!(matches!(
            tight.decode_meta(Cursor::new(&single_bomb), |_| Ok(())),
            Err(Error::LimitExceeded(_))
        ));
        assert!(matches!(
            tight.decode_events_with_bbo_filtered(
                Cursor::new(&single_bomb),
                None,
                None,
                None,
                |_, _| Ok(())
            ),
            Err(Error::LimitExceeded(_))
        ));
    }
    let ok_single = Options {
        workers: 1,
        rows: 1024,
        max_bytes: 2 << 20,
        seed: false,
    };
    let single_seed = ok_single
        .decode_seed_filtered(Cursor::new(&single_bomb), None, None)?
        .expect("single-book seed must parse cleanly at 2 MiB budget");
    assert_eq!(
        single_seed.seeds[0].seed.bids.len(),
        lobz::core::MAX_SEED_LEVELS
    );
    assert_eq!(single_seed.seeds[0].seed.bids[0].price_ticks, -100);

    // 3. End-to-end encoder-produced multi-book seeded LOBZ boundary check:
    //    Part 0 builds 4 books x 256 resting levels (1,024 levels -> 16,384 seed bytes in Part 1);
    //    Part 1 has only 4 rows (1 per book, tiny compressed + Arrow size) carrying that 16 KiB seed!
    let mut ts = Vec::new();
    let mut sym = Vec::new();
    let mut side = Vec::new();
    let mut price = Vec::new();
    let mut qty = Vec::new();
    let real_syms = ["BTC", "ETH", "SOL", "XRP"];
    for s in real_syms {
        for lvl in 0..256usize {
            ts.push(1_000);
            sym.push(s);
            side.push("bid");
            price.push(100.0 + lvl as f64);
            qty.push(1.0 + (lvl % 5) as f64);
        }
    }
    // Part 1: 4 rows (1 per symbol) at ts=2_000.
    for (idx, s) in real_syms.iter().enumerate() {
        ts.push(2_000 + idx as i64);
        sym.push(*s);
        side.push("bid");
        price.push(100.0);
        qty.push(2.0);
    }
    let real_batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(ts)),
            Arc::new(StringArray::from(sym)),
            Arc::new(StringArray::from(side)),
            Arc::new(Float64Array::from(price)),
            Arc::new(Float64Array::from(qty)),
        ],
    )?;
    let enc_opts = Options {
        workers: 1,
        rows: 1024, // Part 0 = 1024 rows (4 x 256), Part 1 = 4 rows carrying 1024 seed levels = 16,384 B
        max_bytes: 1 << 20,
        seed: true,
    };
    let mut seeded_lobz = Vec::new();
    let parts = enc_opts.encode([Ok(real_batch)], &mut seeded_lobz, Format::Blocked)?;
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[1].rows, 4);
    assert!(
        (parts[1].len as usize) < 4096,
        "Part 1 compressed length should be < 4 KiB, got {}",
        parts[1].len
    );

    // Query Part 1 (ts >= 2000) with max_bytes = 8,192 (> compressed Part 1 and > Arrow columns,
    // but < 16,384 cumulative seed bytes across the 4 books!).
    let p1_tight = Options {
        workers: 1,
        rows: 1024,
        max_bytes: 8_192,
        seed: false,
    };
    assert!(matches!(
        p1_tight.decode_range(Cursor::new(&seeded_lobz), Some(2_000), None, |_| Ok(())),
        Err(Error::LimitExceeded(_))
    ));
    assert!(matches!(
        p1_tight.decode_seed_filtered(Cursor::new(&seeded_lobz), Some(2_000), None),
        Err(Error::LimitExceeded(_))
    ));
    assert!(matches!(
        p1_tight.decode_events_range(Cursor::new(&seeded_lobz), Some(2_000), None, |_| Ok(())),
        Err(Error::LimitExceeded(_))
    ));
    assert!(matches!(
        p1_tight.decode_meta_range(Cursor::new(&seeded_lobz), Some(2_000), None, |_| Ok(())),
        Err(Error::LimitExceeded(_))
    ));
    assert!(matches!(
        p1_tight.decode_events_with_bbo_filtered(
            Cursor::new(&seeded_lobz),
            Some(2_000),
            None,
            Some("BTC"),
            |_, _| Ok(()),
        ),
        Err(Error::LimitExceeded(_))
    ));
    // Extract standalone Part 1 LOBP bytes to verify `verify` and `decode` directly as well.
    let p1_start = parts[1].offset as usize;
    let p1_bytes = &seeded_lobz[p1_start..p1_start + parts[1].len as usize];
    assert!(matches!(
        p1_tight.verify(Cursor::new(p1_bytes)),
        Err(Error::LimitExceeded(_))
    ));
    assert!(matches!(
        p1_tight.decode(Cursor::new(p1_bytes), |_| Ok(())),
        Err(Error::LimitExceeded(_))
    ));

    // With max_bytes = 32,768 (>= 16,384 seed bytes), ALL operations on Part 1 succeed!
    let p1_ok = Options {
        max_bytes: 32_768,
        ..p1_tight
    };
    p1_ok.verify(Cursor::new(p1_bytes))?;
    let mut p1_batches = Vec::new();
    p1_ok.decode(Cursor::new(p1_bytes), |b| {
        p1_batches.push(b);
        Ok(())
    })?;
    assert_eq!(p1_batches.len(), 1);
    assert_eq!(p1_batches[0].num_rows(), 4);
    let p1_seed = p1_ok
        .decode_seed_filtered(Cursor::new(p1_bytes), None, None)?
        .expect("Part 1 must expose 4 book seeds");
    assert_eq!(p1_seed.seeds.len(), 4);
    let mut ev_n = 0usize;
    p1_ok.decode_events(Cursor::new(p1_bytes), |_| {
        ev_n += 1;
        Ok(())
    })?;
    assert_eq!(ev_n, 4);
    let mut meta_n = 0usize;
    p1_ok.decode_meta(Cursor::new(p1_bytes), |pf| {
        meta_n += pf.frames.len();
        Ok(())
    })?;
    assert_eq!(meta_n, 4);
    let mut bbo_n = 0usize;
    p1_ok.decode_events_with_bbo_filtered(
        Cursor::new(p1_bytes),
        None,
        None,
        Some("BTC"),
        |_, _| {
            bbo_n += 1;
            Ok(())
        },
    )?;
    assert_eq!(bbo_n, 1);

    Ok(())
}

#[test]
fn seeded_snapshot_with_per_row_seq_preserves_all_levels() -> Result<()> {
    // Regression: an initial snapshot whose `seq` increments per row (1..=20)
    // at identical `(ts, u)` must NOT reset the resting book on every row.
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("u", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
        Field::new("is_snapshot", DataType::Boolean, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));

    let mut ts = Vec::new();
    let mut u = Vec::new();
    let mut seq = Vec::new();
    let mut snap = Vec::new();
    let mut side = Vec::new();
    let mut price = Vec::new();
    let mut qty = Vec::new();

    // Part 0: 10-bid + 10-ask initial snapshot with per-row seq 1..=20.
    for i in 0..10 {
        ts.push(1_000);
        u.push(1);
        seq.push(i + 1);
        snap.push(true);
        side.push("bid");
        price.push(100.0 - i as f64);
        qty.push(10.0 + i as f64);
    }
    for i in 0..10 {
        ts.push(1_000);
        u.push(1);
        seq.push(11 + i);
        snap.push(true);
        side.push("ask");
        price.push(101.0 + i as f64);
        qty.push(20.0 + i as f64);
    }
    // Part 1: 4 delta updates touching only mid-depth levels, leaving BBO at 100.0 / 101.0.
    for j in 0..4 {
        ts.push(2_000 + j * 100);
        u.push(2 + j);
        seq.push(21 + j);
        snap.push(false);
        side.push(if j % 2 == 0 { "bid" } else { "ask" });
        price.push(if j % 2 == 0 { 95.0 } else { 105.0 });
        qty.push(5.0);
    }

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(ts)),
            Arc::new(Int64Array::from(u)),
            Arc::new(Int64Array::from(seq)),
            Arc::new(BooleanArray::from(snap)),
            Arc::new(StringArray::from(side)),
            Arc::new(Float64Array::from(price)),
            Arc::new(Float64Array::from(qty)),
        ],
    )?;

    let opts = Options {
        workers: 2,
        rows: 20,
        max_bytes: 8 << 20,
        seed: true,
    };
    let mut archive = Vec::new();
    opts.encode(std::iter::once(Ok(batch)), &mut archive, Format::Blocked)?;

    // Part 1 must carry ALL 10 resting bids and ALL 10 resting asks from Part 0's snapshot.
    let part_seed = opts
        .decode_seed_filtered(Cursor::new(&archive), Some(2_000), None)?
        .expect("Part 1 must carry resting book seed");
    assert_eq!(part_seed.seeds.len(), 1);
    assert_eq!(part_seed.seeds[0].seed.bids.len(), 10);
    assert_eq!(part_seed.seeds[0].seed.asks.len(), 10);

    // Mid-file BBO replay must observe untouched best bid 100.0 and best ask 101.0.
    let mut bbos = Vec::new();
    opts.decode_events_with_book_filtered(
        Cursor::new(&archive),
        Some(2_000),
        Some(2_300),
        None,
        |_, book| {
            bbos.push((book.best_bid(), book.best_ask()));
            Ok(())
        },
    )?;
    assert_eq!(bbos.len(), 4);
    for (bb, ba) in bbos {
        assert_eq!(bb, Some((100.0, 10.0)));
        assert_eq!(ba, Some((101.0, 20.0)));
    }

    Ok(())
}

#[test]
fn multi_book_part_prefix_oom_bombs_fail_closed() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("exchange", DataType::Utf8, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));
    let seed_batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1000, 1001])),
            Arc::new(StringArray::from(vec!["exA", "exB"])),
            Arc::new(StringArray::from(vec!["BTC", "ETH"])),
            Arc::new(StringArray::from(vec!["bid", "ask"])),
            Arc::new(Float64Array::from(vec![100.0, 200.0])),
            Arc::new(Float64Array::from(vec![1.0, 2.0])),
        ],
    )?;
    let mut base_part = Vec::new();
    Options::default().encode([Ok(seed_batch)], &mut base_part, Format::Single)?;
    let schema_len = u32::from_le_bytes(base_part[28..32].try_into().unwrap()) as usize;
    let schema_ipc = &base_part[32..32 + schema_len];

    let build_lobp = |flags: u8, rows: u32, tail: &[u8]| -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"LOBP");
        out.extend_from_slice(&[1, flags, 0, 0]);
        out.extend_from_slice(&rows.to_le_bytes());
        out.extend_from_slice(&1000i64.to_le_bytes());
        out.extend_from_slice(&2000i64.to_le_bytes());
        out.extend_from_slice(&(schema_ipc.len() as u32).to_le_bytes());
        out.extend_from_slice(schema_ipc);
        out.extend_from_slice(tail);
        let crc = crc32fast::hash(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    };

    let tight = Options {
        workers: 1,
        rows: 1024,
        max_bytes: 1 << 20,
        seed: false,
    };
    let huge_rows = Options {
        rows: i32::MAX as usize,
        ..tight
    };

    // 1. ~200B multi-book bomb: rows = i32::MAX, num_books = i32::MAX, unique_count = i32::MAX.
    let mut tail_a = Vec::new();
    tail_a.extend_from_slice(&(i32::MAX as u32).to_le_bytes()); // num_books
    tail_a.extend_from_slice(&(i32::MAX as u32).to_le_bytes()); // unique_count
    let bomb_a = build_lobp(0x01, i32::MAX as u32, &tail_a);
    assert!(bomb_a.len() < 512, "bomb_a len = {}", bomb_a.len());

    assert!(matches!(
        tight.decode(Cursor::new(&bomb_a), |_| Ok(())),
        Err(Error::LimitExceeded(_))
    ));
    assert!(matches!(
        tight.verify(Cursor::new(&bomb_a)),
        Err(Error::LimitExceeded(_))
    ));
    assert!(matches!(
        tight.decode_events(Cursor::new(&bomb_a), |_| Ok(())),
        Err(Error::LimitExceeded(_))
    ));
    assert!(matches!(
        tight.decode_meta(Cursor::new(&bomb_a), |_| Ok(())),
        Err(Error::LimitExceeded(_))
    ));
    assert!(matches!(
        tight.decode_seed_filtered(Cursor::new(&bomb_a), None, None),
        Err(Error::LimitExceeded(_))
    ));
    assert!(matches!(
        tight.decode_events_with_bbo_filtered(
            Cursor::new(&bomb_a),
            None,
            None,
            None,
            |_, _| Ok(())
        ),
        Err(Error::LimitExceeded(_))
    ));
    assert!(matches!(
        tight.inspect(Cursor::new(&bomb_a)),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        huge_rows.decode(Cursor::new(&bomb_a), |_| Ok(())),
        Err(Error::CorruptData(_))
    ));

    // 2. map_tag = 1 Pcodec/varint bomb: rows = i32::MAX, num_books = 100_000_000,
    //    col 0 has unique_count = 2 ("a", "b") and map_tag = 1 with tiny stream.
    let mut tail_b = Vec::new();
    tail_b.extend_from_slice(&100_000_000u32.to_le_bytes()); // num_books
    tail_b.extend_from_slice(&2u32.to_le_bytes()); // unique_count
    tail_b.extend_from_slice(&1u32.to_le_bytes());
    tail_b.push(b'a');
    tail_b.extend_from_slice(&1u32.to_le_bytes());
    tail_b.push(b'b');
    tail_b.push(1); // map_tag = 1 (indexed)
    let mut fake_idx = vec![1u8]; // compact_u32 mode 1
    push_varint(&mut fake_idx, 100_000_000);
    tail_b.extend_from_slice(&(fake_idx.len() as u32).to_le_bytes());
    tail_b.extend_from_slice(&fake_idx);
    let bomb_b = build_lobp(0x01, i32::MAX as u32, &tail_b);
    assert!(bomb_b.len() < 512, "bomb_b len = {}", bomb_b.len());

    assert!(matches!(
        tight.decode(Cursor::new(&bomb_b), |_| Ok(())),
        Err(Error::LimitExceeded(_))
    ));
    assert!(matches!(
        tight.verify(Cursor::new(&bomb_b)),
        Err(Error::LimitExceeded(_))
    ));
    assert!(matches!(
        tight.inspect(Cursor::new(&bomb_b)),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        huge_rows.verify(Cursor::new(&bomb_b)),
        Err(Error::CorruptData(_))
    ));

    // 3. unique_count > remaining body.len() / 4 after earlier column consumes padding.
    let mut tail_c = Vec::new();
    tail_c.extend_from_slice(&10u32.to_le_bytes()); // num_books = 10 (<= 400 / 36)
    tail_c.extend_from_slice(&1u32.to_le_bytes()); // col 0 unique_count = 1
    tail_c.extend_from_slice(&380u32.to_le_bytes());
    tail_c.extend_from_slice(&vec![b'x'; 380]); // leaves < 16 bytes for col 1
    tail_c.extend_from_slice(&10u32.to_le_bytes()); // col 1 unique_count = 10 (> body.len() / 4)
    tail_c.extend_from_slice(&[0u8; 8]);
    let bomb_c = build_lobp(0x01, 10, &tail_c);
    assert!(matches!(
        tight.inspect(Cursor::new(&bomb_c)),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        tight.verify(Cursor::new(&bomb_c)),
        Err(Error::CorruptData(_))
    ));

    // 4. map_tag = 1 where raw_idx consumes padding leaving < num_books * 36 bytes.
    let mut tail_d = Vec::new();
    tail_d.extend_from_slice(&10u32.to_le_bytes()); // num_books = 10
    tail_d.extend_from_slice(&2u32.to_le_bytes());
    tail_d.extend_from_slice(&1u32.to_le_bytes());
    tail_d.push(b'a');
    tail_d.extend_from_slice(&1u32.to_le_bytes());
    tail_d.push(b'b');
    tail_d.push(1); // map_tag = 1
    let mut pad_idx = vec![1u8, 10];
    pad_idx.resize(390, 0);
    tail_d.extend_from_slice(&(pad_idx.len() as u32).to_le_bytes());
    tail_d.extend_from_slice(&pad_idx);
    tail_d.extend_from_slice(&[0u8; 4]);
    let bomb_d = build_lobp(0x01, 10, &tail_d);
    assert!(matches!(
        tight.verify(Cursor::new(&bomb_d)),
        Err(Error::CorruptData(_))
    ));

    Ok(())
}

fn wrap_legacy_lobz_single_part(lobp: &[u8], rows: u32, min_ts: i64, max_ts: i64) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + 4 + lobp.len() + 36 + 12);
    out.extend_from_slice(b"LOBZ");
    out.extend_from_slice(&[1, 0, 0, 0]);
    out.extend_from_slice(&(lobp.len() as u32).to_le_bytes());
    let part_off = out.len() as u64;
    out.extend_from_slice(lobp);
    let mut footer = Vec::with_capacity(36);
    footer.extend_from_slice(&1u32.to_le_bytes());
    footer.extend_from_slice(&part_off.to_le_bytes());
    footer.extend_from_slice(&(lobp.len() as u32).to_le_bytes());
    footer.extend_from_slice(&rows.to_le_bytes());
    footer.extend_from_slice(&min_ts.to_le_bytes());
    footer.extend_from_slice(&max_ts.to_le_bytes());
    out.extend_from_slice(&footer);
    out.extend_from_slice(&(footer.len() as u32).to_le_bytes());
    out.extend_from_slice(b"LOBX");
    let crc = crc32fast::hash(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    out
}

#[test]
fn side_column_and_multi_book_intermediate_budgets_enforced() -> Result<()> {
    let side_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
        Field::new("orders", DataType::Int64, false),
    ]));

    // 1. Multi-book part: 20,000 BTC rows (1 frame) + 2 ETH rows (1 frame) with Pcodec-compressed
    //    Int64 side column (`orders` = 0..20_002 -> tiny on wire, 160 KiB intermediate Vec<i64>).
    let btc_n = 20_000usize;
    let eth_n = 2usize;
    let total = btc_n + eth_n;
    let mut ts = vec![1_000i64; btc_n];
    ts.extend([2_000, 2_000]);
    let mut sym = vec!["BTC"; btc_n];
    sym.extend(["ETH", "ETH"]);
    let mut side = vec!["bid"; btc_n];
    side.extend(["bid", "ask"]);
    let mut price = vec![100.0f64; btc_n];
    price.extend([200.0, 200.5]);
    let mut qty = vec![1.0f64; btc_n];
    qty.extend([2.0, 3.0]);
    let orders: Vec<i64> = (0..total as i64).collect();

    let multi_batch = RecordBatch::try_new(
        side_schema.clone(),
        vec![
            Arc::new(Int64Array::from(ts)),
            Arc::new(StringArray::from(sym)),
            Arc::new(StringArray::from(side)),
            Arc::new(Float64Array::from(price)),
            Arc::new(Float64Array::from(qty)),
            Arc::new(Int64Array::from(orders)),
        ],
    )?;
    let generous = Options {
        workers: 1,
        rows: 65_536,
        max_bytes: 4 << 20,
        seed: false,
    };
    let mut multi_part = Vec::new();
    generous.encode([Ok(multi_batch.clone())], &mut multi_part, Format::Single)?;
    assert!(
        multi_part.len() < 16_384,
        "expected compact Pcodec side part, got {} bytes",
        multi_part.len()
    );
    let legacy_multi = wrap_legacy_lobz_single_part(&multi_part, total as u32, 1_000, 2_000);

    // Tight budget (32 KiB): larger than compressed part (<16 KiB) and 2-row ETH output (<200 B),
    // but smaller than the 160 KiB intermediate Pcodec Int64 scratch allocation!
    let tight = Options {
        workers: 1,
        rows: 65_536,
        max_bytes: 32_768,
        seed: false,
    };
    assert!(matches!(
        tight.decode_filtered(
            Cursor::new(&multi_part),
            None,
            None,
            Some("ETH"),
            |_| Ok(())
        ),
        Err(Error::LimitExceeded(_))
    ));
    assert!(matches!(
        tight.verify(Cursor::new(&multi_part)),
        Err(Error::LimitExceeded(_))
    ));
    // Non-matching symbol fast-path (`out_rows == 0`) via legacy LOBZ must ALSO enforce budget!
    assert!(matches!(
        tight.decode_filtered(
            Cursor::new(&legacy_multi),
            None,
            None,
            Some("DOGE"),
            |_| Ok(())
        ),
        Err(Error::LimitExceeded(_))
    ));

    // Positive falsifiable control under generous budget.
    let mut got_eth = Vec::new();
    generous.decode_filtered(Cursor::new(&multi_part), None, None, Some("ETH"), |b| {
        got_eth.push(b);
        Ok(())
    })?;
    assert_eq!(concat_all(&got_eth), multi_batch.slice(btc_n, eth_n));
    let mut got_none = Vec::new();
    generous.decode_filtered(Cursor::new(&legacy_multi), None, None, Some("DOGE"), |b| {
        got_none.push(b);
        Ok(())
    })?;
    assert_eq!(got_none.len(), 0);

    // 2. Single-book `out_rows == 0` fast-path Pcodec bomb via legacy LOBZ without LOBX_EXT_SYMBOLS.
    let single_batch = RecordBatch::try_new(
        side_schema,
        vec![
            Arc::new(Int64Array::from(vec![1_000i64; btc_n])),
            Arc::new(StringArray::from(vec!["BTC"; btc_n])),
            Arc::new(StringArray::from(vec!["bid"; btc_n])),
            Arc::new(Float64Array::from(vec![100.0f64; btc_n])),
            Arc::new(Float64Array::from(vec![1.0f64; btc_n])),
            Arc::new(Int64Array::from_iter_values(0..btc_n as i64)),
        ],
    )?;
    let mut single_part = Vec::new();
    generous.encode([Ok(single_batch)], &mut single_part, Format::Single)?;
    assert!(single_part.len() < 16_384);
    let legacy_single = wrap_legacy_lobz_single_part(&single_part, btc_n as u32, 1_000, 1_000);
    assert!(matches!(
        tight.decode_filtered(
            Cursor::new(&legacy_single),
            None,
            None,
            Some("ETH"),
            |_| Ok(())
        ),
        Err(Error::LimitExceeded(_))
    ));
    generous.decode_filtered(Cursor::new(&legacy_single), None, None, Some("ETH"), |_| {
        Ok(())
    })?;

    // 3. Multi-book frame metadata budget (`total_frames * (size_of::<Frame>() + 4)`):
    //    4,000 single-row frames (3,999 BTC + 1 ETH) => 208 KiB metadata > 64 KiB budget.
    let plain_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("side_is_bid", DataType::Boolean, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));
    let nf = 4_000usize;
    let f_syms: Vec<&str> = (0..nf)
        .map(|i| if i == nf - 1 { "ETH" } else { "BTC" })
        .collect();
    let frame_batch = RecordBatch::try_new(
        plain_schema,
        vec![
            Arc::new(Int64Array::from_iter_values(0..nf as i64)),
            Arc::new(StringArray::from(f_syms)),
            Arc::new(BooleanArray::from(vec![true; nf])),
            Arc::new(Float64Array::from(vec![100.0; nf])),
            Arc::new(Float64Array::from(vec![1.0; nf])),
        ],
    )?;
    let mut frame_part = Vec::new();
    generous.encode([Ok(frame_batch)], &mut frame_part, Format::Single)?;
    assert!(frame_part.len() < 32_768);
    let tight_frames = Options {
        workers: 1,
        rows: 10_000,
        max_bytes: 64_000,
        seed: false,
    };
    assert!(matches!(
        tight_frames.decode_filtered(
            Cursor::new(&frame_part),
            None,
            None,
            Some("ETH"),
            |_| Ok(())
        ),
        Err(Error::LimitExceeded(_))
    ));
    assert!(matches!(
        tight_frames.decode_meta(Cursor::new(&frame_part), |_| Ok(())),
        Err(Error::LimitExceeded(_))
    ));
    assert!(matches!(
        tight_frames.decode_events(Cursor::new(&frame_part), |_| Ok(())),
        Err(Error::LimitExceeded(_))
    ));
    assert!(matches!(
        tight_frames.verify(Cursor::new(&frame_part)),
        Err(Error::LimitExceeded(_))
    ));
    let mut ok_eth = 0usize;
    generous.decode_filtered(Cursor::new(&frame_part), None, None, Some("ETH"), |b| {
        ok_eth += b.num_rows();
        Ok(())
    })?;
    assert_eq!(ok_eth, 1);

    Ok(())
}

#[test]
fn lobx_symbol_count_amplification_rejected_fail_closed() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("side_is_bid", DataType::Boolean, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![100, 100])),
            Arc::new(StringArray::from(vec!["BTC", "BTC"])),
            Arc::new(BooleanArray::from(vec![true, false])),
            Arc::new(Float64Array::from(vec![100.0, 101.0])),
            Arc::new(Float64Array::from(vec![1.0, 2.0])),
        ],
    )?;
    let opts = Options::default();
    let mut lobp = Vec::new();
    opts.encode([Ok(batch)], &mut lobp, Format::Single)?;

    let build_lobz_with_ext = |ext: &[u8]| -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"LOBZ");
        out.extend_from_slice(&[1, 0, 0, 0]);
        out.extend_from_slice(&(lobp.len() as u32).to_le_bytes());
        let part_off = out.len() as u64;
        out.extend_from_slice(&lobp);
        let mut footer = Vec::new();
        footer.extend_from_slice(&1u32.to_le_bytes());
        footer.extend_from_slice(&part_off.to_le_bytes());
        footer.extend_from_slice(&(lobp.len() as u32).to_le_bytes());
        footer.extend_from_slice(&2u32.to_le_bytes());
        footer.extend_from_slice(&100i64.to_le_bytes());
        footer.extend_from_slice(&100i64.to_le_bytes());
        footer.extend_from_slice(ext);
        out.extend_from_slice(&footer);
        out.extend_from_slice(&(footer.len() as u32).to_le_bytes());
        out.extend_from_slice(b"LOBX");
        let crc = crc32fast::hash(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    };

    // 1. sym_count = 67_108_864 (64M) inside tiny ext -> must fail immediately with CorruptData.
    let mut ext_amp = Vec::new();
    ext_amp.push(1); // LOBX_EXT_SYMBOLS
    ext_amp.extend_from_slice(&67_108_864u32.to_le_bytes());
    ext_amp.extend_from_slice(&[0u8; 16]);
    let amp_lobz = build_lobz_with_ext(&ext_amp);

    assert!(matches!(
        opts.inspect(Cursor::new(&amp_lobz)),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        opts.verify(Cursor::new(&amp_lobz)),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        opts.decode(Cursor::new(&amp_lobz), |_| Ok(())),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        opts.decode_filtered(Cursor::new(&amp_lobz), None, None, Some("BTC"), |_| Ok(())),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        opts.decode_events(Cursor::new(&amp_lobz), |_| Ok(())),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        opts.decode_meta(Cursor::new(&amp_lobz), |_| Ok(())),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        opts.decode_seed_filtered(Cursor::new(&amp_lobz), None, None),
        Err(Error::CorruptData(_))
    ));

    // 2. sym_count = 2 with ext.len() = 8 (< 2*4 + 1*2 = 10) -> truncated LOBX symbol index.
    let mut ext_trunc = vec![1u8];
    ext_trunc.extend_from_slice(&2u32.to_le_bytes());
    ext_trunc.extend_from_slice(&[0u8; 8]);
    let trunc_lobz = build_lobz_with_ext(&ext_trunc);
    assert!(matches!(
        opts.inspect(Cursor::new(&trunc_lobz)),
        Err(Error::CorruptData(_))
    ));

    // 3. Per-part symbol count > remaining ext.len() (2 valid symbols "A", "B", then count = 2
    //    with only 1 trailing byte instead of 2 ID varints).
    let mut ext_per_part = vec![1u8];
    ext_per_part.extend_from_slice(&2u32.to_le_bytes());
    ext_per_part.extend_from_slice(&1u32.to_le_bytes());
    ext_per_part.push(b'A');
    ext_per_part.extend_from_slice(&1u32.to_le_bytes());
    ext_per_part.push(b'B');
    ext_per_part.push(2); // count = 2
    ext_per_part.push(0); // only 1 byte left < count = 2
    let per_part_lobz = build_lobz_with_ext(&ext_per_part);
    assert!(matches!(
        opts.inspect(Cursor::new(&per_part_lobz)),
        Err(Error::CorruptData(_))
    ));

    Ok(())
}

#[test]
fn decimal128_core_scale_gt_precision_and_encode_magnitude_rejected() -> Result<()> {
    let opts = Options::default();

    // 1. Out-of-precision Decimal128(5, 2) price and qty rejected on encode with InvalidInput.
    let dec52_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("side_is_bid", DataType::Boolean, false),
        Field::new("price", DataType::Decimal128(5, 2), false),
        Field::new("qty", DataType::Decimal128(5, 2), false),
    ]));

    for bad_price in [999_999i128, 100_000, -100_000] {
        let batch = RecordBatch::try_new(
            dec52_schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1000])),
                Arc::new(BooleanArray::from(vec![true])),
                Arc::new(Decimal128Array::from(vec![bad_price]).with_precision_and_scale(5, 2)?),
                Arc::new(Decimal128Array::from(vec![100i128]).with_precision_and_scale(5, 2)?),
            ],
        )?;
        let mut out = Vec::new();
        assert!(
            matches!(
                opts.encode([Ok(batch)], &mut out, Format::Single),
                Err(Error::InvalidInput(_))
            ),
            "expected InvalidInput for out-of-precision Decimal128(5, 2) price {bad_price}"
        );
    }

    for bad_qty in [999_999i128, 100_000, -1] {
        let batch = RecordBatch::try_new(
            dec52_schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1000])),
                Arc::new(BooleanArray::from(vec![true])),
                Arc::new(Decimal128Array::from(vec![100i128]).with_precision_and_scale(5, 2)?),
                Arc::new(Decimal128Array::from(vec![bad_qty]).with_precision_and_scale(5, 2)?),
            ],
        )?;
        let mut out = Vec::new();
        assert!(
            matches!(
                opts.encode([Ok(batch)], &mut out, Format::Single),
                Err(Error::InvalidInput(_))
            ),
            "expected InvalidInput for out-of-precision Decimal128(5, 2) qty {bad_qty}"
        );
    }

    // Positive boundary control: exact max magnitude 99_999 / -99_999 round-trips losslessly.
    let ok_batch = RecordBatch::try_new(
        dec52_schema,
        vec![
            Arc::new(Int64Array::from(vec![1000, 1000])),
            Arc::new(BooleanArray::from(vec![true, false])),
            Arc::new(
                Decimal128Array::from(vec![-99_999i128, 99_999]).with_precision_and_scale(5, 2)?,
            ),
            Arc::new(Decimal128Array::from(vec![0i128, 99_999]).with_precision_and_scale(5, 2)?),
        ],
    )?;
    let mut ok_buf = Vec::new();
    opts.encode([Ok(ok_batch.clone())], &mut ok_buf, Format::Single)?;
    opts.verify(Cursor::new(&ok_buf))?;
    let mut decoded = Vec::new();
    opts.decode(Cursor::new(&ok_buf), |b| {
        decoded.push(b);
        Ok(())
    })?;
    assert_eq!(concat_all(&decoded), ok_batch);

    // 2. Wire-level Decimal128(2, 6) (scale > precision) in LOBP schema_ipc rejected by
    //    inspect / verify / decode with UnsupportedSchema (for both `price` and `qty`)!
    let ipc_opts =
        arrow_ipc::writer::IpcWriteOptions::try_new(8, false, arrow_ipc::MetadataVersion::V5)?;
    for (p_dt, q_dt) in [
        (DataType::Decimal128(2, 6), DataType::Decimal128(10, 6)),
        (DataType::Decimal128(10, 6), DataType::Decimal128(2, 6)),
    ] {
        let bad_schema = Schema::new(vec![
            Field::new("ts", DataType::Int64, false),
            Field::new("side_is_bid", DataType::Boolean, false),
            Field::new("price", p_dt, false),
            Field::new("qty", q_dt, false),
        ]);
        let mut schema_ipc = Vec::new();
        let ipc = arrow_ipc::writer::IpcDataGenerator::default()
            .schema_to_bytes_with_dictionary_tracker(
                &bad_schema,
                &mut arrow_ipc::writer::DictionaryTracker::new(true),
                &ipc_opts,
            );
        arrow_ipc::writer::write_message(&mut schema_ipc, ipc, &ipc_opts)?;

        let mut bad_scale_part = Vec::new();
        bad_scale_part.extend_from_slice(b"LOBP");
        bad_scale_part.extend_from_slice(&[1, 0, 0, 0]);
        bad_scale_part.extend_from_slice(&1u32.to_le_bytes());
        bad_scale_part.extend_from_slice(&1000i64.to_le_bytes());
        bad_scale_part.extend_from_slice(&1000i64.to_le_bytes());
        bad_scale_part.extend_from_slice(&(schema_ipc.len() as u32).to_le_bytes());
        bad_scale_part.extend_from_slice(&schema_ipc);
        let crc = crc32fast::hash(&bad_scale_part);
        bad_scale_part.extend_from_slice(&crc.to_le_bytes());

        assert!(matches!(
            opts.inspect(Cursor::new(&bad_scale_part)),
            Err(Error::UnsupportedSchema(_))
        ));
        assert!(matches!(
            opts.verify(Cursor::new(&bad_scale_part)),
            Err(Error::UnsupportedSchema(_))
        ));
        assert!(matches!(
            opts.decode(Cursor::new(&bad_scale_part), |_| Ok(())),
            Err(Error::UnsupportedSchema(_))
        ));
    }

    Ok(())
}

#[test]
fn batches_next_part_mixed_nullability_splits_within_max_bytes() -> Result<()> {
    // 41 fixed logical bytes/row: ts(8) + cts(8) + side_is_bid(1) + price(8) + qty(8) + tag(8).
    // Two nullable columns (`cts` and `tag`):
    //   Chunk 1: 800 rows, 0 nulls => 800 * 41 = 32,800 B.
    //   Chunk 2: 16 rows, 1 null in both `cts` and `tag` => 16 * 41 + 2 * 2 = 660 B.
    //   Combined: 816 rows with nulls in both columns => 816 * 41 + 2 * (816 / 8) = 33,660 B
    //             (sum of individual sizes was only 33,460 B — 200 B undercharged!).
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("cts", DataType::Int64, true),
        Field::new("side_is_bid", DataType::Boolean, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
        Field::new("tag", DataType::Int64, true),
    ]));

    let make_chunk = |n: usize, ts_val: i64, with_null: bool| -> Result<RecordBatch> {
        Ok(RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![ts_val; n])),
                Arc::new(Int64Array::from_iter(
                    (0..n).map(|i| (!(with_null && i == 0)).then_some(ts_val + 1)),
                )),
                Arc::new(BooleanArray::from_iter((0..n).map(|i| Some(i % 2 == 0)))),
                Arc::new(Float64Array::from(vec![100.0; n])),
                Arc::new(Float64Array::from(vec![1.0; n])),
                Arc::new(Int64Array::from_iter(
                    (0..n).map(|i| (!(with_null && i == 0)).then_some(42)),
                )),
            ],
        )?)
    };

    let c_no_null = make_chunk(800, 1_000, false)?;
    let c_with_null = make_chunk(16, 2_000, true)?;

    // Tight max_bytes = 33,500 lies strictly between 33,460 (old buggy sum) and 33,660 (true combined).
    let tight = Options {
        workers: 1,
        rows: 1_000,
        max_bytes: 33_500,
        seed: false,
    };

    // 1. Chunk 1 (0 nulls) then Chunk 2 (1 null): must split cleanly into 2 parts, and EVERY
    //    emitted part must pass `verify` and `decode` under the IDENTICAL `Options`!
    let mut blocked_fwd = Vec::new();
    let parts_fwd = tight.encode(
        [Ok(c_no_null.clone()), Ok(c_with_null.clone())],
        &mut blocked_fwd,
        Format::Blocked,
    )?;
    assert_eq!(parts_fwd.len(), 2);
    assert_eq!(parts_fwd[0].rows, 800);
    assert_eq!(parts_fwd[1].rows, 16);
    let info_fwd = tight.verify(Cursor::new(&blocked_fwd))?;
    assert_eq!(info_fwd.total_rows, 816);
    let mut dec_fwd = Vec::new();
    tight.decode(Cursor::new(&blocked_fwd), |b| {
        dec_fwd.push(b);
        Ok(())
    })?;
    assert_eq!(
        concat_all(&dec_fwd),
        concat_all(&[c_no_null.clone(), c_with_null.clone()])
    );

    // 2. Reverse order: Chunk 1 (1 null) then Chunk 2 (0 nulls) also grows the bitmap across
    //    all 816 rows and must split cleanly into 2 parts passing `verify` & `decode`!
    let mut blocked_rev = Vec::new();
    let parts_rev = tight.encode(
        [Ok(c_with_null.clone()), Ok(c_no_null.clone())],
        &mut blocked_rev,
        Format::Blocked,
    )?;
    assert_eq!(parts_rev.len(), 2);
    assert_eq!(parts_rev[0].rows, 16);
    assert_eq!(parts_rev[1].rows, 800);
    tight.verify(Cursor::new(&blocked_rev))?;
    let mut dec_rev = Vec::new();
    tight.decode(Cursor::new(&blocked_rev), |b| {
        dec_rev.push(b);
        Ok(())
    })?;
    assert_eq!(
        concat_all(&dec_rev),
        concat_all(&[c_with_null.clone(), c_no_null.clone()])
    );

    // 3. Format::Single under max_bytes = 33,500 must fail closed instead of emitting an
    //    oversized un-decodable LOBP part.
    let mut single_buf = Vec::new();
    assert!(matches!(
        tight.encode(
            [Ok(c_no_null.clone()), Ok(c_with_null.clone())],
            &mut single_buf,
            Format::Single,
        ),
        Err(Error::LimitExceeded(_))
    ));

    // 4. Exact combined byte budget (33,660): must fit in 1 single part without overcharging,
    //    and pass `verify` & `decode` under identical options!
    let exact = Options {
        max_bytes: 33_660,
        ..tight
    };
    let mut exact_buf = Vec::new();
    let parts_exact = exact.encode(
        [Ok(c_no_null.clone()), Ok(c_with_null.clone())],
        &mut exact_buf,
        Format::Blocked,
    )?;
    assert_eq!(parts_exact.len(), 1);
    assert_eq!(parts_exact[0].rows, 816);
    exact.verify(Cursor::new(&exact_buf))?;
    let mut dec_exact = Vec::new();
    exact.decode(Cursor::new(&exact_buf), |b| {
        dec_exact.push(b);
        Ok(())
    })?;
    assert_eq!(
        concat_all(&dec_exact),
        concat_all(&[c_no_null, c_with_null])
    );

    Ok(())
}
