//! Integration tests for Arrow tables, `LOBZ` v1 seekable containers, `LOBX`
//! time-range queries, flexible schema roles, and fail-closed corruption handling.

#![cfg(feature = "arrow")]

use arrow_array::{
    BooleanArray, Decimal128Array, Float64Array, Int64Array, RecordBatch, StringArray,
    TimestampMicrosecondArray, TimestampMillisecondArray, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use lobz::{EncodeMode, Error, Format, Options, PartFrames, Result, core::BookEvent};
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
            };
            let mut archive = Vec::new();
            let written_parts =
                write_opts.encode_with_mode([Ok(full.clone())], &mut archive, fmt, mode)?;

            for workers in [1usize, 4] {
                let opts = Options {
                    workers,
                    rows: 1_000,
                    max_bytes: 16 << 20,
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
    }
}

#[test]
fn arrow_int64_uint64_and_decimal128_roundtrip_and_reject_invalid() -> Result<()> {
    let opts = Options {
        workers: 2,
        rows: 100,
        max_bytes: 16 << 20,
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

    // 3. Negative Int64, UInt64 >= 10^18, and Decimal128 scale > 18 are rejected cleanly.
    let neg_batch = RecordBatch::try_new(
        int_batch.schema(),
        vec![
            Arc::new(Int64Array::from(vec![10])),
            Arc::new(BooleanArray::from(vec![true])),
            Arc::new(Int64Array::from(vec![-1])),
            Arc::new(UInt64Array::from(vec![10u64])),
        ],
    )?;
    assert!(matches!(
        opts.encode([Ok(neg_batch)], &mut Vec::new(), Format::Single),
        Err(Error::InvalidInput(_))
    ));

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
