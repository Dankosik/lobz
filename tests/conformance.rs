//! Wire-format conformance tests pinning exact binary fixtures for `LOBC` v1/v2,
//! `LOBP` v1/v2, and `LOBZ` v1 (with `LOBX` seekable footer index), plus
//! fail-closed negative mutation tests across every format layer.
//!
//! To regenerate only the Optimal v2 writer's fixtures intentionally:
//! `UPDATE_GOLDEN=1 cargo test --test conformance` (or `LOBZ_WRITE_FIXTURES=1`)

use lobz::{
    Error, Result,
    core::{
        BookBbo, BookSeedLevel, BookSeedSlice, BookSlice, EncodeMode, Scratch, TicksBookSlice,
        decode_book, decode_book_seed, decode_book_with, decode_events, decode_events_with_bbo,
        decode_meta, decode_ticks, decode_ticks_with, encode_book, encode_book_seeded,
        encode_book_with_mode, encode_ticks, encode_ticks_with_mode,
    },
};
use std::{collections::BTreeMap, fs, path::Path};

#[cfg(feature = "arrow")]
use {
    arrow_array::{
        Array, BinaryArray, BooleanArray, Decimal128Array, Float64Array, Int64Array, RecordBatch,
        StringArray, TimestampMillisecondArray, UInt32Array,
    },
    arrow_schema::{DataType, Field, Schema, TimeUnit},
    lobz::{BookState, CONTAINER_FLAG_SEEDED, Format, Options},
    std::{io::Cursor, sync::Arc},
};

struct FixtureData {
    ts: Vec<i64>,
    cts: Vec<i64>,
    u: Vec<i64>,
    seq: Vec<i64>,
    snap: Vec<bool>,
    is_bid: Vec<bool>,
    price: Vec<f64>,
    qty: Vec<f64>,
}

fn canonical_dataset() -> FixtureData {
    let n = 64usize;
    let mut ts = Vec::with_capacity(n);
    let mut cts = Vec::with_capacity(n);
    let mut u = Vec::with_capacity(n);
    let mut seq = Vec::with_capacity(n);
    let mut snap = Vec::with_capacity(n);
    let mut is_bid = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut qty = Vec::with_capacity(n);

    for i in 0..n {
        let frame = (i / 4) as i64;
        let t = 1_748_736_000_000 + frame * 100;
        let bid = i % 4 < 2;
        let depth = (i % 2) as f64;
        ts.push(t);
        cts.push(t - 5);
        u.push(10_000 + frame);
        seq.push(900_000 + frame * 13);
        snap.push(frame == 0);
        is_bid.push(bid);
        price.push(if bid {
            100.00 - depth * 0.05
        } else {
            100.05 + depth * 0.05
        });
        qty.push(match i % 7 {
            0 => 0.0,
            1 | 3 => 12.5,
            2 => 25.0,
            4 => 37.75,
            5 => 100.0,
            _ => 5.125,
        });
    }

    FixtureData {
        ts,
        cts,
        u,
        seq,
        snap,
        is_bid,
        price,
        qty,
    }
}

fn assert_or_write_fixture(rel: &str, generated: &[u8]) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    if std::env::var_os("LOBZ_WRITE_FIXTURES").is_some()
        || std::env::var_os("UPDATE_GOLDEN").is_some()
    {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&path, generated).unwrap();
    }
    let committed = fs::read(&path)
        .unwrap_or_else(|err| panic!("missing conformance fixture {}: {err}", path.display()));
    assert_eq!(
        generated,
        committed.as_slice(),
        "encoded bytes drifted from committed wire fixture {}",
        path.display()
    );
    committed
}

#[test]
fn golden_lobc_conformance() -> Result<()> {
    let data = canonical_dataset();
    let input = BookSlice {
        ts: &data.ts,
        cts: Some(&data.cts),
        u: Some(&data.u),
        seq: Some(&data.seq),
        is_snapshot: Some(&data.snap),
        is_bid: &data.is_bid,
        price: &data.price,
        qty: &data.qty,
    };
    let encoded = encode_book(&input)?;
    let fixture = assert_or_write_fixture("tests/fixtures/golden_core_v2.lobc", &encoded);
    let legacy = include_bytes!("fixtures/golden_core.lobc");
    // Both frequency layouts must remain readable after the other used the same buffers.
    let mut scratch = Scratch::default();
    assert_eq!(
        encode_book_with_mode(&input, EncodeMode::Fast, &mut scratch)?,
        legacy.as_slice()
    );
    check_core(&data, &fixture, [2, 0x80, 0, 0], &mut scratch)?;
    check_core(&data, legacy, [1, 0, 0, 0], &mut scratch)?;
    check_core(&data, &fixture, [2, 0x80, 0, 0], &mut scratch)
}

#[test]
fn golden_quantity_history_and_decimal_tails() -> Result<()> {
    // Both versions produce the same body on the short canonical input.
    // Use interior prices, repeats, returns, removals and varying lot steps.
    let mut ts = Vec::new();
    let mut prices = Vec::new();
    let mut amounts = Vec::new();
    for frame in 0..192_u64 {
        for depth in 0..8 {
            ts.push(frame as i64);
            prices.push((10_000 - depth) as i64);
            let base = 100_000 + 790 * (frame / 8) + 230 * depth;
            amounts.push(match frame % 8 {
                0 | 1 | 4 => base,
                2 => base + 310,
                3 => base + 920,
                5 => base + 170,
                6 => base + 5_000 + u64::from(depth == 0),
                _ => 0,
            });
        }
    }
    let sides = vec![true; ts.len()];
    let input = TicksBookSlice {
        ts: &ts,
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &sides,
        p_scale: 2,
        q_scale: 3,
        price_ticks: &prices,
        qty_lots: &amounts,
    };
    let mut scratch = Scratch::default();
    let current = assert_or_write_fixture("tests/fixtures/history_v2.lobc", &encode_ticks(&input)?);
    let legacy = include_bytes!("fixtures/history_v1.lobc");
    let fast = encode_ticks_with_mode(&input, EncodeMode::Fast, &mut scratch)?;
    assert_eq!(fast, legacy.as_slice());
    assert_ne!(
        &current[12..current.len() - 4],
        &legacy[12..legacy.len() - 4]
    );
    for block in [current.as_slice(), legacy.as_slice(), current.as_slice()] {
        let out = decode_ticks_with(block, ts.len(), &mut scratch)?;
        assert_eq!(out.ts, ts);
        assert_eq!(out.price_ticks, prices);
        assert_eq!(out.qty_lots, amounts);
    }
    Ok(())
}

fn check_core(
    data: &FixtureData,
    fixture: &[u8],
    header: [u8; 4],
    scratch: &mut Scratch,
) -> Result<()> {
    assert_eq!(fixture[4..8], header);
    let decoded = decode_book_with(fixture, 128, scratch)?;
    assert_eq!(decoded.ts, data.ts);
    assert_eq!(decoded.cts, data.cts);
    assert_eq!(decoded.u, data.u);
    assert_eq!(decoded.seq, data.seq);
    assert_eq!(decoded.is_snapshot, data.snap);
    assert_eq!(decoded.is_bid, data.is_bid);
    for (a, b) in decoded.price.iter().zip(&data.price) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (a, b) in decoded.qty.iter().zip(&data.qty) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let mut ev_count = 0usize;
    let hdr = decode_events(fixture, 128, |ev| {
        assert_eq!(ev.ts, data.ts[ev_count]);
        assert_eq!(ev.cts, data.cts[ev_count]);
        assert_eq!(ev.u, data.u[ev_count]);
        assert_eq!(ev.seq, data.seq[ev_count]);
        assert_eq!(ev.is_snapshot, data.snap[ev_count]);
        assert_eq!(ev.is_bid, data.is_bid[ev_count]);
        assert_eq!(ev.price_f64().to_bits(), data.price[ev_count].to_bits());
        assert_eq!(ev.qty_f64().to_bits(), data.qty[ev_count].to_bits());
        ev_count += 1;
        Ok(())
    })?;
    assert_eq!(ev_count, data.ts.len());
    let meta = decode_meta(fixture, 128)?;
    assert_eq!(meta.header(), hdr);
    assert_eq!(meta.frames.len(), 16);
    Ok(())
}

#[cfg(feature = "arrow")]
#[test]
fn golden_arrow_conformance() -> Result<()> {
    let data = canonical_dataset();
    let schema = Arc::new(Schema::new(vec![
        Field::new("exchange", DataType::Utf8, false),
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
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec!["bybit"; data.ts.len()])),
            Arc::new(TimestampMillisecondArray::from(data.ts.clone()).with_timezone("UTC")),
            Arc::new(TimestampMillisecondArray::from(data.cts.clone()).with_timezone("UTC")),
            Arc::new(Int64Array::from(data.u.clone())),
            Arc::new(Int64Array::from(data.seq.clone())),
            Arc::new(BooleanArray::from(data.snap.clone())),
            Arc::new(StringArray::from_iter_values(
                data.is_bid.iter().map(|&b| if b { "bid" } else { "ask" }),
            )),
            Arc::new(Float64Array::from(data.price.clone())),
            Arc::new(Float64Array::from(data.qty.clone())),
        ],
    )?;

    let mut single_bytes = Vec::new();
    Options::default().encode([Ok(batch.clone())], &mut single_bytes, Format::Single)?;
    let single_fixture =
        assert_or_write_fixture("tests/fixtures/golden_single_v2.lobp", &single_bytes);

    let opts = Options {
        workers: 1,
        rows: 32,
        max_bytes: 1 << 20,
        ..Options::default()
    };
    let mut blocked_bytes = Vec::new();
    opts.encode([Ok(batch.clone())], &mut blocked_bytes, Format::Blocked)?;
    let blocked_fixture =
        assert_or_write_fixture("tests/fixtures/golden_blocked_v2.lobz", &blocked_bytes);
    check_arrow(
        &data,
        &batch,
        opts,
        &single_fixture,
        &blocked_fixture,
        [2, 0x80, 0, 0],
    )?;
    check_arrow(
        &data,
        &batch,
        opts,
        include_bytes!("fixtures/golden_single.lobp"),
        include_bytes!("fixtures/golden_blocked.lobz"),
        [1, 0, 0, 0],
    )?;

    // Both previous writers produced the same bytes on this short input.
    single_bytes.clear();
    blocked_bytes.clear();
    Options::default().encode_with_mode(
        [Ok(batch.clone())],
        &mut single_bytes,
        Format::Single,
        EncodeMode::Fast,
    )?;
    opts.encode_with_mode(
        [Ok(batch.clone())],
        &mut blocked_bytes,
        Format::Blocked,
        EncodeMode::Fast,
    )?;
    assert_eq!(
        single_bytes,
        include_bytes!("fixtures/golden_single.lobp").as_slice()
    );
    assert_eq!(
        blocked_bytes,
        include_bytes!("fixtures/golden_blocked.lobz").as_slice()
    );
    check_arrow(
        &data,
        &batch,
        opts,
        &single_bytes,
        &blocked_bytes,
        [1, 0, 0, 0],
    )
}

#[cfg(feature = "arrow")]
fn check_arrow(
    data: &FixtureData,
    batch: &RecordBatch,
    opts: Options,
    single_fixture: &[u8],
    blocked_fixture: &[u8],
    part_header: [u8; 4],
) -> Result<()> {
    let single = Options::default();
    assert_eq!(single_fixture[4..8], part_header);
    let info_s = single.verify(Cursor::new(single_fixture))?;
    assert_eq!(info_s.format, Format::Single);
    assert_eq!(info_s.version, part_header[0]);
    assert_eq!(single.inspect(Cursor::new(single_fixture))?, info_s);
    assert_eq!(info_s.total_rows, 64);
    let mut single_out = Vec::new();
    single.decode(Cursor::new(single_fixture), |b| {
        single_out.push(b);
        Ok(())
    })?;
    assert_eq!(single_out.as_slice(), std::slice::from_ref(batch));

    let info_b = opts.verify(Cursor::new(blocked_fixture))?;
    assert_eq!(info_b.format, Format::Blocked);
    assert_eq!(info_b.version, 1);
    assert_eq!(opts.inspect(Cursor::new(blocked_fixture))?, info_b);
    assert_eq!(info_b.parts.len(), 2);
    assert_eq!(info_b.total_rows, 64);
    for part in &info_b.parts {
        let start = part.offset as usize + 4;
        assert_eq!(blocked_fixture[start..start + 4], part_header);
    }

    let mut blocked_out = Vec::new();
    opts.decode(Cursor::new(blocked_fixture), |b| {
        blocked_out.push(b);
        Ok(())
    })?;
    let combined = arrow_select::concat::concat_batches(batch.schema_ref(), &blocked_out)?;
    assert_eq!(&combined, batch);

    // Verify indexed range read against second part only.
    let mut ranged = Vec::new();
    opts.decode_range(
        Cursor::new(blocked_fixture),
        Some(1_748_736_000_800),
        Some(1_748_736_001_500),
        |b| {
            ranged.push(b);
            Ok(())
        },
    )?;
    assert_eq!(ranged.len(), 1);
    assert_eq!(ranged[0], batch.slice(32, 32));

    // Verify decode_events and decode_meta against golden LOBP and LOBZ fixtures.
    for (fixture, read_opts) in [(single_fixture, single), (blocked_fixture, opts)] {
        let mut ev_i = 0usize;
        read_opts.decode_events(Cursor::new(fixture), |ev| {
            assert_eq!(ev.ts, data.ts[ev_i]);
            assert_eq!(ev.price_f64().to_bits(), data.price[ev_i].to_bits());
            assert_eq!(ev.qty_f64().to_bits(), data.qty[ev_i].to_bits());
            ev_i += 1;
            Ok(())
        })?;
        assert_eq!(ev_i, data.ts.len());

        let mut total_frames = 0usize;
        read_opts.decode_meta(Cursor::new(fixture), |pf| {
            total_frames += pf.frames.len();
            Ok(())
        })?;
        assert_eq!(total_frames, 16);
    }
    // Retagging the version alone or toggling the extended contexts bit is invalid.
    // Bit 0 is multi-book; bit 1 is side columns (invalid here: no side or nullable core cols);
    // bit 2 remains reserved.
    let [version, flags, ..] = part_header;
    let other_version = if version == 1 { 2 } else { 1 };
    for (offset, value) in [
        (4, 0),
        (4, 3),
        (4, other_version),
        (5, flags ^ 0x80),
        (5, flags | 2),
        (5, flags | 4),
        (6, 1),
        (7, 1),
    ] {
        let mut bytes = single_fixture.to_vec();
        bytes[offset] = value;
        let end = bytes.len() - 4;
        let crc = crc32fast::hash(&bytes[..end]);
        bytes[end..].copy_from_slice(&crc.to_le_bytes());
        assert!(single.inspect(Cursor::new(&bytes)).is_err());
        assert!(single.verify(Cursor::new(&bytes)).is_err());
        assert!(single.decode(Cursor::new(&bytes), |_| Ok(())).is_err());
    }
    Ok(())
}

fn recompute_crc32(buf: &mut [u8]) {
    let split = buf.len() - 4;
    let crc = crc32fast::hash(&buf[..split]);
    buf[split..].copy_from_slice(&crc.to_le_bytes());
}

fn read_u32_le(src: &[u8], pos: &mut usize) -> u32 {
    let v = u32::from_le_bytes(src[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    v
}

#[test]
fn golden_snapshot_diff_lobc_v1_conformance() -> Result<()> {
    // 16 periodic Top-10 snapshots (320 rows) exercising BODY_FLAG_SNAPSHOT_DIFF:
    // bids strictly descending, asks strictly ascending, all qty > 0, sparse per-frame
    // level changes + a mid-stream top-of-book shift exercising tail truncation.
    let n_frames = 16usize;
    let depth = 10usize;
    let n = n_frames * depth * 2;
    let mut ts = Vec::with_capacity(n);
    let mut cts = Vec::with_capacity(n);
    let mut u = Vec::with_capacity(n);
    let mut seq = Vec::with_capacity(n);
    let mut snap = Vec::with_capacity(n);
    let mut is_bid = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut qty = Vec::with_capacity(n);

    for f in 0..n_frames {
        let t = 1_750_000_000_000 + (f as i64) * 250;
        let shift_ticks = if f >= 8 { 5i64 } else { 0 };
        for lvl in 0..depth {
            ts.push(t);
            cts.push(t + 4);
            u.push(50_000 + f as i64);
            seq.push(700_000 + (f as i64) * 20);
            snap.push(true);
            is_bid.push(true);
            price.push((10_000 + shift_ticks - (lvl as i64) * 5) as f64 / 100.0);
            let q = if lvl == (f % 3) {
                (15 + f) as f64 * 0.5
            } else {
                (10 + lvl) as f64 * 0.25
            };
            qty.push(q);
        }
        for lvl in 0..depth {
            ts.push(t);
            cts.push(t + 4);
            u.push(50_000 + f as i64);
            seq.push(700_000 + (f as i64) * 20);
            snap.push(true);
            is_bid.push(false);
            price.push((10_005 + shift_ticks + (lvl as i64) * 5) as f64 / 100.0);
            let q = if lvl == (f % 2) {
                (20 + f) as f64 * 0.5
            } else {
                (12 + lvl) as f64 * 0.25
            };
            qty.push(q);
        }
    }

    let input = BookSlice {
        ts: &ts,
        cts: Some(&cts),
        u: Some(&u),
        seq: Some(&seq),
        is_snapshot: Some(&snap),
        is_bid: &is_bid,
        price: &price,
        qty: &qty,
    };
    let encoded = encode_book(&input)?;
    let fixture = assert_or_write_fixture("tests/fixtures/golden_snapshot_diff.lobc", &encoded);

    // Pin Optimal v2 header + BODY_FLAG_SNAPSHOT_DIFF (bit 0) active on the wire.
    assert_eq!(fixture[4..8], [2, 0x80, 0, 0]);
    assert_eq!(fixture[12], 0x01);

    // Cross-verify Fast v1 encoding of the exact same snapshot-diff stream.
    let fast_encoded = encode_book_with_mode(&input, EncodeMode::Fast, &mut Scratch::default())?;
    assert_eq!(fast_encoded[4..8], [1, 0, 0, 0]);
    assert_eq!(fast_encoded[12], 0x01);

    for block in [fixture.as_slice(), fast_encoded.as_slice()] {
        let decoded = decode_book(block, n)?;
        assert_eq!(decoded.ts, ts);
        assert_eq!(decoded.cts, cts);
        assert_eq!(decoded.u, u);
        assert_eq!(decoded.seq, seq);
        assert_eq!(decoded.is_snapshot, snap);
        assert_eq!(decoded.is_bid, is_bid);
        for (a, b) in decoded.price.iter().zip(&price) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in decoded.qty.iter().zip(&qty) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    // Independently verify decode_events_with_bbo: every emitted event matches exact input
    // and every completed snapshot frame's end-of-frame BBO matches the frame's top-of-book.
    let mut ev_idx = 0usize;
    let mut bbos = Vec::with_capacity(n);
    let mut scratch = Scratch::default();
    let hdr = decode_events_with_bbo(&fixture, n, &mut scratch, |ev, bbo| {
        assert_eq!(ev.ts, ts[ev_idx]);
        assert_eq!(ev.cts, cts[ev_idx]);
        assert_eq!(ev.u, u[ev_idx]);
        assert_eq!(ev.seq, seq[ev_idx]);
        assert_eq!(ev.is_snapshot, snap[ev_idx]);
        assert_eq!(ev.is_bid, is_bid[ev_idx]);
        assert_eq!(ev.price_f64().to_bits(), price[ev_idx].to_bits());
        assert_eq!(ev.qty_f64().to_bits(), qty[ev_idx].to_bits());
        bbos.push(bbo);
        ev_idx += 1;
        Ok(())
    })?;
    assert_eq!(ev_idx, n);

    let meta = decode_meta(&fixture, n)?;
    assert_eq!(meta.header(), hdr);
    assert_eq!(meta.rows, n);
    assert_eq!(meta.frames.len(), n_frames);
    assert!(!meta.has_seed);
    assert!(!meta.has_price_table);

    let mut offset = 0usize;
    for (f, frame) in meta.frames.iter().enumerate() {
        let count = frame.bids as usize + frame.asks as usize;
        let end_bbo = bbos[offset + count - 1];
        let shift_ticks = if f >= 8 { 5i64 } else { 0 };
        assert_eq!(
            end_bbo,
            BookBbo {
                best_bid_ticks: Some(10_000 + shift_ticks),
                best_ask_ticks: Some(10_005 + shift_ticks),
            }
        );
        offset += count;
    }
    assert_eq!(offset, n);
    Ok(())
}

#[test]
fn golden_wide_signed_lobc_v1_conformance() -> Result<()> {
    // Negative calendar-spread prices + wide outlier span (> 2^20 ticks) exercising
    // BODY_FLAG_PRICE_TABLE and signed i64 ticks (exact in both TicksBookSlice and BookSlice).
    let n_frames = 8usize;
    let p_scale = 2u8;
    let q_scale = 3u8;
    let mut ts = Vec::with_capacity(n_frames * 4);
    let mut cts = Vec::with_capacity(n_frames * 4);
    let mut u = Vec::with_capacity(n_frames * 4);
    let mut seq = Vec::with_capacity(n_frames * 4);
    let mut snap = Vec::with_capacity(n_frames * 4);
    let mut is_bid = Vec::with_capacity(n_frames * 4);
    let mut price_ticks = Vec::with_capacity(n_frames * 4);
    let mut qty_lots = Vec::with_capacity(n_frames * 4);

    // Distinct ticks span from -1_250 (-12.50) to +5_000_005 (+50,000.05) -> span > 2^20.
    let bid_grid = [-1_250i64, -1_225, -5, 0];
    let ask_grid = [-5i64, 0, 5, 2_500_000, 5_000_005];
    for f in 0..n_frames {
        let t = 1_751_000_000_000 + (f as i64) * 100;
        let b0 = bid_grid[f % 2];
        let b1 = bid_grid[2 + (f % 2)];
        let a0 = ask_grid[f % 3];
        let a1 = ask_grid[3 + (f % 2)];
        let frame_rows = [
            (
                true,
                b0,
                if f == 5 {
                    0u64
                } else {
                    1_000 + (f as u64) * 125
                },
            ),
            (true, b1, if f == 3 { 0u64 } else { 250 + (f as u64) * 125 }),
            (false, a0, 500 + (f as u64) * 250),
            (
                false,
                a1,
                if f == 6 {
                    0u64
                } else {
                    2_500 + (f as u64) * 125
                },
            ),
        ];
        for (bid, p, q) in frame_rows {
            ts.push(t);
            cts.push(t + 2);
            u.push(1_000 + f as i64);
            seq.push(4_000 + (f as i64) * 7);
            snap.push(f == 0);
            is_bid.push(bid);
            price_ticks.push(p);
            qty_lots.push(q);
        }
    }
    let price_f64: Vec<f64> = price_ticks.iter().map(|&p| p as f64 / 100.0).collect();
    let qty_f64: Vec<f64> = qty_lots.iter().map(|&q| q as f64 / 1000.0).collect();

    let ticks_input = TicksBookSlice {
        ts: &ts,
        cts: Some(&cts),
        u: Some(&u),
        seq: Some(&seq),
        is_snapshot: Some(&snap),
        is_bid: &is_bid,
        p_scale,
        q_scale,
        price_ticks: &price_ticks,
        qty_lots: &qty_lots,
    };
    let encoded_ticks = encode_ticks(&ticks_input)?;
    let encoded_f64 = encode_book(&BookSlice {
        ts: &ts,
        cts: Some(&cts),
        u: Some(&u),
        seq: Some(&seq),
        is_snapshot: Some(&snap),
        is_bid: &is_bid,
        price: &price_f64,
        qty: &qty_f64,
    })?;
    assert_eq!(
        encoded_ticks, encoded_f64,
        "TicksBookSlice and BookSlice must emit identical wire bytes for matching scales"
    );

    let fixture = assert_or_write_fixture("tests/fixtures/golden_wide_signed.lobc", &encoded_ticks);

    // Pin Optimal v2 header + BODY_FLAG_PRICE_TABLE (bit 2) active on the wire.
    assert_eq!(fixture[4..8], [2, 0x80, 0, 0]);
    assert_eq!(fixture[12] & 0x04, 0x04);

    // Cross-verify Fast v1 encoding of the exact same signed wide-span book.
    let fast_ticks =
        encode_ticks_with_mode(&ticks_input, EncodeMode::Fast, &mut Scratch::default())?;
    assert_eq!(fast_ticks[4..8], [1, 0, 0, 0]);
    assert_eq!(fast_ticks[12] & 0x04, 0x04);

    for block in [fixture.as_slice(), fast_ticks.as_slice()] {
        let ticks = decode_ticks(block, ts.len())?;
        assert_eq!(ticks.ts, ts);
        assert_eq!(ticks.cts, cts);
        assert_eq!(ticks.u, u);
        assert_eq!(ticks.seq, seq);
        assert_eq!(ticks.is_snapshot, snap);
        assert_eq!(ticks.is_bid, is_bid);
        assert_eq!(ticks.p_scale, p_scale);
        assert_eq!(ticks.q_scale, q_scale);
        assert_eq!(ticks.price_ticks, price_ticks);
        assert_eq!(ticks.qty_lots, qty_lots);
    }

    let book = decode_book(&fixture, ts.len())?;
    for (a, b) in book.price.iter().zip(&price_f64) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (a, b) in book.qty.iter().zip(&qty_f64) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let mut ref_bids: BTreeMap<i64, u64> = BTreeMap::new();
    let mut ref_asks: BTreeMap<i64, u64> = BTreeMap::new();
    let mut prev_frame: Option<(i64, i64, i64, i64, bool)> = None;
    let mut saw_negative_bid = false;
    let mut saw_negative_ask = false;
    let mut ev_idx = 0usize;
    let mut scratch = Scratch::default();
    let hdr = decode_events_with_bbo(&fixture, ts.len(), &mut scratch, |ev, bbo| {
        assert_eq!(ev.price_ticks, price_ticks[ev_idx]);
        assert_eq!(ev.qty_lots, qty_lots[ev_idx]);
        let key = (ev.ts, ev.cts, ev.u, ev.seq, ev.is_snapshot);
        if ev.is_snapshot && prev_frame != Some(key) {
            ref_bids.clear();
            ref_asks.clear();
        }
        prev_frame = Some(key);
        let side = if ev.is_bid {
            &mut ref_bids
        } else {
            &mut ref_asks
        };
        if ev.qty_lots == 0 {
            side.remove(&ev.price_ticks);
        } else {
            side.insert(ev.price_ticks, ev.qty_lots);
        }
        let expected_bbo = BookBbo {
            best_bid_ticks: ref_bids.keys().next_back().copied(),
            best_ask_ticks: ref_asks.keys().next().copied(),
        };
        assert_eq!(bbo, expected_bbo);
        if bbo.best_bid_ticks.is_some_and(|p| p < 0) {
            saw_negative_bid = true;
        }
        if bbo.best_ask_ticks.is_some_and(|p| p < 0) {
            saw_negative_ask = true;
        }
        ev_idx += 1;
        Ok(())
    })?;
    assert_eq!(ev_idx, ts.len());
    assert!(saw_negative_bid && saw_negative_ask);

    let meta = decode_meta(&fixture, ts.len())?;
    assert_eq!(meta.header(), hdr);
    assert!(meta.has_price_table);
    assert_eq!(meta.price_lo, -1_250);
    assert_eq!(meta.price_step, 1);
    assert_eq!(meta.frames.len(), n_frames);
    Ok(())
}

#[cfg(feature = "arrow")]
#[test]
fn golden_seeded_lobz_v1_conformance() -> Result<()> {
    // 3 parts x 32 rows = 96 rows with Options::with_seed(true):
    // Frame 0 (snapshot, 8 rows) establishes deep resting levels; Part 2 cancels top
    // levels so mid-file BBO depends on Part 0's resting book carried via BODY_FLAG_BOOK_SEED.
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
            false,
        ),
        Field::new("u", DataType::Int64, false),
        Field::new("is_snapshot", DataType::Boolean, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));
    let mut ts = Vec::with_capacity(96);
    let mut u = Vec::with_capacity(96);
    let mut snap = Vec::with_capacity(96);
    let mut side = Vec::with_capacity(96);
    let mut price = Vec::with_capacity(96);
    let mut qty = Vec::with_capacity(96);

    // Frame 0: 4 bids + 4 asks snapshot at t = 1_752_000_000_000.
    let base_ts = 1_752_000_000_000i64;
    for (sd, p, q) in [
        ("bid", 100.00, 10.0),
        ("bid", 99.50, 20.0),
        ("bid", 99.00, 30.0),
        ("bid", 98.50, 40.0),
        ("ask", 100.50, 12.0),
        ("ask", 101.00, 22.0),
        ("ask", 101.50, 32.0),
        ("ask", 102.00, 42.0),
    ] {
        ts.push(base_ts);
        u.push(1);
        snap.push(true);
        side.push(sd);
        price.push(p);
        qty.push(q);
    }

    // 22 delta frames x 4 rows = 88 rows (total = 96 rows -> 3 parts of 32 rows).
    for f in 1..=22usize {
        let t = base_ts + (f as i64) * 100;
        let top_bid_qty = if f == 16 {
            0.0 // Part 2 cancels 100.00 -> reveals 99.50 from Part 0!
        } else {
            10.0 + (f % 5) as f64
        };
        let top_ask_qty = if f == 17 {
            0.0 // Part 2 cancels 100.50 -> reveals 101.00 from Part 0!
        } else {
            12.0 + (f % 4) as f64
        };
        let rows = [
            ("bid", 100.00, top_bid_qty),
            ("bid", 99.50, 20.0 + (f % 3) as f64),
            ("ask", 100.50, top_ask_qty),
            ("ask", 101.00, 22.0 + (f % 3) as f64),
        ];
        for (sd, p, q) in rows {
            ts.push(t);
            u.push(1 + f as i64);
            snap.push(false);
            side.push(sd);
            price.push(p);
            qty.push(q);
        }
    }

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(TimestampMillisecondArray::from(ts).with_timezone("UTC")),
            Arc::new(Int64Array::from(u)),
            Arc::new(BooleanArray::from(snap)),
            Arc::new(StringArray::from(side)),
            Arc::new(Float64Array::from(price)),
            Arc::new(Float64Array::from(qty)),
        ],
    )?;

    let opts = Options {
        workers: 1,
        rows: 32,
        max_bytes: 1 << 20,
        seed: true,
    }
    .with_seed(true);
    let mut encoded = Vec::new();
    opts.encode([Ok(batch.clone())], &mut encoded, Format::Blocked)?;
    let fixture = assert_or_write_fixture("tests/fixtures/golden_seeded.lobz", &encoded);

    assert_eq!(fixture[4..8], [1, CONTAINER_FLAG_SEEDED, 0, 0]);
    let info = opts.inspect(Cursor::new(&fixture))?;
    assert!(info.seeded);
    assert_eq!(info.format, Format::Blocked);
    assert_eq!(info.version, 1);
    assert_eq!(info.parts.len(), 3);
    assert_eq!(info.total_rows, 96);
    for p in &info.parts {
        assert_eq!(
            &fixture[p.offset as usize + 4..p.offset as usize + 8],
            &[2, 0x80, 0, 0]
        );
    }

    // Cross-verify Fast v1 seeded container produces identical seed & mid-file BBO.
    let mut fast_encoded = Vec::new();
    opts.encode_with_mode(
        [Ok(batch.clone())],
        &mut fast_encoded,
        Format::Blocked,
        EncodeMode::Fast,
    )?;
    assert_eq!(fast_encoded[4..8], [1, CONTAINER_FLAG_SEEDED, 0, 0]);
    let fast_info = opts.verify(Cursor::new(&fast_encoded))?;
    assert!(fast_info.seeded);
    for p in &fast_info.parts {
        assert_eq!(
            &fast_encoded[p.offset as usize + 4..p.offset as usize + 8],
            &[1, 0, 0, 0]
        );
    }

    let verified = opts.verify(Cursor::new(&fixture))?;
    assert_eq!(verified, info);

    let mut decoded = Vec::new();
    opts.decode(Cursor::new(&fixture), |b| {
        decoded.push(b);
        Ok(())
    })?;
    let combined = arrow_select::concat::concat_batches(batch.schema_ref(), &decoded)?;
    assert_eq!(combined, batch);

    // Part 0 has no seed; Part 1 and Part 2 carry BODY_FLAG_BOOK_SEED.
    assert!(
        opts.decode_seed_filtered(Cursor::new(&fixture), Some(info.parts[0].min_ts), None)?
            .is_none()
    );
    for part_idx in [1usize, 2] {
        let seed_part = opts
            .decode_seed_filtered(
                Cursor::new(&fixture),
                Some(info.parts[part_idx].min_ts),
                None,
            )?
            .expect("Parts 1 and 2 must carry embedded resting seeds");
        assert_eq!(seed_part.part, info.parts[part_idx]);
        assert_eq!(seed_part.seeds.len(), 1);
        assert_eq!(seed_part.seeds[0].seed.bids.len(), 4);
        assert_eq!(seed_part.seeds[0].seed.asks.len(), 4);
    }

    // Build full-prefix reference BBO from Part 0 through Part 2.
    let mid_ts = info.parts[2].min_ts;
    let mut truth = BookState::new();
    let mut expected_bbo = Vec::new();
    opts.decode_events(Cursor::new(&fixture), |ev| {
        truth.apply(ev);
        if ev.ts >= mid_ts {
            expected_bbo.push((
                ev,
                truth.best_bid().map(|(p, _)| p),
                truth.best_ask().map(|(p, _)| p),
            ));
        }
        Ok(())
    })?;
    assert_ne!(expected_bbo.len(), 0);

    // Exact mid-file BBO seek starting directly at Part 2 must match full-prefix BBO identically
    // on both Optimal v2 and Fast v1 seeded archives!
    for archive in [fixture.as_slice(), fast_encoded.as_slice()] {
        let mut got_bbo = Vec::new();
        opts.decode_events_with_bbo_filtered(
            Cursor::new(archive),
            Some(mid_ts),
            None,
            None,
            |ev, bbo| {
                got_bbo.push((
                    ev,
                    bbo.best_bid_f64(ev.p_scale),
                    bbo.best_ask_f64(ev.p_scale),
                ));
                Ok(())
            },
        )?;
        assert_eq!(got_bbo, expected_bbo);
        // Confirm the cancelled top bid/ask genuinely fell back to Part 0's resting 99.50 / 101.00!
        assert!(got_bbo.iter().any(|(_, bb, _)| *bb == Some(99.50)));
        assert!(got_bbo.iter().any(|(_, _, ba)| *ba == Some(101.00)));
    }
    Ok(())
}

#[cfg(feature = "arrow")]
#[test]
fn golden_multi_side_lobz_v1_conformance() -> Result<()> {
    // 2 parts x 24 rows = 48 rows exercising PART_FLAG_MULTI_BOOK | PART_FLAG_SIDE_COLUMNS
    // + LOBX_EXT_SYMBOLS + nullable optional core (`cts`) + typed & nullable side columns
    // (`orders`, `flags`, `mark` with `-0.0`, `fee` Decimal128(18, 6), `tag` Utf8 nullable, `raw` Binary).
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
            false,
        ),
        Field::new(
            "cts",
            DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
            true,
        ),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("is_snapshot", DataType::Boolean, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
        Field::new("orders", DataType::Int64, true),
        Field::new("flags", DataType::UInt32, false),
        Field::new("mark", DataType::Float64, true),
        Field::new("fee", DataType::Decimal128(18, 6), true),
        Field::new("tag", DataType::Utf8, true),
        Field::new("raw", DataType::Binary, true),
    ]));

    let n = 48usize;
    let mut ts = Vec::with_capacity(n);
    let mut cts: Vec<Option<i64>> = Vec::with_capacity(n);
    let mut symbol = Vec::with_capacity(n);
    let mut snap = Vec::with_capacity(n);
    let mut side = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut qty = Vec::with_capacity(n);
    let mut orders: Vec<Option<i64>> = Vec::with_capacity(n);
    let mut flags = Vec::with_capacity(n);
    let mut mark: Vec<Option<f64>> = Vec::with_capacity(n);
    let mut fee: Vec<Option<i128>> = Vec::with_capacity(n);
    let mut tag: Vec<Option<&str>> = Vec::with_capacity(n);
    let mut raw: Vec<Option<&[u8]>> = Vec::with_capacity(n);

    // Part 0 (rows 0..24): BTCUSDT + ETHUSDT. Part 1 (rows 24..48): ETHUSDT + SOLUSDT.
    let base_ts = 1_753_000_000_000i64;
    for i in 0..n {
        let frame = i / 2;
        let t = base_ts + (frame as i64) * 50;
        let sym = if i < 24 {
            if frame % 2 == 0 { "BTCUSDT" } else { "ETHUSDT" }
        } else if frame % 2 == 0 {
            "ETHUSDT"
        } else {
            "SOLUSDT"
        };
        let is_bid = i % 2 == 0;
        let (base_p, step) = match sym {
            "BTCUSDT" => (95_000.0, 0.5),
            "ETHUSDT" => (3_200.0, 0.25),
            _ => (180.0, 0.05),
        };
        ts.push(t);
        // Include nulls in `cts` in both parts so core_null_mask bit 0 is set in every part.
        cts.push(if i % 5 == 0 { None } else { Some(t + 3) });
        symbol.push(sym);
        snap.push(frame < 2 || frame == 13);
        side.push(if is_bid { "bid" } else { "ask" });
        price.push(if is_bid {
            base_p - ((frame % 3) as f64) * step
        } else {
            base_p + step + ((frame % 3) as f64) * step
        });
        qty.push(if i % 9 == 4 {
            0.0
        } else {
            1.25 + (i % 5) as f64 * 0.5
        });
        orders.push(if i % 7 == 0 {
            None
        } else {
            Some(1 + (i % 11) as i64)
        });
        flags.push((i as u32 % 4) * 0x10 + u32::from(is_bid));
        mark.push(match i % 6 {
            0 => Some(-0.0f64),
            1 => None,
            2 => Some(0.0f64),
            _ => Some(base_p + 0.125),
        });
        fee.push(match i % 5 {
            0 => None,
            1 => Some(-250_000),
            _ => Some(125_000 * (1 + (i % 4) as i128)),
        });
        tag.push(match i % 4 {
            0 => Some("maker"),
            1 => Some("taker"),
            2 => None,
            _ => Some("liq"),
        });
        raw.push(match i % 4 {
            0 => Some(&[0x00, 0xFF, 0x10][..]),
            1 => Some(&[0xDE, 0xAD][..]),
            2 => None,
            _ => Some(&[][..]),
        });
    }

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(TimestampMillisecondArray::from(ts).with_timezone("UTC")),
            Arc::new(TimestampMillisecondArray::from(cts).with_timezone("UTC")),
            Arc::new(StringArray::from(symbol)),
            Arc::new(BooleanArray::from(snap)),
            Arc::new(StringArray::from(side)),
            Arc::new(Float64Array::from(price)),
            Arc::new(Float64Array::from(qty)),
            Arc::new(Int64Array::from(orders)),
            Arc::new(UInt32Array::from(flags)),
            Arc::new(Float64Array::from(mark)),
            Arc::new(Decimal128Array::from(fee).with_precision_and_scale(18, 6)?),
            Arc::new(StringArray::from(tag)),
            Arc::new(BinaryArray::from(raw)),
        ],
    )?;

    let opts = Options {
        workers: 1,
        rows: 24,
        max_bytes: 1 << 20,
        seed: false,
    };
    let mut encoded = Vec::new();
    opts.encode([Ok(batch.clone())], &mut encoded, Format::Blocked)?;
    let fixture = assert_or_write_fixture("tests/fixtures/golden_multi_side.lobz", &encoded);

    let info = opts.inspect(Cursor::new(&fixture))?;
    assert_eq!(info.format, Format::Blocked);
    assert_eq!(info.parts.len(), 2);
    assert_eq!(info.total_rows, n as u64);
    assert_eq!(info.symbols, vec!["BTCUSDT", "ETHUSDT", "SOLUSDT"]);
    assert!(!info.seeded);
    // Pin that both LOBP v2 parts carry EXTENDED_CONTEXTS | PART_FLAG_MULTI_BOOK | PART_FLAG_SIDE_COLUMNS (0x83).
    for p in &info.parts {
        assert_eq!(
            &fixture[p.offset as usize + 4..p.offset as usize + 8],
            &[2, 0x83, 0, 0]
        );
    }

    // Cross-verify Fast v1 multi-book + side-column roundtrip (`[1, 0x03, 0, 0]`).
    let mut fast_multi = Vec::new();
    opts.encode_with_mode(
        [Ok(batch.clone())],
        &mut fast_multi,
        Format::Blocked,
        EncodeMode::Fast,
    )?;
    let fast_info = opts.verify(Cursor::new(&fast_multi))?;
    for p in &fast_info.parts {
        assert_eq!(
            &fast_multi[p.offset as usize + 4..p.offset as usize + 8],
            &[1, 0x03, 0, 0]
        );
    }
    let mut fast_out = Vec::new();
    opts.decode(Cursor::new(&fast_multi), |b| {
        fast_out.push(b);
        Ok(())
    })?;
    assert_eq!(
        arrow_select::concat::concat_batches(batch.schema_ref(), &fast_out)?,
        batch
    );

    let verified = opts.verify(Cursor::new(&fixture))?;
    assert_eq!(verified, info);

    let mut full_out = Vec::new();
    opts.decode(Cursor::new(&fixture), |b| {
        full_out.push(b);
        Ok(())
    })?;
    let combined = arrow_select::concat::concat_batches(batch.schema_ref(), &full_out)?;
    assert_eq!(combined, batch);
    // Explicitly check bit-exact `-0.0` preservation in side Float64 column `mark`.
    let mark_got = combined
        .column_by_name("mark")
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(mark_got.value(0).to_bits(), (-0.0f64).to_bits());
    assert_eq!(mark_got.value(2).to_bits(), (0.0f64).to_bits());
    assert!(mark_got.is_null(1));

    // Verify decode_filtered by symbol AND by symbol + time range.
    let ts_col = batch
        .column_by_name("ts")
        .unwrap()
        .as_any()
        .downcast_ref::<TimestampMillisecondArray>()
        .unwrap();
    let sym_col = batch
        .column_by_name("symbol")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    for (target, lo, hi) in [
        ("BTCUSDT", None, None),
        ("SOLUSDT", None, None),
        ("ETHUSDT", Some(base_ts + 200), Some(base_ts + 900)),
        ("MISSING", None, None),
    ] {
        let mut filtered = Vec::new();
        opts.decode_filtered(Cursor::new(&fixture), lo, hi, Some(target), |b| {
            filtered.push(b);
            Ok(())
        })?;
        let mask = BooleanArray::from_iter((0..n).map(|r| {
            let t = ts_col.value(r);
            Some(
                sym_col.value(r) == target
                    && lo.is_none_or(|l| t >= l)
                    && hi.is_none_or(|h| t <= h),
            )
        }));
        let expected = arrow_select::filter::filter_record_batch(&batch, &mask)?;
        if expected.num_rows() == 0 {
            assert_eq!(filtered.len(), 0);
        } else {
            let got = arrow_select::concat::concat_batches(batch.schema_ref(), &filtered)?;
            assert_eq!(got, expected);
        }
    }

    // Verify salvage on a truncated copy cut mid-Part 1 recovers Part 0 cleanly!
    let cut = (info.parts[1].offset + u64::from(info.parts[1].len) / 2) as usize;
    let mut salvaged = Vec::new();
    let report = opts.salvage(Cursor::new(&fixture[..cut]), &mut salvaged)?;
    assert!(!report.was_intact);
    assert_eq!(report.recovered_parts, 1);
    assert_eq!(report.recovered_rows, 24);
    assert_eq!(report.symbols, vec!["BTCUSDT", "ETHUSDT"]);
    let salv_info = opts.verify(Cursor::new(&salvaged))?;
    assert_eq!(salv_info.total_rows, 24);
    assert_eq!(salv_info.symbols, vec!["BTCUSDT", "ETHUSDT"]);
    let mut salv_out = Vec::new();
    opts.decode(Cursor::new(&salvaged), |b| {
        salv_out.push(b);
        Ok(())
    })?;
    assert_eq!(salv_out, vec![batch.slice(0, 24)]);
    Ok(())
}

/// Parses a plain `LOBC` block (no ptable/diff/seed) and returns `(pos_price_ans_len, pos_cmd_ans_len, pos_arg_ans_len)`.
fn locate_plain_lobc_ans_sections(lobc: &[u8]) -> (usize, usize, usize) {
    assert_eq!(&lobc[..4], b"LOBC");
    assert_eq!(lobc[12], 0, "expected plain body_flags == 0");
    let mut pos = 12 + 3 + 8 + 8 + 4; // body_flags, scales, price_lo/step/span
    let meta_len = read_u32_le(lobc, &mut pos) as usize;
    pos += meta_len;
    let dict_len = read_u32_le(lobc, &mut pos) as usize;
    pos += dict_len;
    let freq_len = read_u32_le(lobc, &mut pos) as usize;
    pos += freq_len;
    let tail_bits = u64::from_le_bytes(lobc[pos..pos + 8].try_into().unwrap());
    pos += 8;
    pos += (tail_bits as usize).div_ceil(8);
    let p_pos = pos;
    let p_len = read_u32_le(lobc, &mut pos) as usize;
    pos += p_len;
    let c_pos = pos;
    let c_len = read_u32_le(lobc, &mut pos) as usize;
    pos += c_len;
    let a_pos = pos;
    let a_len = read_u32_le(lobc, &mut pos) as usize;
    pos += a_len;
    assert_eq!(pos, lobc.len() - 4);
    (p_pos, c_pos, a_pos)
}

#[test]
fn negative_fail_closed_lobc_conformance() -> Result<()> {
    let core_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/golden_core.lobc");
    let golden = fs::read(&core_path)?;

    let assert_corrupt = |bytes: &[u8], label: &str| {
        assert!(
            matches!(decode_book(bytes, 1024), Err(Error::CorruptData(_))),
            "{label}: decode_book must fail closed with CorruptData"
        );
        assert!(
            matches!(
                decode_events(bytes, 1024, |_| Ok(())),
                Err(Error::CorruptData(_))
            ),
            "{label}: decode_events must fail closed with CorruptData"
        );
        assert!(
            matches!(decode_meta(bytes, 1024), Err(Error::CorruptData(_))),
            "{label}: decode_meta must fail closed with CorruptData"
        );
    };

    // 1. Bad magic (with valid recomputed CRC32)
    let mut bad_magic = golden.clone();
    bad_magic[0..4].copy_from_slice(b"LOBX");
    recompute_crc32(&mut bad_magic);
    assert_corrupt(&bad_magic, "LOBC bad magic");

    // 2. Unsupported version 3 and untagged version 2 (with valid recomputed CRC32)
    for (ver, label) in [
        (3u8, "LOBC version 3"),
        (2u8, "LOBC version 2 without 0x80"),
    ] {
        let mut bad_ver = golden.clone();
        bad_ver[4] = ver;
        recompute_crc32(&mut bad_ver);
        assert_corrupt(&bad_ver, label);
    }

    let core_v2_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/golden_core_v2.lobc");
    let golden_v2 = fs::read(&core_v2_path)?;
    for (idx, val, label) in [
        (4usize, 3u8, "LOBC v2 mutated to version 3"),
        (5usize, 0x00u8, "LOBC v2 missing EXTENDED_CONTEXTS 0x80"),
    ] {
        let mut mutated = golden_v2.clone();
        mutated[idx] = val;
        recompute_crc32(&mut mutated);
        assert_corrupt(&mutated, label);
    }

    // 3. Reserved LOBC header flags != 0 (with valid recomputed CRC32)
    let mut bad_hdr_flags = golden.clone();
    bad_hdr_flags[5] = 1;
    recompute_crc32(&mut bad_hdr_flags);
    assert_corrupt(&bad_hdr_flags, "LOBC reserved header flags");

    // 4. Reserved body_flags bit (1 << 3)
    let mut bad_body_flags = golden.clone();
    bad_body_flags[12] |= 1 << 3;
    recompute_crc32(&mut bad_body_flags);
    assert_corrupt(&bad_body_flags, "LOBC reserved body_flags bit 1<<3");

    // 5. Mutually exclusive SNAPSHOT_DIFF | BOOK_SEED (0b011)
    let mut bad_mutex = golden.clone();
    bad_mutex[12] |= 0b011;
    recompute_crc32(&mut bad_mutex);
    assert_corrupt(
        &bad_mutex,
        "LOBC mutually exclusive SNAPSHOT_DIFF|BOOK_SEED",
    );

    // 6. Corrupted CRC32
    let mut bad_crc = golden.clone();
    *bad_crc.last_mut().unwrap() ^= 0x01;
    assert_corrupt(&bad_crc, "LOBC corrupted CRC32");

    // 7. Trailing byte (both appended after CRC32 and spliced before CRC32 with valid CRC)
    let mut trailing_after = golden.clone();
    trailing_after.push(0x00);
    assert_corrupt(&trailing_after, "LOBC trailing byte after CRC");

    let mut trailing_before = golden[..golden.len() - 4].to_vec();
    trailing_before.push(0x00);
    trailing_before.extend_from_slice(&[0; 4]);
    recompute_crc32(&mut trailing_before);
    assert_corrupt(&trailing_before, "LOBC trailing byte inside payload");

    // 8. Reserved seed_flags bit (1 << 1) on a seeded LOBC block
    let seed_bids = [BookSeedLevel {
        price_ticks: 10_000,
        qty_lots: 100,
    }];
    let seeded_lobc = encode_book_seeded(
        &BookSlice {
            ts: &[1_000, 1_000],
            cts: None,
            u: None,
            seq: None,
            is_snapshot: None,
            is_bid: &[true, false],
            price: &[100.00, 100.05],
            qty: &[1.0, 2.0],
        },
        Some(&BookSeedSlice {
            p_scale: 2,
            q_scale: 2,
            continues_snapshot: false,
            bids: &seed_bids,
            asks: &[],
        }),
        EncodeMode::Optimal,
        &mut Scratch::default(),
    )?;
    assert_eq!(seeded_lobc[12] & 0x02, 0x02);
    let mut bad_seed_flags = seeded_lobc;
    // Walk to seed_bytes[0]: header(12) + flags/scales(3) + lo/step/span(20) + meta_len+meta + seed_len.
    let mut pos = 12 + 3 + 20;
    let meta_len = read_u32_le(&bad_seed_flags, &mut pos) as usize;
    pos += meta_len;
    let _seed_len = read_u32_le(&bad_seed_flags, &mut pos);
    bad_seed_flags[pos] |= 1 << 1;
    recompute_crc32(&mut bad_seed_flags);
    assert_corrupt(&bad_seed_flags, "LOBC reserved seed_flags bit 1<<1");
    assert!(matches!(
        decode_book_seed(&bad_seed_flags, 16, 64),
        Err(Error::CorruptData(_))
    ));

    // 9. Non-RANS_L EOF sentinel:
    // (a) Prepend an extra unconsumed 16-bit word to a non-empty rANS lane in golden_core.lobc
    //     so decoding completes all symbols yet finish() sees cursor != 0.
    let (p_pos, c_pos, a_pos) = locate_plain_lobc_ans_sections(&golden);
    let lane_pos = [p_pos, c_pos, a_pos]
        .into_iter()
        .find(|&p| u32::from_le_bytes(golden[p..p + 4].try_into().unwrap()) >= 16)
        .expect("golden_core.lobc must have at least one non-empty rANS stream");
    let old_len = u32::from_le_bytes(golden[lane_pos..lane_pos + 4].try_into().unwrap());
    let mut bad_rans_cursor = Vec::with_capacity(golden.len() + 2);
    bad_rans_cursor.extend_from_slice(&golden[..lane_pos]);
    bad_rans_cursor.extend_from_slice(&(old_len + 2).to_le_bytes());
    bad_rans_cursor.extend_from_slice(&[0u8, 0u8]); // extra word at front -> never popped!
    bad_rans_cursor.extend_from_slice(&golden[lane_pos + 4..]);
    recompute_crc32(&mut bad_rans_cursor);
    let err = decode_book(&bad_rans_cursor, 128).unwrap_err();
    assert!(
        matches!(err, Error::CorruptData(ref msg) if msg.contains("sentinel")),
        "expected rANS EOF sentinel CorruptData, got {err:?}"
    );

    // (b) On a constant-context 1-row LOBC block (empty arg_ans_len == 0), inject a 16-byte
    //     initial state with lane 0 = RANS_L + 1 (valid >= RANS_L on init, non-RANS_L on finish!).
    let tiny = encode_book(&BookSlice {
        ts: &[1_000],
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &[true],
        price: &[100.0],
        qty: &[1.0],
    })?;
    let (_, _, tiny_a_pos) = locate_plain_lobc_ans_sections(&tiny);
    assert_eq!(
        u32::from_le_bytes(tiny[tiny_a_pos..tiny_a_pos + 4].try_into().unwrap()),
        0
    );
    let mut bad_rans_state = Vec::with_capacity(tiny.len() + 16);
    bad_rans_state.extend_from_slice(&tiny[..tiny_a_pos]);
    bad_rans_state.extend_from_slice(&16u32.to_le_bytes());
    let rans_l: u32 = 1 << 16;
    bad_rans_state.extend_from_slice(&(rans_l + 1).to_le_bytes());
    bad_rans_state.extend_from_slice(&rans_l.to_le_bytes());
    bad_rans_state.extend_from_slice(&rans_l.to_le_bytes());
    bad_rans_state.extend_from_slice(&rans_l.to_le_bytes());
    bad_rans_state.extend_from_slice(&tiny[tiny_a_pos + 4..]);
    recompute_crc32(&mut bad_rans_state);
    let err_state = decode_book(&bad_rans_state, 16).unwrap_err();
    assert!(
        matches!(err_state, Error::CorruptData(ref msg) if msg.contains("sentinel")),
        "expected non-RANS_L sentinel CorruptData, got {err_state:?}"
    );
    Ok(())
}

#[cfg(feature = "arrow")]
#[test]
fn negative_fail_closed_container_conformance() -> Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let single = fs::read(dir.join("golden_single.lobp"))?;
    let blocked = fs::read(dir.join("golden_blocked.lobz"))?;
    let seeded = fs::read(dir.join("golden_seeded.lobz"))?;
    let multi_side = fs::read(dir.join("golden_multi_side.lobz"))?;
    let opts = Options::default();

    let assert_container_corrupt = |bytes: &[u8], label: &str| {
        assert!(
            matches!(opts.verify(Cursor::new(bytes)), Err(Error::CorruptData(_))),
            "{label}: verify must fail closed with CorruptData"
        );
        assert!(
            matches!(
                opts.decode(Cursor::new(bytes), |_| Ok(())),
                Err(Error::CorruptData(_))
            ),
            "{label}: decode must fail closed with CorruptData"
        );
    };

    // 1. Bad magic (LOBP & LOBZ)
    let mut bad_lobp_magic = single.clone();
    bad_lobp_magic[0..4].copy_from_slice(b"NOPE");
    recompute_crc32(&mut bad_lobp_magic);
    assert_container_corrupt(&bad_lobp_magic, "LOBP bad magic");

    let mut bad_lobz_magic = blocked.clone();
    bad_lobz_magic[0..4].copy_from_slice(b"NOPE");
    recompute_crc32(&mut bad_lobz_magic);
    assert_container_corrupt(&bad_lobz_magic, "LOBZ bad magic");

    // 2. Unsupported versions (LOBP version 3 & untagged version 2; LOBZ stays v1 only)
    for (ver, label) in [
        (3u8, "LOBP version 3"),
        (2u8, "LOBP version 2 without 0x80"),
    ] {
        let mut bad_lobp_ver = single.clone();
        bad_lobp_ver[4] = ver;
        recompute_crc32(&mut bad_lobp_ver);
        assert_container_corrupt(&bad_lobp_ver, label);
    }

    for ver in [2u8, 3u8] {
        let mut bad_lobz_ver = blocked.clone();
        bad_lobz_ver[4] = ver;
        recompute_crc32(&mut bad_lobz_ver);
        assert_container_corrupt(&bad_lobz_ver, "LOBZ unsupported version");
    }

    // 3. Reserved flag bits in LOBZ (1 << 1) and LOBP (1 << 2)
    let mut bad_lobz_flags = blocked.clone();
    bad_lobz_flags[5] |= 1 << 1;
    recompute_crc32(&mut bad_lobz_flags);
    assert_container_corrupt(&bad_lobz_flags, "LOBZ reserved flags 1<<1");
    assert!(matches!(
        opts.inspect(Cursor::new(&bad_lobz_flags)),
        Err(Error::CorruptData(_))
    ));

    let mut bad_lobp_flags = single.clone();
    bad_lobp_flags[5] |= 1 << 2;
    recompute_crc32(&mut bad_lobp_flags);
    assert_container_corrupt(&bad_lobp_flags, "LOBP reserved flags 1<<2");
    assert!(matches!(
        opts.inspect(Cursor::new(&bad_lobp_flags)),
        Err(Error::CorruptData(_))
    ));

    // 4. Corrupted CRC32 (LOBP & LOBZ)
    let mut bad_lobp_crc = single.clone();
    *bad_lobp_crc.last_mut().unwrap() ^= 0x80;
    assert_container_corrupt(&bad_lobp_crc, "LOBP corrupted CRC32");

    let mut bad_lobz_crc = blocked.clone();
    *bad_lobz_crc.last_mut().unwrap() ^= 0x80;
    assert_container_corrupt(&bad_lobz_crc, "LOBZ corrupted CRC32");

    // 5. Trailing byte (LOBP inside payload with valid CRC, and LOBZ after file_crc32)
    let mut lobp_trailing = single[..single.len() - 4].to_vec();
    lobp_trailing.push(0x00);
    lobp_trailing.extend_from_slice(&[0; 4]);
    recompute_crc32(&mut lobp_trailing);
    assert_container_corrupt(&lobp_trailing, "LOBP trailing byte inside payload");

    let mut lobz_trailing = blocked.clone();
    lobz_trailing.push(0x00);
    assert_container_corrupt(&lobz_trailing, "LOBZ trailing byte after footer");

    // 6. Reserved body_flags (1 << 3) and SNAPSHOT_DIFF | BOOK_SEED (0b011) inside LOBP
    let mut pos = 28;
    let schema_len = read_u32_le(&single, &mut pos) as usize;
    pos += schema_len;
    let const_str_len = read_u32_le(&single, &mut pos) as usize; // `exchange`
    pos += const_str_len;
    let body_flags_pos = pos;
    assert_eq!(single[body_flags_pos], 0);

    let mut bad_lobp_body = single.clone();
    bad_lobp_body[body_flags_pos] |= 1 << 3;
    recompute_crc32(&mut bad_lobp_body);
    assert_container_corrupt(&bad_lobp_body, "LOBP reserved body_flags 1<<3");

    let mut bad_lobp_mutex = single.clone();
    bad_lobp_mutex[body_flags_pos] |= 0b011;
    recompute_crc32(&mut bad_lobp_mutex);
    assert_container_corrupt(&bad_lobp_mutex, "LOBP SNAPSHOT_DIFF|BOOK_SEED");

    // 7. Reserved seed_flags (1 << 1) inside Part 1 of golden_seeded.lobz (recomputing part + file CRC)
    let seeded_info = opts.inspect(Cursor::new(&seeded))?;
    let p1 = seeded_info.parts[1];
    let p1_start = p1.offset as usize;
    let p1_end = p1_start + p1.len as usize;
    let mut bad_seeded = seeded.clone();
    {
        let part = &mut bad_seeded[p1_start..p1_end];
        let mut p = 28;
        let slen = read_u32_le(part, &mut p) as usize;
        p += slen;
        // golden_seeded has no book-key string columns and no side columns.
        assert_eq!(part[p] & 0x02, 0x02, "Part 1 must have BODY_FLAG_BOOK_SEED");
        let has_ptable = part[p] & 0x04 != 0;
        p += 3 + 8 + 8 + 4;
        if has_ptable {
            let pt_len = read_u32_le(part, &mut p) as usize;
            p += pt_len;
        }
        let m_len = read_u32_le(part, &mut p) as usize;
        p += m_len;
        let _seed_len = read_u32_le(part, &mut p);
        part[p] |= 1 << 1; // reserved seed_flags bit!
        recompute_crc32(part);
    }
    recompute_crc32(&mut bad_seeded);
    assert_container_corrupt(&bad_seeded, "LOBZ Part 1 reserved seed_flags 1<<1");
    assert!(matches!(
        opts.decode_seed_filtered(Cursor::new(&bad_seeded), Some(p1.min_ts), None),
        Err(Error::CorruptData(_))
    ));

    // 8. Reserved core_null_mask bit (1 << 4) inside Part 0 of golden_multi_side.lobz
    let multi_info = opts.inspect(Cursor::new(&multi_side))?;
    let mp0 = multi_info.parts[0];
    let mp0_start = mp0.offset as usize;
    let mp0_end = mp0_start + mp0.len as usize;
    let mut bad_null_mask = multi_side.clone();
    {
        let part = &mut bad_null_mask[mp0_start..mp0_end];
        assert_eq!(part[5], 0x83);
        let mut p = 28;
        let slen = read_u32_le(part, &mut p) as usize;
        p += slen;
        // Skip book_strings (1 varying string col: `symbol`).
        let _num_books = read_u32_le(part, &mut p);
        let uniq = read_u32_le(part, &mut p) as usize;
        for _ in 0..uniq {
            let ulen = read_u32_le(part, &mut p) as usize;
            p += ulen;
        }
        if uniq > 1 {
            let map_tag = part[p];
            p += 1;
            if map_tag == 1 {
                let idx_len = read_u32_le(part, &mut p) as usize;
                p += idx_len;
            }
        }
        let _side_len = read_u32_le(part, &mut p);
        assert_eq!(part[p], 0x01, "expected CORE_NULL_CTS bit set in Part 0");
        part[p] |= 1 << 4; // reserved core_null_mask bit!
        recompute_crc32(part);
    }
    recompute_crc32(&mut bad_null_mask);
    assert_container_corrupt(&bad_null_mask, "LOBP reserved core_null_mask 1<<4");

    // 9. LOBX symbol-set mismatch (mutate symbol string in LOBX footer + recompute file CRC)
    let mut bad_sym_idx = multi_side.clone();
    let footer_len = u32::from_le_bytes(
        bad_sym_idx[bad_sym_idx.len() - 12..bad_sym_idx.len() - 8]
            .try_into()
            .unwrap(),
    ) as usize;
    let footer_start = bad_sym_idx.len() - 12 - footer_len;
    let needle = b"BTCUSDT";
    let rel_pos = bad_sym_idx[footer_start..bad_sym_idx.len() - 12]
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("LOBX_EXT_SYMBOLS must contain BTCUSDT");
    bad_sym_idx[footer_start + rel_pos] = b'X'; // "BTCUSDT" -> "XTCUSDT"
    recompute_crc32(&mut bad_sym_idx);
    assert_container_corrupt(&bad_sym_idx, "LOBX symbol-set mismatch");
    assert!(matches!(
        opts.inspect(Cursor::new(&bad_sym_idx)),
        Err(Error::CorruptData(_))
    ));
    Ok(())
}
