//! Wire-format conformance tests pinning exact binary fixtures for `LOBC` v1,
//! `lobz` v1, and `LOBZ` v1 (with `LOBX` seekable footer index).
//!
//! To regenerate fixtures intentionally after a format version bump:
//! `LOBZ_WRITE_FIXTURES=1 cargo test --test conformance`

use lobz::{
    Result,
    core::{BookSlice, decode_book, decode_events, decode_meta, encode_book},
};
use std::{fs, path::Path};

#[cfg(feature = "arrow")]
use {
    arrow_array::{
        BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray, TimestampMillisecondArray,
    },
    arrow_schema::{DataType, Field, Schema, TimeUnit},
    lobz::{Format, Options},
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
    if std::env::var_os("LOBZ_WRITE_FIXTURES").is_some() {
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
fn golden_lobc_v1_conformance() -> Result<()> {
    let data = canonical_dataset();
    let encoded = encode_book(&BookSlice {
        ts: &data.ts,
        cts: Some(&data.cts),
        u: Some(&data.u),
        seq: Some(&data.seq),
        is_snapshot: Some(&data.snap),
        is_bid: &data.is_bid,
        price: &data.price,
        qty: &data.qty,
    })?;
    let fixture = assert_or_write_fixture("tests/fixtures/golden_core.lobc", &encoded);

    let decoded = decode_book(&fixture, 128)?;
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
    let hdr = decode_events(&fixture, 128, |ev| {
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
    let meta = decode_meta(&fixture, 128)?;
    assert_eq!(meta.header(), hdr);
    assert_eq!(meta.frames.len(), 16);
    Ok(())
}

#[cfg(feature = "arrow")]
#[test]
fn golden_lobz_and_lobz_v1_conformance() -> Result<()> {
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

    // 1. Standalone lobz v1 fixture
    let mut single_bytes = Vec::new();
    Options::default().encode([Ok(batch.clone())], &mut single_bytes, Format::Single)?;
    let single_fixture =
        assert_or_write_fixture("tests/fixtures/golden_single.lobp", &single_bytes);
    let info_s = Options::default().verify(Cursor::new(&single_fixture))?;
    assert_eq!(info_s.format, Format::Single);
    assert_eq!(info_s.total_rows, 64);
    let mut single_out = Vec::new();
    Options::default().decode(Cursor::new(&single_fixture), |b| {
        single_out.push(b);
        Ok(())
    })?;
    assert_eq!(single_out, vec![batch.clone()]);

    // 2. Blocked LOBZ v1 fixture (2 parts of 32 rows each, with LOBX footer index)
    let opts = Options {
        workers: 1,
        rows: 32,
        max_bytes: 1 << 20,
    };
    let mut blocked_bytes = Vec::new();
    opts.encode([Ok(batch.clone())], &mut blocked_bytes, Format::Blocked)?;
    let blocked_fixture =
        assert_or_write_fixture("tests/fixtures/golden_blocked.lobz", &blocked_bytes);
    let info_b = opts.verify(Cursor::new(&blocked_fixture))?;
    assert_eq!(info_b.format, Format::Blocked);
    assert_eq!(info_b.parts.len(), 2);
    assert_eq!(info_b.total_rows, 64);

    let mut blocked_out = Vec::new();
    opts.decode(Cursor::new(&blocked_fixture), |b| {
        blocked_out.push(b);
        Ok(())
    })?;
    let combined = arrow_select::concat::concat_batches(batch.schema_ref(), &blocked_out)?;
    assert_eq!(combined, batch);

    // Verify indexed range read against second part only.
    let mut ranged = Vec::new();
    opts.decode_range(
        Cursor::new(&blocked_fixture),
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
    for (fixture, read_opts) in [
        (&single_fixture, Options::default()),
        (&blocked_fixture, opts),
    ] {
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
    Ok(())
}
