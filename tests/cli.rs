//! End-to-end CLI tests for `lobz` (`pack`, `unpack`, `--from-ts`/`--to-ts`, `info`, `verify`).

#![cfg(feature = "cli")]

use arrow_array::{BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray};
use arrow_ipc::{reader::FileReader, writer::FileWriter};
use arrow_schema::{DataType, Field, Schema};
use std::{fs::File, process::Command, sync::Arc};
use tempfile::tempdir;

fn sample_ipc(path: &std::path::Path, rows: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
        Field::new("u", DataType::Int64, false),
        Field::new("is_snapshot", DataType::Boolean, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(
                (0..rows).map(|i| 1000 + (i as i64 / 2) * 10),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..rows).map(|i| if i.is_multiple_of(2) { "bid" } else { "ask" }),
            )),
            Arc::new(Float64Array::from_iter_values((0..rows).map(|i| {
                (if i.is_multiple_of(2) { 99.5 } else { 100.5 }) + (i % 5) as f64 * 0.1
            }))),
            Arc::new(Float64Array::from_iter_values(
                (0..rows).map(|i| (i % 7) as f64 * 2.5),
            )),
            Arc::new(Int64Array::from_iter_values(
                (0..rows).map(|i| 1 + (i as i64 / 2)),
            )),
            Arc::new(BooleanArray::from_iter((0..rows).map(|i| Some(i < 2)))),
        ],
    )
    .unwrap();
    let mut writer = FileWriter::try_new(File::create(path).unwrap(), &schema).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    batch
}

fn read_ipc_all(path: &std::path::Path) -> Vec<RecordBatch> {
    FileReader::try_new(File::open(path).unwrap(), None)
        .unwrap()
        .map(|b| b.unwrap())
        .collect()
}

#[test]
fn cli_pack_info_verify_unpack_and_range_slice() {
    let bin = env!("CARGO_BIN_EXE_lobz");
    let dir = tempdir().unwrap();
    let src = dir.path().join("in.ipc");
    let lobz = dir.path().join("out.lobz");
    let restored = dir.path().join("restored.ipc");
    let sliced = dir.path().join("sliced.ipc");
    let single = dir.path().join("out.lobp");

    let expected = sample_ipc(&src, 400);

    // pack blocked into 4 parts of 100 rows
    let st = Command::new(bin)
        .args(["pack", "--workers", "2", "--rows", "100"])
        .arg(&src)
        .arg(&lobz)
        .status()
        .unwrap();
    assert!(st.success());

    // noclobber: packing to existing path must fail cleanly
    let clobber = Command::new(bin)
        .args(["pack"])
        .arg(&src)
        .arg(&lobz)
        .output()
        .unwrap();
    assert!(!clobber.status.success());

    // info
    let info = Command::new(bin).arg("info").arg(&lobz).output().unwrap();
    assert!(info.status.success());
    let stdout = String::from_utf8(info.stdout).unwrap();
    assert!(
        stdout.contains("format:     LOBZ v1"),
        "unexpected info: {stdout}"
    );
    assert!(
        stdout.contains("rows:       400"),
        "unexpected info: {stdout}"
    );
    assert!(
        stdout.contains("parts:      4"),
        "unexpected info: {stdout}"
    );

    // verify
    let ver = Command::new(bin)
        .args(["verify", "--workers", "2"])
        .arg(&lobz)
        .output()
        .unwrap();
    assert!(ver.status.success());
    assert!(
        String::from_utf8(ver.stdout)
            .unwrap()
            .contains("OK: 400 rows")
    );

    // unpack full
    let st = Command::new(bin)
        .args(["unpack", "--workers", "2"])
        .arg(&lobz)
        .arg(&restored)
        .status()
        .unwrap();
    assert!(st.success());
    let batches = read_ipc_all(&restored);
    let combined = arrow_select::concat::concat_batches(batches[0].schema_ref(), &batches).unwrap();
    assert_eq!(combined, expected);

    // unpack time-range slice (--from-ts 1500 --to-ts 1990 => rows 100..=199 => 100 rows)
    let st = Command::new(bin)
        .args(["unpack", "--from-ts", "1500", "--to-ts", "1990"])
        .arg(&lobz)
        .arg(&sliced)
        .status()
        .unwrap();
    assert!(st.success());
    let sb = read_ipc_all(&sliced);
    let sliced_rows: usize = sb.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(sliced_rows, 100);

    // pack --single + verify
    let st = Command::new(bin)
        .args(["pack", "--single"])
        .arg(&src)
        .arg(&single)
        .status()
        .unwrap();
    assert!(st.success());
    let ver_s = Command::new(bin)
        .arg("verify")
        .arg(&single)
        .status()
        .unwrap();
    assert!(ver_s.success());

    // pack --fast (blocked + single) + verify + bit-exact unpack
    let fast_lobz = dir.path().join("fast.lobz");
    let fast_restored = dir.path().join("fast_restored.ipc");
    let fast_single = dir.path().join("fast.lobp");
    let st = Command::new(bin)
        .args(["pack", "--fast", "--workers", "2", "--rows", "100"])
        .arg(&src)
        .arg(&fast_lobz)
        .status()
        .unwrap();
    assert!(st.success());
    assert!(
        Command::new(bin)
            .args(["verify", "--workers", "2"])
            .arg(&fast_lobz)
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(bin)
            .args(["unpack", "--workers", "2"])
            .arg(&fast_lobz)
            .arg(&fast_restored)
            .status()
            .unwrap()
            .success()
    );
    let fast_batches = read_ipc_all(&fast_restored);
    let fast_combined =
        arrow_select::concat::concat_batches(fast_batches[0].schema_ref(), &fast_batches).unwrap();
    assert_eq!(fast_combined, expected);

    assert!(
        Command::new(bin)
            .args(["pack", "--fast", "--single"])
            .arg(&src)
            .arg(&fast_single)
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(bin)
            .arg("verify")
            .arg(&fast_single)
            .status()
            .unwrap()
            .success()
    );

    // meta summary (full LOBZ, ranged LOBZ, empty range, and --output Arrow IPC)
    let meta = Command::new(bin)
        .args(["meta", "--workers", "2"])
        .arg(&lobz)
        .output()
        .unwrap();
    assert!(meta.status.success());
    let meta_out = String::from_utf8(meta.stdout).unwrap();
    assert!(
        meta_out.contains("parts:      4"),
        "unexpected meta: {meta_out}"
    );
    assert!(
        meta_out.contains("frames:     200"),
        "unexpected meta: {meta_out}"
    );
    assert!(
        meta_out.contains("snapshots:  1"),
        "unexpected meta: {meta_out}"
    );
    assert!(
        meta_out.contains("rows:       400"),
        "unexpected meta: {meta_out}"
    );
    assert!(
        meta_out.contains("bids:       200"),
        "unexpected meta: {meta_out}"
    );
    assert!(
        meta_out.contains("asks:       200"),
        "unexpected meta: {meta_out}"
    );
    assert!(
        meta_out.contains("ts_range:   1000..=2990"),
        "unexpected meta: {meta_out}"
    );

    let meta_range = Command::new(bin)
        .args(["meta", "--from-ts", "1500", "--to-ts", "1990"])
        .arg(&lobz)
        .output()
        .unwrap();
    assert!(meta_range.status.success());
    let meta_range_out = String::from_utf8(meta_range.stdout).unwrap();
    assert!(
        meta_range_out.contains("frames:     50"),
        "unexpected ranged meta: {meta_range_out}"
    );
    assert!(
        meta_range_out.contains("rows:       100"),
        "unexpected ranged meta: {meta_range_out}"
    );

    let meta_empty = Command::new(bin)
        .args(["meta", "--from-ts", "99999", "--to-ts", "100000"])
        .arg(&lobz)
        .output()
        .unwrap();
    assert!(meta_empty.status.success());
    let meta_empty_out = String::from_utf8(meta_empty.stdout).unwrap();
    assert!(
        meta_empty_out.contains("ts_range:   none"),
        "unexpected empty meta: {meta_empty_out}"
    );

    let meta_ipc = dir.path().join("meta.ipc");
    assert!(
        Command::new(bin)
            .args(["meta", "--workers", "2", "--output"])
            .arg(&meta_ipc)
            .arg(&lobz)
            .status()
            .unwrap()
            .success()
    );
    let mb = read_ipc_all(&meta_ipc);
    let meta_rows: usize = mb.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(meta_rows, 200);
    // noclobber on existing meta output path
    assert!(
        !Command::new(bin)
            .args(["meta", "--output"])
            .arg(&meta_ipc)
            .arg(&lobz)
            .output()
            .unwrap()
            .status
            .success()
    );

    // Multi-symbol CLI workflow: pack, info (symbols), unpack --symbol, meta --symbol, verify.
    let ms_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
    ]));
    let ms_batch = RecordBatch::try_new(
        ms_schema,
        vec![
            Arc::new(Int64Array::from(vec![
                100, 100, 110, 110, 200, 200, 210, 210,
            ])),
            Arc::new(StringArray::from(vec![
                "BTC-USDT", "BTC-USDT", "ETH-USDT", "ETH-USDT", "BTC-USDT", "BTC-USDT", "ETH-USDT",
                "ETH-USDT",
            ])),
            Arc::new(StringArray::from(vec![
                "bid", "ask", "bid", "ask", "bid", "ask", "bid", "ask",
            ])),
            Arc::new(Float64Array::from(vec![
                90_000.0, 90_001.0, 3_200.0, 3_201.0, 90_000.5, 90_001.5, 3_200.5, 3_201.5,
            ])),
            Arc::new(Float64Array::from(vec![
                1.0, 2.0, 10.0, 20.0, 1.5, 2.5, 11.0, 21.0,
            ])),
        ],
    )
    .unwrap();
    let ms_ipc = dir.path().join("multi.ipc");
    let ms_lobz = dir.path().join("multi.lobz");
    let ms_eth_ipc = dir.path().join("multi_eth.ipc");
    {
        let mut writer =
            FileWriter::try_new(File::create(&ms_ipc).unwrap(), &ms_batch.schema()).unwrap();
        writer.write(&ms_batch).unwrap();
        writer.finish().unwrap();
    }

    assert!(
        Command::new(bin)
            .args(["pack", "--rows", "4"])
            .arg(&ms_ipc)
            .arg(&ms_lobz)
            .status()
            .unwrap()
            .success()
    );
    let ms_info = Command::new(bin)
        .args(["info"])
        .arg(&ms_lobz)
        .output()
        .unwrap();
    assert!(ms_info.status.success());
    let ms_info_out = String::from_utf8(ms_info.stdout).unwrap();
    assert!(
        ms_info_out.contains("symbols:    2 (BTC-USDT, ETH-USDT)"),
        "unexpected multi-symbol info: {ms_info_out}"
    );

    assert!(
        Command::new(bin)
            .args(["unpack", "--symbol", "ETH-USDT"])
            .arg(&ms_lobz)
            .arg(&ms_eth_ipc)
            .status()
            .unwrap()
            .success()
    );
    let eth_batches = read_ipc_all(&ms_eth_ipc);
    let eth_rows: usize = eth_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(eth_rows, 4);

    let ms_meta = Command::new(bin)
        .args(["meta", "--symbol", "BTC-USDT"])
        .arg(&ms_lobz)
        .output()
        .unwrap();
    assert!(ms_meta.status.success());
    let ms_meta_out = String::from_utf8(ms_meta.stdout).unwrap();
    assert!(
        ms_meta_out.contains("frames:     2") && ms_meta_out.contains("rows:       4"),
        "unexpected multi-symbol meta: {ms_meta_out}"
    );

    assert!(
        Command::new(bin)
            .args(["verify"])
            .arg(&ms_lobz)
            .status()
            .unwrap()
            .success()
    );
}

#[test]
fn cli_seed_bbo_salvage_and_side_columns_workflow() {
    let bin = env!("CARGO_BIN_EXE_lobz");
    let dir = tempdir().unwrap();

    // 1. Build an L2 delta stream with initial snapshot at ts=1000 (deep resting levels
    //    at 98.0 bid / 102.0 ask) + side columns (`orders: Int64`, nullable `note: Utf8`)
    //    + nullable optional core (`cts: Int64`).
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("cts", DataType::Int64, true),
        Field::new("is_snapshot", DataType::Boolean, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
        Field::new("orders", DataType::Int64, false),
        Field::new("note", DataType::Utf8, true),
    ]));
    let mut ts = Vec::new();
    let mut cts = Vec::new();
    let mut snap = Vec::new();
    let mut side = Vec::new();
    let mut price = Vec::new();
    let mut qty = Vec::new();
    let mut orders = Vec::new();
    let mut note = Vec::new();

    // Initial snapshot at ts=1000: bids 99.0, 98.0; asks 101.0, 102.0
    for (sd, p, q, o) in [
        ("bid", 99.0, 10.0, 5),
        ("bid", 98.0, 20.0, 9),
        ("ask", 101.0, 12.0, 6),
        ("ask", 102.0, 25.0, 11),
    ] {
        ts.push(1000);
        cts.push(Some(999));
        snap.push(true);
        side.push(sd);
        price.push(p);
        qty.push(q);
        orders.push(o);
        note.push(Some("snap"));
    }
    // 196 delta rows toggling top-of-book 99.0 / 101.0 (cancelling them reveals 98.0 / 102.0!)
    for f in 1..=98usize {
        let t = 1000 + (f as i64) * 10;
        let q = if f.is_multiple_of(2) { 0.0 } else { 7.5 };
        for (sd, p) in [("bid", 99.0), ("ask", 101.0)] {
            ts.push(t);
            cts.push((f % 5 != 0).then_some(t - 1));
            snap.push(false);
            side.push(sd);
            price.push(p);
            qty.push(q);
            orders.push((f % 17) as i64 + 1);
            note.push((f % 3 != 0).then_some("delta"));
        }
    }

    let expected = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(ts)),
            Arc::new(Int64Array::from(cts)),
            Arc::new(BooleanArray::from(snap)),
            Arc::new(StringArray::from(side)),
            Arc::new(Float64Array::from(price)),
            Arc::new(Float64Array::from(qty)),
            Arc::new(Int64Array::from(orders)),
            Arc::new(StringArray::from(note)),
        ],
    )
    .unwrap();

    let src_ipc = dir.path().join("side_delta.ipc");
    {
        let mut writer = FileWriter::try_new(File::create(&src_ipc).unwrap(), &schema).unwrap();
        writer.write(&expected).unwrap();
        writer.finish().unwrap();
    }

    let seeded_lobz = dir.path().join("seeded.lobz");
    let unseeded_lobz = dir.path().join("unseeded.lobz");
    let restored_ipc = dir.path().join("restored_side.ipc");

    // pack --seed (4 parts of 50 rows each) & pack without --seed
    assert!(
        Command::new(bin)
            .args(["pack", "--seed", "--workers", "2", "--rows", "50"])
            .arg(&src_ipc)
            .arg(&seeded_lobz)
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(bin)
            .args(["pack", "--rows", "50"])
            .arg(&src_ipc)
            .arg(&unseeded_lobz)
            .status()
            .unwrap()
            .success()
    );

    // info reports `seeded:     yes` / `seeded:     no`
    let info_yes = String::from_utf8(
        Command::new(bin)
            .args(["info"])
            .arg(&seeded_lobz)
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    assert!(
        info_yes.contains("seeded:     yes"),
        "expected seeded: yes in info:\n{info_yes}"
    );
    let info_no = String::from_utf8(
        Command::new(bin)
            .args(["info"])
            .arg(&unseeded_lobz)
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    assert!(
        info_no.contains("seeded:     no"),
        "expected seeded: no in info:\n{info_no}"
    );

    // verify + unpack side-column archive preserves exact RecordBatch!
    assert!(
        Command::new(bin)
            .args(["verify", "--workers", "2"])
            .arg(&seeded_lobz)
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(bin)
            .args(["unpack", "--workers", "2"])
            .arg(&seeded_lobz)
            .arg(&restored_ipc)
            .status()
            .unwrap()
            .success()
    );
    let restored_batches = read_ipc_all(&restored_ipc);
    let combined =
        arrow_select::concat::concat_batches(restored_batches[0].schema_ref(), &restored_batches)
            .unwrap();
    assert_eq!(combined, expected);

    // `lobz seed` on Part 2 (ts >= 1500) prints resting bid/ask counts & BBO.
    let seed_out = Command::new(bin)
        .args(["seed", "--from-ts", "1500"])
        .arg(&seeded_lobz)
        .output()
        .unwrap();
    assert!(seed_out.status.success());
    let seed_stdout = String::from_utf8(seed_out.stdout).unwrap();
    assert!(
        seed_stdout.contains("books:       1") && seed_stdout.contains("best_bid="),
        "unexpected seed output:\n{seed_stdout}"
    );

    // `lobz seed` on unseeded archive prints `seed:       none`.
    let no_seed_out = Command::new(bin)
        .args(["seed", "--from-ts", "1500"])
        .arg(&unseeded_lobz)
        .output()
        .unwrap();
    assert!(no_seed_out.status.success());
    assert!(
        String::from_utf8(no_seed_out.stdout)
            .unwrap()
            .contains("seed:       none")
    );

    // `lobz bbo` summary + Arrow IPC export (`-o bbo.ipc`) mid-file starting at ts=1500!
    // At ts=1500 (f=50, even): cancels 99.0 bid & 101.0 ask -> live BBO MUST fall back to
    // 98.0 (qty 20.0) and 102.0 (qty 25.0) from t=1000 seed!
    let bbo_summary = Command::new(bin)
        .args(["bbo", "--from-ts", "1500", "--to-ts", "1510"])
        .arg(&seeded_lobz)
        .output()
        .unwrap();
    assert!(bbo_summary.status.success());
    let bbo_sum_out = String::from_utf8(bbo_summary.stdout).unwrap();
    assert!(
        bbo_sum_out.contains("events:     4"),
        "unexpected bbo summary:\n{bbo_sum_out}"
    );

    let bbo_ipc = dir.path().join("bbo.ipc");
    assert!(
        Command::new(bin)
            .args(["bbo", "--from-ts", "1500", "--to-ts", "1500", "-o"])
            .arg(&bbo_ipc)
            .arg(&seeded_lobz)
            .status()
            .unwrap()
            .success()
    );
    // noclobber on existing bbo output
    assert!(
        !Command::new(bin)
            .args(["bbo", "--from-ts", "1500", "--to-ts", "1500", "-o"])
            .arg(&bbo_ipc)
            .arg(&seeded_lobz)
            .output()
            .unwrap()
            .status
            .success()
    );
    let bbo_batches = read_ipc_all(&bbo_ipc);
    let bbo_got =
        arrow_select::concat::concat_batches(bbo_batches[0].schema_ref(), &bbo_batches).unwrap();
    let col_names: Vec<&str> = bbo_got
        .schema_ref()
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .collect();
    assert_eq!(
        col_names,
        vec![
            "ts",
            "is_bid",
            "price",
            "qty",
            "best_bid",
            "best_bid_qty",
            "best_ask",
            "best_ask_qty",
        ]
    );
    assert_eq!(bbo_got.num_rows(), 2);
    let bb = bbo_got
        .column(4)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let bbq = bbo_got
        .column(5)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let ba = bbo_got
        .column(6)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let baq = bbo_got
        .column(7)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    // Row 0 cancels bid 99.0 -> best_bid = 98.0 (qty 20.0), best_ask still 101.0 (qty 7.5)
    assert_eq!(bb.value(0), 98.0);
    assert_eq!(bbq.value(0), 20.0);
    assert_eq!(ba.value(0), 101.0);
    assert_eq!(baq.value(0), 7.5);
    // Row 1 cancels ask 101.0 -> best_ask = 102.0 (qty 25.0)
    assert_eq!(bb.value(1), 98.0);
    assert_eq!(ba.value(1), 102.0);
    assert_eq!(baq.value(1), 25.0);

    // `lobz salvage` on a truncated copy of `seeded.lobz`!
    let raw = std::fs::read(&seeded_lobz).unwrap();
    let trunc_path = dir.path().join("truncated.lobz");
    // Truncate to ~65% of file (mid-part) -> recovers prefix parts cleanly!
    std::fs::write(&trunc_path, &raw[..raw.len() * 65 / 100]).unwrap();
    let salvaged_path = dir.path().join("salvaged.lobz");
    let sal_out = Command::new(bin)
        .args(["salvage", "--workers", "2"])
        .arg(&trunc_path)
        .arg(&salvaged_path)
        .output()
        .unwrap();
    assert!(
        sal_out.status.success(),
        "salvage failed: {}",
        String::from_utf8_lossy(&sal_out.stderr)
    );
    let sal_stdout = String::from_utf8(sal_out.stdout).unwrap();
    assert!(
        sal_stdout.contains("was_intact:      no") && sal_stdout.contains("recovered_parts:"),
        "unexpected salvage output:\n{sal_stdout}"
    );
    // noclobber on existing salvage output
    assert!(
        !Command::new(bin)
            .args(["salvage"])
            .arg(&trunc_path)
            .arg(&salvaged_path)
            .output()
            .unwrap()
            .status
            .success()
    );
    // Verify salvaged file passes `lobz verify` and preserves `seeded:     yes`!
    assert!(
        Command::new(bin)
            .args(["verify"])
            .arg(&salvaged_path)
            .status()
            .unwrap()
            .success()
    );
    let sal_info = String::from_utf8(
        Command::new(bin)
            .args(["info"])
            .arg(&salvaged_path)
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    assert!(sal_info.contains("seeded:     yes"));

    // Failed salvage (garbage file) must NOT create output file!
    let bad_path = dir.path().join("garbage.lobz");
    let bad_out = dir.path().join("should_not_exist.lobz");
    std::fs::write(&bad_path, b"LOBZ\x01\x00\x00\x00broken").unwrap();
    assert!(
        !Command::new(bin)
            .args(["salvage"])
            .arg(&bad_path)
            .arg(&bad_out)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(!bad_out.exists());
}
