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
