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
}
