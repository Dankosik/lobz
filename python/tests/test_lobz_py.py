"""End-to-end tests for the lobz Python Arrow C Data Interface bindings."""

from __future__ import annotations

import ctypes
import gc
import struct
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import pytest

import lobz

try:
    import pyarrow as pa
except ImportError:  # pragma: no cover - optional in some environments
    pa = None  # type: ignore[assignment]

try:
    import duckdb
except ImportError:  # pragma: no cover - optional in some environments
    duckdb = None  # type: ignore[assignment]


REAL_T03_IPC = Path(
    "/Users/daniil/.gemini/antigravity/brain/"
    "94053158-38e7-42d1-b01b-c44245058a93/scratch/dl03-bench/inputs/t03.ipc"
)


def make_synthetic_l2(n_rows: int = 4000, *, with_constants: bool = True) -> pl.DataFrame:
    """Build a realistic synthetic L2 order-book update DataFrame."""
    base_ts = 1_700_000_000_000
    ts = [base_ts + (i // 8) * 10 for i in range(n_rows)]
    cts = [t + (i % 5) for i, t in enumerate(ts)]
    u = [100_000 + (i // 8) for i in range(n_rows)]
    seq = [500_000 + i for i in range(n_rows)]
    is_snapshot = [i < 16 for i in range(n_rows)]
    side = ["bid" if (i % 2 == 0) else "ask" for i in range(n_rows)]
    price = [
        round(100.00 - (i % 10) * 0.5, 2)
        if side[i] == "bid"
        else round(100.50 + (i % 10) * 0.5, 2)
        for i in range(n_rows)
    ]
    qty = [0.0 if (i % 17 == 0) else round(0.125 * ((i % 25) + 1), 3) for i in range(n_rows)]

    data: dict[str, object] = {
        "ts": pl.Series("ts", ts, dtype=pl.Datetime("ms", "UTC")),
        "cts": pl.Series("cts", cts, dtype=pl.Datetime("ms", "UTC")),
        "u": pl.Series("u", u, dtype=pl.Int64),
        "seq": pl.Series("seq", seq, dtype=pl.Int64),
        "is_snapshot": pl.Series("is_snapshot", is_snapshot, dtype=pl.Boolean),
        "side": pl.Series("side", side, dtype=pl.String),
        "price": pl.Series("price", price, dtype=pl.Float64),
        "qty": pl.Series("qty", qty, dtype=pl.Float64),
    }
    if with_constants:
        data["exchange"] = pl.Series("exchange", ["bybit"] * n_rows, dtype=pl.String)
        data["symbol"] = pl.Series("symbol", ["BTCUSDT"] * n_rows, dtype=pl.String)
    return pl.DataFrame(data)


def assert_f64_bit_exact(actual: pl.Series, expected: pl.Series) -> None:
    """Assert IEEE-754 bit-for-bit equality for two Float64 Series."""
    assert len(actual) == len(expected)
    for idx, (a, b) in enumerate(zip(actual.to_list(), expected.to_list(), strict=True)):
        a_bits = struct.pack("<d", a)
        b_bits = struct.pack("<d", b)
        assert a_bits == b_bits, f"f64 bit mismatch at row {idx}: {a!r} != {b!r}"


def from_arrow_to_df(stream: lobz.LobzStream) -> pl.DataFrame:
    """Consume a stream via pl.from_arrow (handles Polars 1.x DataFrame and 2.x Struct Series)."""
    res = pl.from_arrow(stream)
    if isinstance(res, pl.Series):
        return res.struct.unnest()
    assert isinstance(res, pl.DataFrame)
    return res


def test_full_roundtrip_blocked_and_single(tmp_path: Path) -> None:
    df = make_synthetic_l2(4000)

    # Multi-part blocked LOBZ
    blocked_path = tmp_path / "book.lobz"
    parts = lobz.pack(df, blocked_path, rows=1000, workers=2)
    assert len(parts) == 4
    assert sum(p["rows"] for p in parts) == len(df)
    assert all({"offset", "len", "rows", "min_ts", "max_ts"} == set(p) for p in parts)

    meta = lobz.info(blocked_path)
    assert meta["format"] == "blocked"
    assert meta["version"] == 1
    assert meta["total_rows"] == len(df)
    assert meta["total_bytes"] == blocked_path.stat().st_size
    assert meta["parts"] == parts
    assert [name for name, _ in meta["columns"]] == df.columns
    assert meta["min_ts"] == parts[0]["min_ts"]
    assert meta["max_ts"] == parts[-1]["max_ts"]

    verified = lobz.verify(blocked_path, workers=2)
    assert verified == meta

    # Polars DataFrame(...) and from_arrow(...)
    stream = lobz.scan(blocked_path, workers=2)
    assert stream.total_rows == len(df)
    assert stream.from_ts is None
    assert stream.to_ts is None
    assert stream.columns == meta["columns"]
    assert "LobzStream" in repr(stream)

    restored = pl.DataFrame(stream)
    assert restored.equals(df)
    assert_f64_bit_exact(restored["price"], df["price"])
    assert_f64_bit_exact(restored["qty"], df["qty"])

    # Stream object is reusable across multiple reads
    restored_via_from_arrow = from_arrow_to_df(stream)
    assert restored_via_from_arrow.equals(df)

    # Standalone single LOBP
    single_path = tmp_path / "book.lobp"
    single_parts = lobz.pack(df, str(single_path), rows=10_000, single=True)
    assert len(single_parts) == 1
    assert single_parts[0]["offset"] == 0
    single_meta = lobz.info(str(single_path))
    assert single_meta["format"] == "single"
    assert single_meta["version"] == 2
    assert single_meta["total_rows"] == len(df)
    assert lobz.verify(single_path) == single_meta
    assert pl.DataFrame(lobz.scan(single_path)).equals(df)

    fast_single = tmp_path / "book_fast.lobp"
    lobz.pack(df, fast_single, rows=10_000, single=True, fast=True)
    assert lobz.info(fast_single)["version"] == 1
    assert lobz.verify(fast_single) == lobz.info(fast_single)
    assert pl.DataFrame(lobz.scan(fast_single)).equals(df)

    # Fast 1-pass mode produces a 100% valid, lossless LOBZ v1 file
    fast_path = tmp_path / "book_fast.lobz"
    fast_parts = lobz.pack(df, fast_path, rows=1000, workers=2, fast=True)
    assert len(fast_parts) == 4
    assert lobz.verify(fast_path, workers=2)["total_rows"] == len(df)
    restored_fast = pl.DataFrame(lobz.scan(fast_path, workers=2))
    assert restored_fast.equals(df)
    assert_f64_bit_exact(restored_fast["price"], df["price"])
    assert_f64_bit_exact(restored_fast["qty"], df["qty"])


def test_minimal_boolean_side_and_int64_ts(tmp_path: Path) -> None:
    df = pl.DataFrame(
        {
            "ts": pl.Series([1000, 1000, 1005, 1010], dtype=pl.Int64),
            "side_is_bid": pl.Series([True, False, True, False], dtype=pl.Boolean),
            "price": pl.Series([50_000.25, 50_000.5, 50_000.0, 50_001.0], dtype=pl.Float64),
            "qty": pl.Series([1.5, 2.25, 0.0, 3.75], dtype=pl.Float64),
        }
    )
    out = tmp_path / "minimal.lobz"
    lobz.pack(df, out, rows=2)
    restored = pl.DataFrame(lobz.scan(out))
    assert restored.equals(df)
    assert_f64_bit_exact(restored["price"], df["price"])
    assert_f64_bit_exact(restored["qty"], df["qty"])


def test_time_range_slicing_and_empty_slice(tmp_path: Path) -> None:
    df = make_synthetic_l2(4000, with_constants=False)
    path = tmp_path / "sliced.lobz"
    parts = lobz.pack(df, path, rows=1000, workers=2)
    assert len(parts) == 4

    # Slice strictly inside parts[1]..parts[2]
    lo = parts[1]["min_ts"] + 100
    hi = parts[2]["max_ts"] - 100
    expected = df.filter(
        (pl.col("ts") >= datetime.fromtimestamp(lo / 1000, tz=timezone.utc))
        & (pl.col("ts") <= datetime.fromtimestamp(hi / 1000, tz=timezone.utc))
    )
    assert len(expected) > 0

    sliced_stream = lobz.scan(path, from_ts=lo, to_ts=hi, workers=2)
    assert sliced_stream.from_ts == lo
    assert sliced_stream.to_ts == hi
    got = pl.DataFrame(sliced_stream)
    assert got.equals(expected)
    assert_f64_bit_exact(got["price"], expected["price"])
    assert_f64_bit_exact(got["qty"], expected["qty"])

    # One-sided bounds
    got_from = pl.DataFrame(lobz.scan(path, from_ts=parts[3]["min_ts"]))
    expected_from = df.filter(
        pl.col("ts") >= datetime.fromtimestamp(parts[3]["min_ts"] / 1000, tz=timezone.utc)
    )
    assert got_from.equals(expected_from)

    got_to = pl.DataFrame(lobz.scan(path, to_ts=parts[0]["max_ts"]))
    expected_to = df.filter(
        pl.col("ts") <= datetime.fromtimestamp(parts[0]["max_ts"] / 1000, tz=timezone.utc)
    )
    assert got_to.equals(expected_to)

    # Non-overlapping slice -> 0 rows with intact schema
    empty_df = pl.DataFrame(lobz.scan(path, from_ts=parts[-1]["max_ts"] + 10_000))
    assert empty_df.height == 0
    assert empty_df.schema == df.schema

    # Single-part LOBP slicing
    single_path = tmp_path / "sliced.lobp"
    lobz.pack(df, single_path, rows=10_000, single=True)
    assert pl.DataFrame(lobz.scan(single_path, from_ts=lo, to_ts=hi)).equals(expected)
    empty_single = pl.DataFrame(lobz.scan(single_path, to_ts=parts[0]["min_ts"] - 1))
    assert empty_single.height == 0
    assert empty_single.schema == df.schema


@pytest.mark.skipif(pa is None, reason="pyarrow not installed")
def test_pyarrow_interop_and_stream_repack(tmp_path: Path) -> None:
    assert pa is not None
    df = make_synthetic_l2(2500)
    tbl = df.to_arrow()
    # Cast string_view / large_string columns to standard Arrow string to test zero-copy Utf8 path
    target_fields = [
        pa.field(f.name, pa.string(), nullable=f.nullable)
        if (pa.types.is_string_view(f.type) or pa.types.is_large_string(f.type))
        else f
        for f in tbl.schema
    ]
    tbl_utf8 = tbl.cast(pa.schema(target_fields))

    # Pack from PyArrow Table
    path1 = tmp_path / "from_pa_table.lobz"
    lobz.pack(tbl_utf8, path1, rows=800, workers=2)

    # Pack from PyArrow RecordBatchReader
    path2 = tmp_path / "from_pa_rbr.lobz"
    rbr = pa.RecordBatchReader.from_batches(tbl_utf8.schema, tbl_utf8.to_batches(max_chunksize=500))
    lobz.pack(rbr, path2, rows=800, workers=2)

    # Read back via PyArrow RecordBatchReader.from_stream
    got1 = pa.RecordBatchReader.from_stream(lobz.scan(path1, workers=2)).read_all()
    got2 = pa.table(lobz.scan(path2))
    assert got1.equals(tbl_utf8)
    assert got2.equals(tbl_utf8)

    # Pack directly from lobz.scan(...) -> lobz.pack(...) without materializing in Python
    path3 = tmp_path / "repacked.lobz"
    lobz.pack(lobz.scan(path1), path3, rows=1250)
    got3 = pa.RecordBatchReader.from_stream(lobz.scan(path3)).read_all()
    assert got3.equals(tbl_utf8)

    # LargeUtf8 input normalization
    large_fields = [
        pa.field(f.name, pa.large_string(), nullable=f.nullable)
        if pa.types.is_string(f.type)
        else f
        for f in tbl_utf8.schema
    ]
    tbl_large = tbl_utf8.cast(pa.schema(large_fields))
    path4 = tmp_path / "from_large_utf8.lobz"
    lobz.pack(tbl_large, path4, rows=1000)
    assert pa.table(lobz.scan(path4)).equals(tbl_utf8)


@pytest.mark.skipif(duckdb is None, reason="duckdb not installed")
def test_duckdb_interop(tmp_path: Path) -> None:
    assert duckdb is not None
    df = make_synthetic_l2(3000, with_constants=False)
    path = tmp_path / "duck.lobz"
    lobz.pack(df, path, rows=750)

    con = duckdb.connect()
    stream = lobz.scan(path)
    counts = dict(con.sql("SELECT side, count(*) FROM stream GROUP BY side").fetchall())
    assert counts == {"bid": 1500, "ask": 1500}

    # Early-stop query (LIMIT 5) exercises mid-stream consumer drop & thread cancellation
    limited = con.sql("SELECT ts, side, price, qty FROM stream LIMIT 5").fetchall()
    assert len(limited) == 5

    # Pack directly from a DuckDB relation
    rel = con.sql(
        """
        SELECT
            (1000 + i)::BIGINT AS ts,
            CASE WHEN i % 2 = 0 THEN 'bid' ELSE 'ask' END AS side,
            (100.0 + (i % 5) * 0.25)::DOUBLE AS price,
            (1.0 + (i % 3) * 0.5)::DOUBLE AS qty
        FROM range(200) t(i)
        """
    )
    duck_out = tmp_path / "from_duck.lobz"
    parts = lobz.pack(rel, duck_out, rows=100)
    assert len(parts) == 2
    back_stream = lobz.scan(duck_out)
    assert con.sql("SELECT count(*), min(ts), max(ts) FROM back_stream").fetchall() == [
        (200, 1000, 1199)
    ]


def test_error_handling_and_atomic_write(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.lobz"
    with pytest.raises(FileNotFoundError):
        lobz.info(missing)
    with pytest.raises(FileNotFoundError):
        lobz.verify(missing)
    with pytest.raises(FileNotFoundError):
        lobz.scan(missing)

    df = make_synthetic_l2(2000, with_constants=False)
    valid = tmp_path / "valid.lobz"
    parts = lobz.pack(df, valid, rows=500)
    assert len(parts) == 4
    orig_bytes = valid.read_bytes()

    # Invalid options rejected eagerly
    with pytest.raises(ValueError, match="workers"):
        lobz.scan(valid, workers=0)
    with pytest.raises(ValueError, match="rows"):
        lobz.info(valid, rows=0)
    with pytest.raises(ValueError, match="max_bytes"):
        lobz.verify(valid, max_bytes=0)
    with pytest.raises(ValueError, match="from_ts"):
        lobz.scan(valid, from_ts=200, to_ts=100)
    with pytest.raises(ValueError, match="workers"):
        lobz.pack(df, valid, workers=0)

    # Atomic failure must NOT clobber existing target or leave stray temp files
    bad_df = pl.DataFrame({"x": [1, 2, 3]})
    with pytest.raises(ValueError):
        lobz.pack(bad_df, valid)
    assert valid.read_bytes() == orig_bytes
    assert list(tmp_path.iterdir()) == [valid]

    # Empty table rejected
    empty_df = df.head(0)
    with pytest.raises(ValueError, match="empty"):
        lobz.pack(empty_df, tmp_path / "empty.lobz")

    # Nulls in string (Utf8View) or float columns rejected cleanly
    null_side_df = df.head(10).with_columns(
        pl.when(pl.int_range(0, 10) == 3).then(None).otherwise(pl.col("side")).alias("side")
    )
    with pytest.raises(ValueError, match="null"):
        lobz.pack(null_side_df, tmp_path / "null_side.lobz")

    null_price_df = df.head(10).with_columns(
        pl.when(pl.int_range(0, 10) == 2).then(None).otherwise(pl.col("price")).alias("price")
    )
    with pytest.raises(ValueError, match="null"):
        lobz.pack(null_price_df, tmp_path / "null_price.lobz")

    # Missing parent directory raises FileNotFoundError (OSError)
    with pytest.raises(FileNotFoundError):
        lobz.pack(df.head(10), tmp_path / "no_such_dir" / "out.lobz")

    # Non-Arrow object rejected with TypeError
    with pytest.raises(TypeError, match="__arrow_c_stream__"):
        lobz.pack({"not": "arrow"}, tmp_path / "nope.lobz")

    # Corrupt header rejected immediately by info/scan/verify
    bad_magic = tmp_path / "bad_magic.lobz"
    bad_magic.write_bytes(b"NOPE1234567890")
    with pytest.raises(ValueError):
        lobz.info(bad_magic)
    with pytest.raises(ValueError):
        lobz.scan(bad_magic)
    with pytest.raises(ValueError):
        lobz.verify(bad_magic)

    # Corrupt payload in part 2 (after part 1): info succeeds, verify & scan fail
    corrupt_part2 = tmp_path / "corrupt_part2.lobz"
    mutated = bytearray(orig_bytes)
    flip_idx = parts[1]["offset"] + parts[1]["len"] // 2
    mutated[flip_idx] ^= 0xFF
    corrupt_part2.write_bytes(bytes(mutated))

    assert lobz.info(corrupt_part2)["total_rows"] == len(df)
    with pytest.raises(ValueError, match="checksum|corrupt"):
        lobz.verify(corrupt_part2)
    with pytest.raises(Exception, match="checksum|corrupt"):
        pl.DataFrame(lobz.scan(corrupt_part2))


def test_capsule_lifetime_safety_and_requested_schema(tmp_path: Path) -> None:
    df = make_synthetic_l2(3000, with_constants=False)
    path = tmp_path / "capsules.lobz"
    lobz.pack(df, path, rows=500)
    stream = lobz.scan(path, workers=2)

    # 1. Repeated unconsumed schema capsules GC cleanly without leaks/crashes
    for _ in range(200):
        cap = stream.__arrow_c_schema__()
        assert cap is not None
        del cap
    gc.collect()

    # 2. Repeated unconsumed stream capsules GC cleanly (lazy thread start -> zero threads spawned)
    for _ in range(100):
        cap = stream.__arrow_c_stream__()
        assert cap is not None
        del cap
    gc.collect()

    # 3. Early stop mid-stream with PyArrow RecordBatchReader (must not deadlock on Drop)
    if pa is not None:
        rbr = pa.RecordBatchReader.from_stream(stream)
        first_batch = rbr.read_next_batch()
        assert first_batch.num_rows == 500
        del first_batch
        del rbr
        gc.collect()

    # 4. requested_schema exact match succeeds; mismatch raises NotImplementedError
    same_schema_cap = stream.__arrow_c_schema__()
    cap_ok = stream.__arrow_c_stream__(requested_schema=same_schema_cap)
    del cap_ok
    del same_schema_cap

    if pa is not None:
        other_schema = pa.schema([("ts", pa.int32())])
        with pytest.raises(NotImplementedError):
            stream.__arrow_c_stream__(requested_schema=other_schema.__arrow_c_schema__())

    with pytest.raises(TypeError):
        stream.__arrow_c_stream__(requested_schema="not_a_capsule")

    # Wrong-named capsule rejected
    pycapsule_new = ctypes.pythonapi.PyCapsule_New
    pycapsule_new.restype = ctypes.py_object
    pycapsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    dummy_val = ctypes.c_int(42)
    wrong_cap = pycapsule_new(ctypes.byref(dummy_val), b"wrong_name", None)
    with pytest.raises(ValueError, match="arrow_schema"):
        stream.__arrow_c_stream__(requested_schema=wrong_cap)

    class BadStreamObj:
        def __arrow_c_stream__(self, requested_schema=None):
            return wrong_cap

    with pytest.raises(ValueError, match="arrow_array_stream"):
        lobz.pack(BadStreamObj(), tmp_path / "bad_cap.lobz")

    # 5. Passing an already-consumed stream capsule raises ValueError cleanly (no double-free)
    one_shot_capsule = stream.__arrow_c_stream__()

    class OneShotStream:
        def __arrow_c_stream__(self, requested_schema=None):
            return one_shot_capsule

    out1 = tmp_path / "once.lobz"
    lobz.pack(OneShotStream(), out1, rows=1500)
    assert lobz.info(out1)["total_rows"] == len(df)
    with pytest.raises(ValueError, match="already released|failed to import"):
        lobz.pack(OneShotStream(), tmp_path / "twice.lobz")
    del one_shot_capsule
    gc.collect()


def test_gil_released_concurrent_threads(tmp_path: Path) -> None:
    df = make_synthetic_l2(2000, with_constants=False)
    path = tmp_path / "concurrent.lobz"
    lobz.pack(df, path, rows=500)

    def read_once(_: int) -> int:
        return pl.DataFrame(lobz.scan(path)).height

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(read_once, range(8)))
    assert results == [len(df)] * 8


@pytest.mark.skipif(not REAL_T03_IPC.exists(), reason="real t03.ipc fixture not present")
def test_real_t03_ipc_roundtrip_and_slice(tmp_path: Path) -> None:
    # Read real market data from t03.ipc (5.85M rows)
    df = pl.read_ipc(REAL_T03_IPC)
    assert df.height > 1_000_000

    out = tmp_path / "t03.lobz"
    parts = lobz.pack(df, out, rows=524_288, workers=4)
    assert sum(p["rows"] for p in parts) == df.height

    meta = lobz.info(out)
    assert meta["format"] == "blocked"
    assert meta["total_rows"] == df.height
    assert meta["parts"] == parts

    # Full zero-copy scan into Polars
    restored = pl.DataFrame(lobz.scan(out, workers=4))
    assert restored.equals(df)

    # Bit-exact f64 check on price & qty (exact IEEE-754 bits via reinterpret to i64)
    assert (
        restored["price"].reinterpret(signed=True) == df["price"].reinterpret(signed=True)
    ).all()
    assert (restored["qty"].reinterpret(signed=True) == df["qty"].reinterpret(signed=True)).all()

    # 1% time-range slice in the middle of the archive
    span = meta["max_ts"] - meta["min_ts"]
    lo = meta["min_ts"] + span // 2
    hi = lo + max(1, span // 100)
    sliced = pl.DataFrame(lobz.scan(out, from_ts=lo, to_ts=hi, workers=4))
    expected_slice = df.filter(
        (pl.col("ts") >= datetime.fromtimestamp(lo / 1000, tz=timezone.utc))
        & (pl.col("ts") <= datetime.fromtimestamp(hi / 1000, tz=timezone.utc))
    )
    assert sliced.equals(expected_slice)
    assert (
        sliced["price"].reinterpret(signed=True)
        == expected_slice["price"].reinterpret(signed=True)
    ).all()
    assert (
        sliced["qty"].reinterpret(signed=True) == expected_slice["qty"].reinterpret(signed=True)
    ).all()


def test_string_view_and_large_utf8_fast_paths_and_slices(tmp_path: Path) -> None:
    # Exercise inline constant (<=12B), buffered constant (>12B), 3-byte inline `side`,
    # and sliced StringViewArray / LargeStringArray with non-zero base offsets.
    n = 600
    base = make_synthetic_l2(n, with_constants=True).with_columns(
        pl.lit("hyperliquid-perpetual-exchange").alias("venue_long")
    )
    sliced_df = base.slice(17, 250)

    p_view = tmp_path / "sliced_view.lobz"
    lobz.pack(sliced_df, p_view, rows=100, workers=2)
    got_view = pl.DataFrame(lobz.scan(p_view, workers=2))
    assert got_view.equals(sliced_df)
    assert lobz.verify(p_view, workers=2)["total_rows"] == len(sliced_df)

    if pa is not None:
        tbl = base.to_arrow()
        large_fields = [
            pa.field(f.name, pa.large_string(), nullable=f.nullable)
            if (pa.types.is_string_view(f.type) or pa.types.is_string(f.type))
            else f
            for f in tbl.schema
        ]
        sliced_large = tbl.cast(pa.schema(large_fields)).slice(17, 250)
        p_large = tmp_path / "sliced_large.lobz"
        lobz.pack(sliced_large, p_large, rows=100, workers=2)
        got_large = pl.DataFrame(lobz.scan(p_large, workers=2))
        assert got_large.equals(sliced_df)


def test_multi_symbol_pack_info_and_symbol_scan(tmp_path: Path) -> None:
    rows_ts: list[int] = []
    rows_exch: list[str] = []
    rows_sym: list[str] = []
    rows_snap: list[bool] = []
    rows_side: list[str] = []
    rows_price: list[float] = []
    rows_qty: list[float] = []

    for f in range(40):
        t = 1_700_000_000_000 + f * 100
        # Periodic top-5 snapshot for BTC-USDT (Snapshot-Diff path)
        for lvl in range(5):
            rows_ts.append(t)
            rows_exch.append("binance")
            rows_sym.append("BTC-USDT")
            rows_snap.append(True)
            rows_side.append("bid")
            rows_price.append(90_000.0 - lvl * 0.5)
            rows_qty.append(1.5 + (lvl % 3) * 0.25 if f % 3 != 0 or lvl != 0 else 2.25)
        for lvl in range(5):
            rows_ts.append(t)
            rows_exch.append("binance")
            rows_sym.append("BTC-USDT")
            rows_snap.append(True)
            rows_side.append("ask")
            rows_price.append(90_000.5 + lvl * 0.5)
            rows_qty.append(2.0 + lvl * 0.1)
        # Delta feed for ETH-USDT
        rows_ts.extend([t + 10, t + 10])
        rows_exch.extend(["okx", "okx"])
        rows_sym.extend(["ETH-USDT", "ETH-USDT"])
        rows_snap.extend([f == 0, f == 0])
        rows_side.extend(["bid", "ask"])
        rows_price.extend([3200.0 + (f % 4) * 0.05, 3200.5 + (f % 3) * 0.05])
        rows_qty.extend([0.0 if f % 4 == 3 else 10.5, 8.25])
        # 12-decimal meme coin for PEPE-USDT
        rows_ts.extend([t + 20, t + 20])
        rows_exch.extend(["kraken", "kraken"])
        rows_sym.extend(["PEPE-USDT", "PEPE-USDT"])
        rows_snap.extend([f == 0, f == 0])
        rows_side.extend(["bid", "ask"])
        rows_price.extend(
            [0.000000009120 + (f % 3) * 1e-12, 0.000000009130 + (f % 2) * 1e-12]
        )
        rows_qty.extend([1_000_000.0, 2_000_000.0])

    df = pl.DataFrame(
        {
            "ts": pl.Series(rows_ts, dtype=pl.Int64),
            "exchange": pl.Series(rows_exch, dtype=pl.String),
            "symbol": pl.Series(rows_sym, dtype=pl.String),
            "is_snapshot": pl.Series(rows_snap, dtype=pl.Boolean),
            "side": pl.Series(rows_side, dtype=pl.String),
            "price": pl.Series(rows_price, dtype=pl.Float64),
            "qty": pl.Series(rows_qty, dtype=pl.Float64),
        }
    )

    out = tmp_path / "multi.lobz"
    lobz.pack(df, out, rows=200, workers=2)
    meta = lobz.info(out)
    assert meta["symbols"] == ["BTC-USDT", "ETH-USDT", "PEPE-USDT"]
    assert lobz.verify(out)["symbols"] == ["BTC-USDT", "ETH-USDT", "PEPE-USDT"]

    full = pl.DataFrame(lobz.scan(out, workers=2))
    assert full.equals(df)

    # Filter by symbol + time range
    lo = 1_700_000_000_500
    hi = 1_700_000_002_500
    stream = lobz.scan(out, from_ts=lo, to_ts=hi, symbol="PEPE-USDT", workers=2)
    assert stream.symbol == "PEPE-USDT"
    assert stream.symbols == ["BTC-USDT", "ETH-USDT", "PEPE-USDT"]
    got_pepe = pl.DataFrame(stream)
    exp_pepe = df.filter(
        (pl.col("symbol") == "PEPE-USDT") & (pl.col("ts") >= lo) & (pl.col("ts") <= hi)
    )
    assert got_pepe.equals(exp_pepe)

    # Unknown symbol yields 0 rows with intact schema
    empty_df = pl.DataFrame(lobz.scan(out, symbol="DOGE-USDT"))
    assert empty_df.height == 0
    assert empty_df.schema == df.schema

    # Filtering by symbol on a file with no `symbol` column raises ValueError
    no_sym_path = tmp_path / "no_sym.lobz"
    lobz.pack(make_synthetic_l2(100, with_constants=False), no_sym_path)
    with pytest.raises(ValueError, match="no `symbol` column"):
        lobz.scan(no_sym_path, symbol="BTC-USDT")


def test_decimal128_and_integer_tick_columns_roundtrip(tmp_path: Path) -> None:
    from decimal import Decimal

    dec_df = pl.DataFrame(
        {
            "ts": pl.Series([100, 100, 200, 200], dtype=pl.Int64),
            "side": pl.Series(["bid", "ask", "bid", "ask"], dtype=pl.String),
            "price": pl.Series(
                [Decimal("90000.00000001"), Decimal("90000.00000005"), Decimal("90000.00000002"), Decimal("90000.00000009")],
                dtype=pl.Decimal(20, 8),
            ),
            "qty": pl.Series(
                [Decimal("12.345678901234"), Decimal("0.000000000001"), Decimal("0.000000000000"), Decimal("999.999999999999")],
                dtype=pl.Decimal(24, 12),
            ),
        }
    )
    dec_path = tmp_path / "decimal.lobz"
    lobz.pack(dec_df, dec_path)
    assert lobz.verify(dec_path)["total_rows"] == 4
    restored_dec = pl.DataFrame(lobz.scan(dec_path))
    assert restored_dec.equals(dec_df)

    int_df = pl.DataFrame(
        {
            "ts": pl.Series([10, 10, 20, 20], dtype=pl.Int64),
            "side_is_bid": pl.Series([True, False, True, False], dtype=pl.Boolean),
            "price": pl.Series([500_000, 500_010, 499_995, 500_020], dtype=pl.Int64),
            "qty": pl.Series([100, 250, 0, 999_999_999_999], dtype=pl.UInt64),
        }
    )
    int_path = tmp_path / "int_ticks.lobz"
    lobz.pack(int_df, int_path)
    restored_int = pl.DataFrame(lobz.scan(int_path))
    assert restored_int.equals(int_df)
