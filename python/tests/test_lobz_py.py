"""End-to-end tests for the lobz Python Arrow C Data Interface bindings."""

from __future__ import annotations

import ctypes
import gc
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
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


_TEST_IPC_ENV = os.environ.get("LOBZ_TEST_IPC")
REAL_T03_IPC = Path(_TEST_IPC_ENV) if _TEST_IPC_ENV else None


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
    assert lobz.__version__ == "1.0.0"
    assert meta["format"] == "blocked"
    assert meta["version"] == 1
    assert meta["total_rows"] == len(df)
    assert meta["total_bytes"] == blocked_path.stat().st_size
    assert meta["parts"] == parts
    assert [name for name, _ in meta["columns"]] == df.columns
    assert meta["min_ts"] == parts[0]["min_ts"]
    assert meta["max_ts"] == parts[-1]["max_ts"]
    assert meta["seeded"] is False

    verified = lobz.verify(blocked_path, workers=2)
    assert verified == meta

    # Polars DataFrame(...) and from_arrow(...)
    stream = lobz.scan(blocked_path, workers=2)
    assert stream.total_rows == len(df)
    assert stream.from_ts is None
    assert stream.to_ts is None
    assert stream.columns == meta["columns"]
    assert stream.seeded is False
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


@pytest.mark.skipif(
    REAL_T03_IPC is None or not REAL_T03_IPC.exists(),
    reason="LOBZ_TEST_IPC not set or fixture not present",
)
def test_real_t03_ipc_roundtrip_and_slice(tmp_path: Path) -> None:
    assert REAL_T03_IPC is not None
    # Read real market data from LOBZ_TEST_IPC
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



def _assert_nullable_f64_bit_exact(actual: pl.Series, expected: pl.Series) -> None:
    """Assert bit-exact equality for nullable Float64 Series (including null positions)."""
    assert len(actual) == len(expected)
    for idx, (a, b) in enumerate(zip(actual.to_list(), expected.to_list(), strict=True)):
        if a is None or b is None:
            assert a is None and b is None, f"null mismatch at row {idx}: {a!r} != {b!r}"
        else:
            assert struct.pack("<d", a) == struct.pack("<d", b), (
                f"f64 bit mismatch at row {idx}: {a!r} != {b!r}"
            )


def _assert_nullable_f32_bit_exact(actual: pl.Series, expected: pl.Series) -> None:
    """Assert bit-exact equality for nullable Float32 Series (including null positions)."""
    assert len(actual) == len(expected)
    for idx, (a, b) in enumerate(zip(actual.to_list(), expected.to_list(), strict=True)):
        if a is None or b is None:
            assert a is None and b is None, f"null mismatch at row {idx}: {a!r} != {b!r}"
        else:
            assert struct.pack("<f", a) == struct.pack("<f", b), (
                f"f32 bit mismatch at row {idx}: {a!r} != {b!r}"
            )


def _replay_reference_book(
    rows: list[tuple[int, bool, bool, float, float]],
) -> tuple[list[dict[str, object]], list[tuple[float, float]], list[tuple[float, float]]]:
    """Naive full-prefix L2 book reference over (ts, is_snapshot, is_bid, price, qty)."""
    bids: dict[float, float] = {}
    asks: dict[float, float] = {}
    last_frame_key: tuple[int, bool] | None = None
    out: list[dict[str, object]] = []
    for ts, is_snap, is_bid, price, qty in rows:
        key = (ts, is_snap)
        if is_snap and last_frame_key != key:
            bids.clear()
            asks.clear()
        last_frame_key = key
        side_map = bids if is_bid else asks
        if qty == 0.0:
            side_map.pop(price, None)
        else:
            side_map[price] = qty
        best_bid = max(bids) if bids else None
        best_bid_qty = bids[best_bid] if best_bid is not None else None
        best_ask = min(asks) if asks else None
        best_ask_qty = asks[best_ask] if best_ask is not None else None
        out.append(
            {
                "ts": ts,
                "is_bid": is_bid,
                "price": price,
                "qty": qty,
                "best_bid": best_bid,
                "best_bid_qty": best_bid_qty,
                "best_ask": best_ask,
                "best_ask_qty": best_ask_qty,
            }
        )
    return out, sorted(bids.items()), sorted(asks.items())


def test_side_columns_and_nullable_optional_core_roundtrip(tmp_path: Path) -> None:
    n = 420
    base_ts = 1_700_000_000_000
    ts = [base_ts + (i // 6) * 25 for i in range(n)]
    cts = [None if i % 7 == 0 else t + (i % 5) for i, t in enumerate(ts)]
    u = [None if i % 11 == 0 else 10_000 + (i // 6) for i in range(n)]
    seq = [None if i % 13 == 0 else 900_000 + i for i in range(n)]
    is_snapshot = [
        None if i % 19 == 0 else (i < 12) for i in range(n)
    ]
    side = ["bid" if i % 2 == 0 else "ask" for i in range(n)]
    price = [
        round(4200.00 - (i % 8) * 0.25, 2)
        if side[i] == "bid"
        else round(4200.25 + (i % 8) * 0.25, 2)
        for i in range(n)
    ]
    qty = [0.0 if i % 17 == 0 else round(1.25 * ((i % 15) + 1), 2) for i in range(n)]

    col_i8 = [None if i % 9 == 0 else (-128 if i % 3 == 0 else (127 if i % 3 == 1 else (i % 50) - 25)) for i in range(n)]
    col_i16 = [None if i % 10 == 0 else (-32768 if i == 1 else (i * 17) - 3000) for i in range(n)]
    col_i32 = [None if i % 12 == 0 else (i * 100_003 - 10_000_000) for i in range(n)]
    col_i64 = [None if i % 14 == 0 else (-(1 << 50) + i * 987_654_321) for i in range(n)]
    col_u8 = [None if i % 8 == 0 else (i * 7) % 256 for i in range(n)]
    col_u16 = [None if i % 15 == 0 else (i * 131) % 65536 for i in range(n)]
    col_u32 = [None if i % 16 == 0 else (1 << 31) + i * 997 for i in range(n)]
    col_u64 = [None if i % 18 == 0 else (1 << 63) + i * 1_000_003 for i in range(n)]
    col_f32 = [
        None if i % 11 == 0 else float(struct.unpack("<f", struct.pack("<f", (i - 100) * 0.125))[0])
        for i in range(n)
    ]
    col_f64 = [None if i % 13 == 0 else (i - 200) * 0.03125 for i in range(n)]
    col_bool = [None if i % 7 == 0 else (i % 3 == 0) for i in range(n)]
    col_dec = [
        None if i % 9 == 0 else Decimal(f"{(i - 210) * 123456}.{(i * 7919) % 1_000_000:06d}")
        for i in range(n)
    ]
    col_str = [
        None
        if i % 6 == 0
        else (
            ""
            if i % 6 == 1
            else (f"s{i % 9}" if i % 6 == 2 else f"long-side-string-payload-value-{i:04d}")
        )
        for i in range(n)
    ]
    col_bin = [
        None
        if i % 5 == 0
        else (
            b""
            if i % 5 == 1
            else (
                bytes([0, i % 256, 255])
                if i % 5 == 2
                else (b"\xde\xad\xbe\xef" * 4 + bytes([i % 256]))
            )
        )
        for i in range(n)
    ]
    col_ts_ns = [
        None if i % 8 == 0 else (base_ts * 1_000_000 + i * 1_234_567) for i in range(n)
    ]
    orders = [1 + (i % 35) for i in range(n)]

    df = pl.DataFrame(
        {
            "ts": pl.Series("ts", ts, dtype=pl.Datetime("ms", "UTC")),
            "cts": pl.Series("cts", cts, dtype=pl.Datetime("ms", "UTC")),
            "u": pl.Series("u", u, dtype=pl.Int64),
            "seq": pl.Series("seq", seq, dtype=pl.Int64),
            "is_snapshot": pl.Series("is_snapshot", is_snapshot, dtype=pl.Boolean),
            "exchange": pl.Series("exchange", ["cme"] * n, dtype=pl.String),
            "symbol": pl.Series("symbol", ["ESZ5"] * n, dtype=pl.String),
            "side": pl.Series("side", side, dtype=pl.String),
            "price": pl.Series("price", price, dtype=pl.Float64),
            "qty": pl.Series("qty", qty, dtype=pl.Float64),
            "orders": pl.Series("orders", orders, dtype=pl.Int64),
            "col_i8": pl.Series("col_i8", col_i8, dtype=pl.Int8),
            "col_i16": pl.Series("col_i16", col_i16, dtype=pl.Int16),
            "col_i32": pl.Series("col_i32", col_i32, dtype=pl.Int32),
            "col_i64": pl.Series("col_i64", col_i64, dtype=pl.Int64),
            "col_u8": pl.Series("col_u8", col_u8, dtype=pl.UInt8),
            "col_u16": pl.Series("col_u16", col_u16, dtype=pl.UInt16),
            "col_u32": pl.Series("col_u32", col_u32, dtype=pl.UInt32),
            "col_u64": pl.Series("col_u64", col_u64, dtype=pl.UInt64),
            "col_f32": pl.Series("col_f32", col_f32, dtype=pl.Float32),
            "col_f64": pl.Series("col_f64", col_f64, dtype=pl.Float64),
            "col_bool": pl.Series("col_bool", col_bool, dtype=pl.Boolean),
            "col_dec": pl.Series("col_dec", col_dec, dtype=pl.Decimal(20, 6)),
            "col_str": pl.Series("col_str", col_str, dtype=pl.String),
            "col_bin": pl.Series("col_bin", col_bin, dtype=pl.Binary),
            "col_ts_ns": pl.Series("col_ts_ns", col_ts_ns, dtype=pl.Datetime("ns", "UTC")),
        }
    )

    path = tmp_path / "side_cols.lobz"
    parts = lobz.pack(df, path, rows=200, workers=2)
    assert len(parts) == 3
    verified = lobz.verify(path, workers=2)
    assert verified["total_rows"] == n

    # Polars roundtrip (full + sliced)
    restored = pl.DataFrame(lobz.scan(path, workers=2))
    assert restored.equals(df, null_equal=True)
    assert_f64_bit_exact(restored["price"], df["price"])
    assert_f64_bit_exact(restored["qty"], df["qty"])
    _assert_nullable_f32_bit_exact(restored["col_f32"], df["col_f32"])
    _assert_nullable_f64_bit_exact(restored["col_f64"], df["col_f64"])

    lo = parts[1]["min_ts"]
    hi = parts[1]["max_ts"]
    sliced = pl.DataFrame(lobz.scan(path, from_ts=lo, to_ts=hi, workers=2))
    expected_slice = df.filter(
        (pl.col("ts") >= datetime.fromtimestamp(lo / 1000, tz=timezone.utc))
        & (pl.col("ts") <= datetime.fromtimestamp(hi / 1000, tz=timezone.utc))
    )
    assert sliced.equals(expected_slice, null_equal=True)

    # PyArrow interop: read back + normalize LargeBinary/BinaryView/LargeUtf8/Utf8View with nulls & non-zero slice
    if pa is not None:
        pa_restored = pa.RecordBatchReader.from_stream(lobz.scan(path, workers=2)).read_all()
        assert pa_restored.num_rows == n
        assert pa_restored.column("col_bin").type == pa.binary()
        assert pa_restored.column("col_str").type == pa.string()
        assert pa_restored.column("col_bin").null_count == df["col_bin"].null_count()
        assert pa_restored.column("col_str").null_count == df["col_str"].null_count()
        assert pa_restored.column("orders").to_pylist() == orders

        # Explicit PyArrow table with LargeBinary, BinaryView, LargeUtf8, Utf8View, sliced at offset 17
        pa_tbl = pa.table(
            {
                "ts": pa.array([1000 + i for i in range(120)], type=pa.int64()),
                "side": pa.array(
                    ["bid" if i % 2 == 0 else "ask" for i in range(120)],
                    type=pa.large_string(),
                ),
                "price": pa.array([100.0 + (i % 5) * 0.5 for i in range(120)], type=pa.float64()),
                "qty": pa.array([1.0 + (i % 3) for i in range(120)], type=pa.float64()),
                "orders": pa.array([i + 1 for i in range(120)], type=pa.int64()),
                "large_str": pa.array(
                    [None if i % 4 == 0 else f"large-utf8-{i:03d}" for i in range(120)],
                    type=pa.large_string(),
                ),
                "view_str": pa.array(
                    [None if i % 5 == 0 else f"view-utf8-long-payload-{i:03d}" for i in range(120)],
                    type=pa.string_view(),
                ),
                "large_bin": pa.array(
                    [None if i % 6 == 0 else bytes([i % 256]) * ((i % 20) + 1) for i in range(120)],
                    type=pa.large_binary(),
                ),
                "view_bin": pa.array(
                    [None if i % 7 == 0 else (b"\x01\x02" * ((i % 10) + 1)) for i in range(120)],
                    type=pa.binary_view(),
                ),
                "inline_bin": pa.array(
                    [bytes([i % 256, (i * 3) % 256]) for i in range(120)],
                    type=pa.binary_view(),
                ),
            }
        ).slice(17, 90)
        pa_path = tmp_path / "pa_norm_side.lobz"
        lobz.pack(pa_tbl, pa_path, rows=40, workers=2)
        got_pa = pa.RecordBatchReader.from_stream(lobz.scan(pa_path, workers=2)).read_all()
        assert got_pa.num_rows == 90
        for col_name in ("large_str", "view_str"):
            assert got_pa.column(col_name).type == pa.string()
            assert got_pa.column(col_name).to_pylist() == pa_tbl.column(col_name).to_pylist()
        for col_name in ("large_bin", "view_bin", "inline_bin"):
            assert got_pa.column(col_name).type == pa.binary()
            assert got_pa.column(col_name).to_pylist() == pa_tbl.column(col_name).to_pylist()

    # DuckDB interop over side columns & nullable core columns
    if duckdb is not None:
        con = duckdb.connect()
        scan_stream = lobz.scan(path)
        res = con.sql(
            """
            SELECT
                count(*),
                sum(orders),
                count(cts),
                count(is_snapshot),
                count(col_str),
                count(col_bin)
            FROM scan_stream
            """
        ).fetchall()[0]
        assert res == (
            n,
            sum(orders),
            n - df["cts"].null_count(),
            n - df["is_snapshot"].null_count(),
            n - df["col_str"].null_count(),
            n - df["col_bin"].null_count(),
        )


def test_negative_prices_and_wide_price_span_bit_exact(tmp_path: Path) -> None:
    # 1. Negative prices (calendar spreads crossing 0.0)
    n_neg = 240
    neg_ts = [1_700_100_000_000 + (i // 4) * 50 for i in range(n_neg)]
    neg_snap = [i < 4 for i in range(n_neg)]
    neg_is_bid = [i % 2 == 0 for i in range(n_neg)]
    # Bids strictly below asks across negative, zero, and positive spread quotes
    neg_prices = [
        round(-12.75 + (i % 15) * 0.25, 2)
        if neg_is_bid[i]
        else round(-12.50 + (i % 15) * 0.25, 2)
        for i in range(n_neg)
    ]
    neg_prices[0] = -100.25
    neg_prices[1] = 0.0
    neg_prices[2] = -0.05
    neg_prices[3] = 0.05
    neg_qty = [0.0 if i % 19 == 0 and i >= 4 else round(1.5 + (i % 7) * 0.25, 2) for i in range(n_neg)]

    neg_df = pl.DataFrame(
        {
            "ts": pl.Series(neg_ts, dtype=pl.Int64),
            "is_snapshot": pl.Series(neg_snap, dtype=pl.Boolean),
            "side_is_bid": pl.Series(neg_is_bid, dtype=pl.Boolean),
            "price": pl.Series(neg_prices, dtype=pl.Float64),
            "qty": pl.Series(neg_qty, dtype=pl.Float64),
        }
    )

    neg_path = tmp_path / "neg_spreads.lobz"
    lobz.pack(neg_df, neg_path, rows=80, workers=2, seed=True)
    assert lobz.verify(neg_path, workers=2)["total_rows"] == n_neg
    restored_neg = pl.DataFrame(lobz.scan(neg_path, workers=2))
    assert restored_neg.equals(neg_df)
    assert_f64_bit_exact(restored_neg["price"], neg_df["price"])
    assert_f64_bit_exact(restored_neg["qty"], neg_df["qty"])

    # Verify BBO ordering on negative prices (e.g. -0.05 > -100.25)
    ref_rows, _, _ = _replay_reference_book(
        list(zip(neg_ts, neg_snap, neg_is_bid, neg_prices, neg_qty, strict=True))
    )
    ref_bbo = pl.DataFrame(
        ref_rows,
        schema={
            "ts": pl.Int64,
            "is_bid": pl.Boolean,
            "price": pl.Float64,
            "qty": pl.Float64,
            "best_bid": pl.Float64,
            "best_bid_qty": pl.Float64,
            "best_ask": pl.Float64,
            "best_ask_qty": pl.Float64,
        },
    )
    got_neg_bbo = pl.DataFrame(lobz.bbo(neg_path, workers=2))
    assert got_neg_bbo.equals(ref_bbo, null_equal=True)

    # 2. Wide outlier price span (> 2^20 ticks -> triggers BODY_FLAG_PRICE_TABLE)
    n_wide = 200
    wide_ts = [1_700_200_000_000 + (i // 4) * 10 for i in range(n_wide)]
    wide_side = ["bid" if i % 2 == 0 else "ask" for i in range(n_wide)]
    wide_prices: list[float] = []
    for i in range(n_wide):
        if i == 0:
            wide_prices.append(-50_000.00)
        elif i == 1:
            wide_prices.append(50_000.00)  # span = 10_000_000 ticks at p_scale=2 (> 2^20)
        elif i == 2:
            wide_prices.append(0.01)
        elif i == 3:
            wide_prices.append(99_999.99)
        else:
            wide_prices.append(round(100.00 + (i % 10) * 0.01, 2))
    wide_qty = [round(0.5 * ((i % 9) + 1), 2) for i in range(n_wide)]

    wide_df = pl.DataFrame(
        {
            "ts": pl.Series(wide_ts, dtype=pl.Int64),
            "side": pl.Series(wide_side, dtype=pl.String),
            "price": pl.Series(wide_prices, dtype=pl.Float64),
            "qty": pl.Series(wide_qty, dtype=pl.Float64),
        }
    )

    for mode_name, fast_flag in (("optimal", False), ("fast", True)):
        wide_path = tmp_path / f"wide_{mode_name}.lobz"
        lobz.pack(wide_df, wide_path, rows=100, workers=2, fast=fast_flag, seed=True)
        assert lobz.verify(wide_path, workers=2)["total_rows"] == n_wide
        got_wide = pl.DataFrame(lobz.scan(wide_path, workers=2))
        assert got_wide.equals(wide_df)
        assert_f64_bit_exact(got_wide["price"], wide_df["price"])
        assert_f64_bit_exact(got_wide["qty"], wide_df["qty"])
        if pa is not None:
            pa_wide = pa.RecordBatchReader.from_stream(lobz.scan(wide_path)).read_all()
            assert pa_wide.column("price").to_pylist() == wide_prices
        if duckdb is not None:
            con = duckdb.connect()
            stream = lobz.scan(wide_path)
            mn, mx = con.sql("SELECT min(price), max(price) FROM stream").fetchall()[0]
            assert mn == -50_000.00
            assert mx == 99_999.99


def test_seeded_container_seed_and_bbo_stream(tmp_path: Path) -> None:
    # Build a 3-part stream where part 0 establishes deep resting levels that are NEVER
    # re-quoted in parts 1..2, and part 1 removes the top level so BBO falls back to
    # resting levels from part 0. This strictly falsifies unseeded BBO against seeded BBO!
    rows_raw: list[tuple[int, bool, bool, float, float]] = []
    t = 1_700_300_000_000

    # Part 0 (rows 0..199): snapshot at t=0 establishes bids 98.5, 99.0, 99.5, 100.0
    # and asks 100.5, 101.0, 101.5, 102.0; then deltas churn only far-from-top levels
    # plus touch 100.0 / 100.5 while leaving 99.5 (qty 7.25) and 101.0 (qty 8.5) resting.
    snap_levels = [
        (True, 98.5, 12.0),
        (True, 99.0, 9.5),
        (True, 99.5, 7.25),
        (True, 100.0, 4.0),
        (False, 100.5, 5.0),
        (False, 101.0, 8.5),
        (False, 101.5, 11.0),
        (False, 102.0, 15.0),
    ]
    for is_bid, px, q in snap_levels:
        rows_raw.append((t, True, is_bid, px, q))
    for i in range(192):
        t += 10
        if i % 2 == 0:
            rows_raw.append((t, False, True, 98.0, round(1.0 + (i % 5) * 0.5, 2)))
        else:
            rows_raw.append((t, False, False, 102.5, round(2.0 + (i % 5) * 0.5, 2)))

    # Part 1 (rows 200..399): removes 100.0 bid and 100.5 ask so BBO must fall back to
    # resting 99.5 (7.25) and 101.0 (8.5) seeded from part 0!
    t += 10
    rows_raw.append((t, False, True, 100.0, 0.0))
    t += 10
    rows_raw.append((t, False, False, 100.5, 0.0))
    for i in range(198):
        t += 10
        if i % 2 == 0:
            rows_raw.append((t, False, True, 97.5, round(3.0 + (i % 4) * 0.25, 2)))
        else:
            rows_raw.append((t, False, False, 103.0, round(4.0 + (i % 4) * 0.25, 2)))

    # Part 2 (rows 400..599): removes 99.5 bid (falls back to 99.0!) and improves ask to 100.75
    t += 10
    rows_raw.append((t, False, True, 99.5, 0.0))
    t += 10
    rows_raw.append((t, False, False, 100.75, 6.25))
    for i in range(198):
        t += 10
        if i % 2 == 0:
            rows_raw.append((t, False, True, 97.0, round(1.25 + (i % 6) * 0.5, 2)))
        else:
            rows_raw.append((t, False, False, 103.5, round(2.25 + (i % 6) * 0.5, 2)))

    assert len(rows_raw) == 600
    df = pl.DataFrame(
        {
            "ts": pl.Series([r[0] for r in rows_raw], dtype=pl.Int64),
            "exchange": pl.Series(["bybit"] * len(rows_raw), dtype=pl.String),
            "symbol": pl.Series(["BTCUSDT"] * len(rows_raw), dtype=pl.String),
            "is_snapshot": pl.Series([r[1] for r in rows_raw], dtype=pl.Boolean),
            "side": pl.Series(["bid" if r[2] else "ask" for r in rows_raw], dtype=pl.String),
            "price": pl.Series([r[3] for r in rows_raw], dtype=pl.Float64),
            "qty": pl.Series([r[4] for r in rows_raw], dtype=pl.Float64),
        }
    )

    seeded_path = tmp_path / "seeded.lobz"
    unseeded_path = tmp_path / "unseeded.lobz"
    parts = lobz.pack(df, seeded_path, rows=200, workers=2, seed=True)
    lobz.pack(df, unseeded_path, rows=200, workers=2, seed=False)
    assert len(parts) == 3

    # Verify info / verify / LobzStream / LobzBboStream seeded flags
    assert lobz.info(seeded_path)["seeded"] is True
    assert lobz.verify(seeded_path, workers=2)["seeded"] is True
    assert lobz.scan(seeded_path).seeded is True
    assert lobz.bbo(seeded_path).seeded is True

    assert lobz.info(unseeded_path)["seeded"] is False
    assert lobz.verify(unseeded_path)["seeded"] is False
    assert lobz.scan(unseeded_path).seeded is False
    assert lobz.bbo(unseeded_path).seeded is False

    # Verify lobz.seed()
    assert lobz.seed(unseeded_path, from_ts=parts[1]["min_ts"]) is None
    assert lobz.seed(seeded_path, from_ts=parts[0]["min_ts"]) is None
    assert lobz.seed(seeded_path, from_ts=parts[-1]["max_ts"] + 10_000) is None

    _, expected_part1_bids, expected_part1_asks = _replay_reference_book(rows_raw[:200])
    part1_seed = lobz.seed(seeded_path, from_ts=parts[1]["min_ts"])
    assert part1_seed is not None
    assert part1_seed["part"] == parts[1]
    assert len(part1_seed["seeds"]) == 1
    entry = part1_seed["seeds"][0]
    assert entry["book_key"] == ["bybit", "BTCUSDT"]
    assert entry["symbol"] == "BTCUSDT"
    assert entry["continues_snapshot"] is False
    assert entry["bids"] == expected_part1_bids
    assert entry["asks"] == expected_part1_asks
    p_scale = entry["p_scale"]
    q_scale = entry["q_scale"]
    assert entry["bid_ticks"] == [
        (round(p * (10**p_scale)), round(q * (10**q_scale))) for p, q in expected_part1_bids
    ]
    assert entry["ask_ticks"] == [
        (round(p * (10**p_scale)), round(q * (10**q_scale))) for p, q in expected_part1_asks
    ]

    # Full-prefix naive reference for mid-file slice across parts 1..2
    ref_all, _, _ = _replay_reference_book(rows_raw)
    lo = parts[1]["min_ts"]
    hi = parts[2]["min_ts"] + 100
    ref_slice_rows = [r for r in ref_all if lo <= r["ts"] <= hi]
    ref_slice_df = pl.DataFrame(
        ref_slice_rows,
        schema={
            "ts": pl.Int64,
            "is_bid": pl.Boolean,
            "price": pl.Float64,
            "qty": pl.Float64,
            "best_bid": pl.Float64,
            "best_bid_qty": pl.Float64,
            "best_ask": pl.Float64,
            "best_ask_qty": pl.Float64,
        },
    )

    bbo_stream = lobz.bbo(seeded_path, from_ts=lo, to_ts=hi, workers=2)
    assert bbo_stream.from_ts == lo
    assert bbo_stream.to_ts == hi
    assert bbo_stream.symbols == ["BTCUSDT"]
    assert bbo_stream.seeded is True
    assert "LobzBboStream" in repr(bbo_stream)

    got_seeded = pl.DataFrame(bbo_stream)
    assert got_seeded.equals(ref_slice_df, null_equal=True)
    # Confirm first row of part 1 fell back to resting 99.5 (7.25) and 100.5 (5.0)
    assert got_seeded["best_bid"][0] == 99.5
    assert got_seeded["best_bid_qty"][0] == 7.25
    assert got_seeded["best_ask"][0] == 100.5
    assert got_seeded["best_ask_qty"][0] == 5.0
    # Confirm second row fell back to resting 101.0 (8.5)
    assert got_seeded["best_ask"][1] == 101.0
    assert got_seeded["best_ask_qty"][1] == 8.5

    # Falsification check: unseeded pack CANNOT reconstruct part 0 resting levels on mid-file seek!
    got_unseeded = pl.DataFrame(lobz.bbo(unseeded_path, from_ts=lo, to_ts=hi, workers=2))
    assert not got_unseeded.equals(ref_slice_df, null_equal=True)
    assert got_unseeded["best_bid"][0] is None
    assert got_unseeded["best_ask"][0] is None

    # PyArrow schema & nullability check + requested_schema handling on LobzBboStream
    if pa is not None:
        rbr = pa.RecordBatchReader.from_stream(bbo_stream)
        expected_pa_schema = pa.schema(
            [
                pa.field("ts", pa.int64(), nullable=False),
                pa.field("is_bid", pa.bool_(), nullable=False),
                pa.field("price", pa.float64(), nullable=False),
                pa.field("qty", pa.float64(), nullable=False),
                pa.field("best_bid", pa.float64(), nullable=True),
                pa.field("best_bid_qty", pa.float64(), nullable=True),
                pa.field("best_ask", pa.float64(), nullable=True),
                pa.field("best_ask_qty", pa.float64(), nullable=True),
            ]
        )
        assert rbr.schema == expected_pa_schema
        pa_bbo_tbl = rbr.read_all()
        assert pa_bbo_tbl.num_rows == len(ref_slice_rows)
        assert pa_bbo_tbl.column("best_bid").to_pylist() == ref_slice_df["best_bid"].to_list()

        # requested_schema exact match succeeds; mismatch raises NotImplementedError
        cap_ok = bbo_stream.__arrow_c_stream__(requested_schema=bbo_stream.__arrow_c_schema__())
        del cap_ok
        with pytest.raises(NotImplementedError):
            bbo_stream.__arrow_c_stream__(
                requested_schema=pa.schema([("ts", pa.int32())]).__arrow_c_schema__()
            )

    # DuckDB direct query on LobzBboStream
    if duckdb is not None:
        con = duckdb.connect()
        duck_bbo = lobz.bbo(seeded_path, from_ts=lo, to_ts=hi)
        cnt, min_bb, max_ba = con.sql(
            "SELECT count(*), min(best_bid), max(best_ask) FROM duck_bbo"
        ).fetchall()[0]
        assert cnt == len(ref_slice_rows)
        assert min_bb == ref_slice_df["best_bid"].min()
        assert max_ba == ref_slice_df["best_ask"].max()

    # Empty slice returns 0 rows with exact 8-column BBO schema
    empty_bbo = pl.DataFrame(lobz.bbo(seeded_path, from_ts=parts[-1]["max_ts"] + 10_000))
    assert empty_bbo.height == 0
    assert empty_bbo.schema == ref_slice_df.schema

    # Multi-symbol seeded container + symbol filter requirement on lobz.bbo
    multi_rows: list[tuple[int, str, bool, bool, float, float]] = []
    mt = 1_700_400_000_000
    # Snapshot both symbols in part 0
    for px, q in ((50_000.0, 2.0), (49_999.0, 5.0)):
        multi_rows.append((mt, "BTC-USDT", True, True, px, q))
    for px, q in ((50_001.0, 3.0), (50_002.0, 6.0)):
        multi_rows.append((mt, "BTC-USDT", True, False, px, q))
    for px, q in ((3000.0, 10.0), (2999.5, 20.0)):
        multi_rows.append((mt, "ETH-USDT", True, True, px, q))
    for px, q in ((3000.5, 12.0), (3001.0, 25.0)):
        multi_rows.append((mt, "ETH-USDT", True, False, px, q))
    for i in range(180):
        mt += 10
        if i == 100:
            # Part 1+: knock out top bid of ETH-USDT so it falls back to 2999.5 from part 0
            multi_rows.append((mt, "ETH-USDT", False, True, 3000.0, 0.0))
        elif i == 101:
            # Knock out top ask of BTC-USDT so it falls back to 50_002.0 from part 0
            multi_rows.append((mt, "BTC-USDT", False, False, 50_001.0, 0.0))
        elif i % 2 == 0:
            multi_rows.append((mt, "BTC-USDT", False, True, 49_998.0, 1.0 + (i % 4)))
        else:
            multi_rows.append((mt, "ETH-USDT", False, False, 3002.0, 2.0 + (i % 4)))

    multi_df = pl.DataFrame(
        {
            "ts": pl.Series([r[0] for r in multi_rows], dtype=pl.Int64),
            "symbol": pl.Series([r[1] for r in multi_rows], dtype=pl.String),
            "is_snapshot": pl.Series([r[2] for r in multi_rows], dtype=pl.Boolean),
            "side": pl.Series(["bid" if r[3] else "ask" for r in multi_rows], dtype=pl.String),
            "price": pl.Series([r[4] for r in multi_rows], dtype=pl.Float64),
            "qty": pl.Series([r[5] for r in multi_rows], dtype=pl.Float64),
        }
    )
    multi_path = tmp_path / "multi_seeded.lobz"
    multi_parts = lobz.pack(multi_df, multi_path, rows=60, workers=2, seed=True)
    assert len(multi_parts) >= 3

    # Multi-symbol BBO without symbol raises ValueError
    with pytest.raises(ValueError, match="symbol"):
        lobz.bbo(multi_path)

    # Filtered seed for ETH-USDT in part 1
    eth_seed = lobz.seed(multi_path, from_ts=multi_parts[1]["min_ts"], symbol="ETH-USDT")
    assert eth_seed is not None
    assert len(eth_seed["seeds"]) == 1
    assert eth_seed["seeds"][0]["symbol"] == "ETH-USDT"
    assert eth_seed["seeds"][0]["bids"] == [(2999.5, 20.0), (3000.0, 10.0)]

    # Multi-symbol mid-file BBO matches independent per-symbol naive references
    m_lo = multi_parts[1]["min_ts"]
    for sym in ("BTC-USDT", "ETH-USDT"):
        sym_raw = [(r[0], r[2], r[3], r[4], r[5]) for r in multi_rows if r[1] == sym]
        sym_ref_all, _, _ = _replay_reference_book(sym_raw)
        sym_ref = pl.DataFrame(
            [r for r in sym_ref_all if r["ts"] >= m_lo],
            schema=ref_slice_df.schema,
        )
        got_sym = pl.DataFrame(lobz.bbo(multi_path, from_ts=m_lo, symbol=sym, workers=2))
        assert got_sym.equals(sym_ref, null_equal=True)

    # Multi-batch BBO chunking (> 65_536 rows -> exercises chunk flush + trailing partial batch)
    n_big = 70_000
    big_df = pl.DataFrame(
        {
            "ts": pl.Series([1_700_500_000_000 + i for i in range(n_big)], dtype=pl.Int64),
            "side_is_bid": pl.Series([i % 2 == 0 for i in range(n_big)], dtype=pl.Boolean),
            "price": pl.Series(
                [100.0 if i % 2 == 0 else 100.5 for i in range(n_big)], dtype=pl.Float64
            ),
            "qty": pl.Series([1.0 + (i % 5) for i in range(n_big)], dtype=pl.Float64),
        }
    )
    big_path = tmp_path / "big_bbo.lobz"
    lobz.pack(big_df, big_path, rows=35_000, workers=2, seed=True)
    if pa is not None:
        rbr_big = pa.RecordBatchReader.from_stream(lobz.bbo(big_path, workers=2))
        batches = list(rbr_big)
        assert [b.num_rows for b in batches] == [65_536, n_big - 65_536]
    else:
        assert pl.DataFrame(lobz.bbo(big_path, workers=2)).height == n_big


def test_salvage_truncated_intact_and_error_cases(tmp_path: Path) -> None:
    df = make_synthetic_l2(1000)
    orig_path = tmp_path / "orig.lobz"
    parts = lobz.pack(df, orig_path, rows=250, workers=2, seed=True)
    assert len(parts) == 4
    orig_meta = lobz.info(orig_path)
    orig_bytes = orig_path.read_bytes()

    # 1. Truncated mid-part 2 (0-indexed) -> recovers parts 0 and 1 (500 rows)
    cut_at = parts[2]["offset"] + parts[2]["len"] // 2
    trunc_path = tmp_path / "truncated.lobz"
    trunc_path.write_bytes(orig_bytes[:cut_at])

    recovered_path = tmp_path / "recovered.lobz"
    report = lobz.salvage(trunc_path, recovered_path, workers=2)
    assert report["input_bytes"] == cut_at
    assert report["output_bytes"] == recovered_path.stat().st_size
    assert report["recovered_parts"] == 2
    assert report["recovered_rows"] == 500
    assert report["stopped_at_offset"] == parts[2]["offset"] - 4
    assert report["discarded_bytes"] == cut_at - report["stopped_at_offset"]
    assert report["was_intact"] is False
    assert report["min_ts"] == parts[0]["min_ts"]
    assert report["max_ts"] == parts[1]["max_ts"]
    assert report["parts"] == parts[:2]
    assert report["columns"] == orig_meta["columns"]
    assert report["symbols"] == orig_meta["symbols"]
    assert report["seeded"] is True

    assert lobz.verify(recovered_path, workers=2)["total_rows"] == 500
    assert pl.DataFrame(lobz.scan(recovered_path, workers=2)).equals(df.head(500))
    # Verify src was never modified
    assert trunc_path.read_bytes() == orig_bytes[:cut_at]

    # 2. Intact container -> was_intact == True, discarded_bytes == 0
    intact_out = tmp_path / "intact_copy.lobz"
    intact_report = lobz.salvage(orig_path, intact_out, workers=2)
    assert intact_report["was_intact"] is True
    assert intact_report["discarded_bytes"] == 0
    assert intact_report["recovered_parts"] == 4
    assert intact_report["recovered_rows"] == 1000
    assert intact_report["input_bytes"] == len(orig_bytes)
    assert intact_report["output_bytes"] == intact_out.stat().st_size
    assert intact_report["seeded"] is True
    assert pl.DataFrame(lobz.scan(intact_out, workers=2)).equals(df)

    # 3. In-place salvage (src == dst) succeeds atomically
    inplace_path = tmp_path / "inplace.lobz"
    inplace_path.write_bytes(orig_bytes[:cut_at])
    inplace_report = lobz.salvage(inplace_path, inplace_path)
    assert inplace_report["recovered_parts"] == 2
    assert lobz.verify(inplace_path)["total_rows"] == 500

    # 4. Errors leave no output file and preserve existing dst
    err_dir = tmp_path / "err_cases"
    err_dir.mkdir()
    garbage = err_dir / "garbage.lobz"
    garbage.write_bytes(b"NOT_A_LOBZ_FILE")
    no_out = err_dir / "should_not_exist.lobz"
    with pytest.raises(ValueError):
        lobz.salvage(garbage, no_out)
    assert not no_out.exists()
    assert list(err_dir.iterdir()) == [garbage]

    # Standalone LOBP rejected and existing dst untouched
    single_path = err_dir / "single.lobp"
    lobz.pack(df.head(50), single_path, single=True)
    sentinel_dst = err_dir / "existing.lobz"
    sentinel_dst.write_bytes(b"KEEP_ME")
    with pytest.raises(ValueError, match="LOBP"):
        lobz.salvage(single_path, sentinel_dst)
    assert sentinel_dst.read_bytes() == b"KEEP_ME"

    # Tight rows budget propagates LimitExceeded rather than silently dropping valid parts
    tight_out = err_dir / "tight_out.lobz"
    with pytest.raises(ValueError):
        lobz.salvage(trunc_path, tight_out, rows=100)
    assert not tight_out.exists()

    # Missing source raises FileNotFoundError and creates no output
    missing_out = err_dir / "missing_out.lobz"
    with pytest.raises(FileNotFoundError):
        lobz.salvage(err_dir / "missing.lobz", missing_out)
    assert not missing_out.exists()

    # Invalid options rejected eagerly
    with pytest.raises(ValueError, match="workers"):
        lobz.salvage(orig_path, err_dir / "bad_opt.lobz", workers=0)


def test_scan_toctou_schema_change_fails_closed(tmp_path: Path) -> None:
    """Replacing a file with a different valid schema after scan() fails cleanly over Arrow C FFI."""
    df_a = pl.DataFrame(
        {
            "ts": pl.Series([1000, 1000, 1010, 1010], dtype=pl.Int64),
            "side_is_bid": pl.Series([True, False, True, False], dtype=pl.Boolean),
            "price": pl.Series([100.0, 100.5, 99.5, 101.0], dtype=pl.Float64),
            "qty": pl.Series([1.0, 2.0, 3.0, 4.0], dtype=pl.Float64),
        }
    )
    df_b = pl.DataFrame(
        {
            "ts": pl.Series([1000, 1000, 1010, 1010], dtype=pl.Int64),
            "side": pl.Series(["bid", "ask", "bid", "ask"], dtype=pl.String),
            "price": pl.Series([100.0, 100.5, 99.5, 101.0], dtype=pl.Float64),
            "qty": pl.Series([1.0, 2.0, 3.0, 4.0], dtype=pl.Float64),
            "orders": pl.Series([10, 20, 30, 40], dtype=pl.Int64),
        }
    )

    path = tmp_path / "toctou.lobz"
    lobz.pack(df_a, path, rows=2)

    # Initialize both full and filtered scan streams against df_a's schema.
    stream_full = lobz.scan(path)
    stream_filtered = lobz.scan(path, from_ts=1000, to_ts=1010)
    assert [name for name, _ in stream_full.columns] == df_a.columns

    # Replace the file on disk with a completely valid LOBZ archive of a different schema.
    lobz.pack(df_b, path, rows=2)

    with pytest.raises(Exception, match="schema changed"):
        pl.DataFrame(stream_full)
    with pytest.raises(Exception, match="schema changed"):
        pl.DataFrame(stream_filtered)
    if pa is not None:
        with pytest.raises(Exception, match="schema changed"):
            pa.RecordBatchReader.from_stream(stream_full).read_all()

    # Positive control: a newly initialized scan sees df_b cleanly.
    assert pl.DataFrame(lobz.scan(path)).equals(df_b)
