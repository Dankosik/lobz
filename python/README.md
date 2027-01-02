# lobz (Python bindings)

Zero-copy Python bindings for the [`lobz`](../README.md) lossless Level-2 (L2)
order-book compression codec and seekable archive format, built on the standard
[Arrow PyCapsule Interface](https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html)
(`__arrow_c_schema__` and `__arrow_c_stream__`).

Polars, PyArrow, and DuckDB can read and write `.lobz` / `.lobp` archives
directly without intermediate Arrow IPC files.

## Quick start

```python
import duckdb
import lobz
import polars as pl
import pyarrow as pa

# Pack any Arrow stream exportable (Polars DataFrame, PyArrow Table /
# RecordBatchReader, DuckDB relation, or another lobz.scan stream).
df = pl.read_ipc("book.ipc")
parts = lobz.pack(df, "book.lobz", rows=524_288, workers=4)

# Inspect metadata, schema, timestamp bounds, and part index in O(1).
meta = lobz.info("book.lobz")
print(meta["format"], meta["total_rows"], meta["min_ts"], meta["max_ts"])

# Verify container CRC32, footer index, per-part CRC32, and lossless decoding.
lobz.verify("book.lobz", workers=4)

# Zero-copy lazy streaming into Polars:
restored = pl.DataFrame(lobz.scan("book.lobz", workers=4))

# Seekable time-range slice (skips non-overlapping parts via LOBX index):
sliced = pl.DataFrame(
    lobz.scan("book.lobz", from_ts=meta["min_ts"], to_ts=meta["min_ts"] + 60_000)
)

# Zero-copy streaming into PyArrow:
reader = pa.RecordBatchReader.from_stream(lobz.scan("book.lobz"))
table = reader.read_all()

# Zero-copy streaming into DuckDB:
stream = lobz.scan("book.lobz")
rows = duckdb.sql("SELECT side, count(*) FROM stream GROUP BY side").fetchall()
```

> **Note on Polars `from_arrow` vs `DataFrame`:**
> In Polars 2.x, `pl.from_arrow(<ArrowStreamExportable>)` returns a struct
> `Series` (which can be expanded via `.struct.unnest()`), whereas
> `pl.DataFrame(lobz.scan(...))` directly returns a `pl.DataFrame` zero-copy.

## API

- `lobz.scan(path, *, from_ts=None, to_ts=None, symbol=None, workers=1, rows=2_097_152, max_bytes=134_217_728) -> LobzStream`
  Returns a lazy, reusable `LobzStream` implementing `__arrow_c_schema__` and
  `__arrow_c_stream__`. Decoding runs on a bounded background Rust thread with
  the Python GIL released, streaming batches lazily without materializing the
  entire file in RAM. When `symbol` and/or `from_ts`/`to_ts` are provided,
  non-matching parts are skipped in O(1) via the `LOBX` footer index.
- `lobz.info(path, *, rows=2_097_152, max_bytes=134_217_728) -> dict`
  O(1) metadata inspection returning `format` (`"single"` | `"blocked"`),
  `version`, `total_bytes`, `total_rows`, `min_ts`, `max_ts`, `parts`,
  `columns`, and `symbols`. For `"single"`, `version` identifies the stored
  `LOBP` part (1 or 2). For `"blocked"` it identifies the `LOBZ` container
  (1 in both packing modes).
- `lobz.pack(data, path, *, rows=524_288, workers=1, single=False, fast=False, max_bytes=134_217_728) -> list[dict]`
  Imports any `__arrow_c_stream__` object (normalizing `Utf8View`/`LargeUtf8`
  string columns to `Utf8` on the fly for seamless Polars compatibility) and
  writes atomically via a temporary file in the destination directory followed
  by rename. The default writes `LOBP` v2 parts. Pass `fast=True` for
  single-pass encoding with v1 parts compatible with the reader at `cfd1f4a`.
  Both `scan` and `verify` accept both versions.
- `lobz.verify(path, *, workers=1, rows=2_097_152, max_bytes=134_217_728) -> dict`
  Full checksum and lossless decode verification; returns the file info dict or
  raises `ValueError` / `OSError`.

## Building from source

With `maturin`:

```bash
cd python
maturin develop --release
```

Or directly with Cargo (no `maturin` required):

```bash
cd python
cargo build --release
# macOS:
cp target/release/lib_lobz.dylib lobz/_lobz.abi3.so
# Linux:
cp target/release/lib_lobz.so lobz/_lobz.abi3.so
PYTHONPATH=. pytest tests/test_lobz_py.py
```

## License

Dual-licensed under MIT or Apache-2.0, matching the `lobz` Rust crate.
