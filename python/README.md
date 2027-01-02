# lobz (Python bindings)

Zero-copy Python bindings for the [`lobz`](https://github.com/Dankosik/lobz) lossless Level-2 (L2)
order-book compression codec and seekable archive format, built on the standard
[Arrow PyCapsule Interface](https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html)
(`__arrow_c_schema__` and `__arrow_c_stream__`).

Polars, PyArrow, and DuckDB can read and write `.lobz` / `.lobp` archives
directly without intermediate Arrow IPC files, including typed side columns
(integers, floats, booleans, timestamps, decimals, strings, binary) and
nullable optional core columns (`cts`, `u`, `seq`, `is_snapshot`).

## Installation

```bash
pip install lobz
```

## Quick start

```python
import duckdb
import lobz
import polars as pl
import pyarrow as pa

# Pack any Arrow stream exportable (Polars DataFrame, PyArrow Table /
# RecordBatchReader, DuckDB relation, or another lobz.scan stream).
# Set seed=True to embed per-part starting resting book seeds for O(1) mid-file BBO replay.
df = pl.read_ipc("book.ipc")
parts = lobz.pack(df, "book.lobz", rows=524_288, workers=4, seed=True)

# Inspect metadata, schema, timestamp bounds, seeded flag, and part index in O(1).
meta = lobz.info("book.lobz")
print(meta["format"], meta["total_rows"], meta["min_ts"], meta["max_ts"], meta["seeded"])

# Verify container CRC32, footer index, per-part CRC32, and lossless decoding.
lobz.verify("book.lobz", workers=4)

# Zero-copy lazy streaming into Polars:
restored = pl.DataFrame(lobz.scan("book.lobz", workers=4))

# Seekable time-range slice (skips non-overlapping parts via LOBX index):
sliced = pl.DataFrame(
    lobz.scan("book.lobz", from_ts=meta["min_ts"], to_ts=meta["min_ts"] + 60_000)
)

# O(1) mid-file resting book seed and live BBO replay (with exact resting levels):
seed_info = lobz.seed("book.lobz", from_ts=meta["min_ts"] + 60_000)
bbo_df = pl.DataFrame(
    lobz.bbo("book.lobz", from_ts=meta["min_ts"] + 60_000, to_ts=meta["min_ts"] + 120_000)
)

# Crash-safe recovery of truncated or partially corrupted LOBZ archives:
report = lobz.salvage("truncated.lobz", "recovered.lobz")
print(report["recovered_parts"], report["recovered_rows"], report["was_intact"])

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
> `pl.DataFrame(lobz.scan(...))` and `pl.DataFrame(lobz.bbo(...))` directly
> return a `pl.DataFrame` zero-copy.

## API

- `lobz.scan(path, *, from_ts=None, to_ts=None, symbol=None, workers=1, rows=2_097_152, max_bytes=134_217_728) -> LobzStream`
  Returns a lazy, reusable `LobzStream` implementing `__arrow_c_schema__` and
  `__arrow_c_stream__` (with `.seeded`, `.symbols`, `.columns`, `.total_rows`
  properties). Decoding runs on a bounded background Rust thread with the
  Python GIL released, streaming batches lazily without materializing the
  entire file in RAM. When `symbol` and/or `from_ts`/`to_ts` are provided,
  non-matching parts are skipped in O(1) via the `LOBX` footer index.
- `lobz.bbo(path, *, from_ts=None, to_ts=None, symbol=None, workers=1, rows=2_097_152, max_bytes=134_217_728) -> LobzBboStream`
  Returns a lazy, reusable `LobzBboStream` implementing `__arrow_c_schema__`
  and `__arrow_c_stream__` that replays L2 events with exact live top-of-book
  columns (`ts`, `is_bid`, `price`, `qty`, `best_bid`, `best_bid_qty`,
  `best_ask`, `best_ask_qty`), automatically initialized from embedded part
  seeds when present. Multi-book archives require `symbol`.
- `lobz.seed(path, *, from_ts=None, symbol=None, max_bytes=134_217_728) -> dict | None`
  Seeks in O(1) to the first part overlapping `from_ts` / `symbol` and decodes
  only its embedded starting resting book seed(s) (`bids`, `asks`, `bid_ticks`,
  `ask_ticks`, `p_scale`, `q_scale`, `continues_snapshot`), returning `None` if
  unseeded or unmatched.
- `lobz.info(path, *, rows=2_097_152, max_bytes=134_217_728) -> dict`
  O(1) metadata inspection returning `format` (`"single"` | `"blocked"`),
  `version`, `total_bytes`, `total_rows`, `min_ts`, `max_ts`, `parts`,
  `columns`, `symbols`, and `seeded`. For `"single"`, `version` identifies the
  stored `LOBP` part (`1` or `2`). For `"blocked"` it identifies the `LOBZ`
  container (`1` in both packing modes).
- `lobz.pack(data, path, *, rows=524_288, workers=1, single=False, fast=False, seed=False, max_bytes=134_217_728) -> list[dict]`
  Imports any `__arrow_c_stream__` object (normalizing `Utf8View`/`LargeUtf8`
  to `Utf8` and `BinaryView`/`LargeBinary` to `Binary` while preserving null
  buffers, typed side columns, and nullable optional core columns) and writes
  atomically via a temporary file in the destination directory followed by
  rename. Default `Optimal` writes history-aware `LOBP` v2 parts; pass
  `fast=True` for single-pass `EncodeMode::Fast` with v1 parts (readers accept
  both versions). Pass `seed=True` to embed per-part starting resting book seeds.
- `lobz.verify(path, *, workers=1, rows=2_097_152, max_bytes=134_217_728) -> dict`
  Full checksum and lossless decode verification; returns the file info dict
  (including `seeded`) or raises `ValueError` / `OSError`.
- `lobz.salvage(src, dst, *, workers=1, rows=2_097_152, max_bytes=134_217_728) -> dict`
  Crash-safe prefix recovery for truncated or partially corrupted `LOBZ`
  containers. Writes all intact leading parts with a rebuilt `LOBX` footer and
  container CRC32 atomically to `dst` and returns a recovery report dict.

## Building from source

From the repository root with `maturin`:

```bash
maturin develop --release
```

Or directly with Cargo (no `maturin` required):

```bash
cargo build --release --manifest-path python/Cargo.toml
# macOS:
cp target/release/lib_lobz.dylib python/lobz/_lobz.abi3.so
# Linux:
cp target/release/lib_lobz.so python/lobz/_lobz.abi3.so
PYTHONPATH=python pytest python/tests/test_lobz_py.py
```

## License

Dual-licensed under MIT or Apache-2.0, matching the `lobz` Rust crate.
