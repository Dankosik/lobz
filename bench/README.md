# lobz Reproducible Benchmark Suite

Independent, self-contained benchmark harness comparing **`lobz`** (CLI & Python
Arrow PyCapsule bindings) against Parquet + Zstd (`3`/`12`/`19`), `tparquet`,
Pcodec (`pco-bench` / `pcodec`), Aura, Vortex (`vortex` / `vortex_compact`),
and Bookpack (`fast` / `balanced`) with strict pre-timing bit-exact verification
and per-trial subprocess isolation.

---

## 5-Second Zero-Download Quickstart

Requires Python 3.10+ with `pyarrow` and `numpy`:

```sh
pip install pyarrow numpy
python bench/run_bench.py --synthetic --rounds 3
```

For a 5-second smoke check on a smaller row budget (or to write structured
JSON + GitHub-Flavored Markdown reports):

```sh
python bench/run_bench.py \
  --synthetic \
  --rows 100000 \
  --rounds 1 \
  --workers 1,4 \
  --out-json bench/results.json \
  --out-md bench/report.md
```

To benchmark only the arrow-free Rust core codec with zero Python dependencies:

```sh
cargo run --release --no-default-features --example bench_synthetic
```

If you built the `lobz` CLI from source (`cargo build --release --bin lobz`),
`run_bench.py` automatically discovers `./target/release/lobz` (or pass
`--lobz-bin /path/to/lobz`). Optional competitors that are not installed are
detected cleanly, logged with `{available: false, version: null, reason: ...}`
in both JSON and Markdown outputs, and never abort the run.

---

## Deterministic Synthetic Scenarios (`--synthetic`)

Every scenario is seeded deterministically with `numpy.random.default_rng(seed)`
and generates bit-exact decimal-scaled IEEE-754 `Float64` prices and quantities
(zero `-0.0` or precision drift):

| Scenario | Seed | Columns | Default rows | What it tests |
|---|---:|---|---:|---|
| `deep_deltas` | `20270101` | 8 (`ts`, `cts`, `u`, `seq`, `is_snapshot`, `side`, `price`, `qty`) | `500,000` | Initial 500-level/side snapshot + realistic delta walk, recurring lots, short-lived restores, and cancels (`qty=0`) |
| `topn_snapshots` | `20270102` | 7 (`ts`, `cts`, `seq`, `is_snapshot`, `side`, `price`, `qty`) | `500,000` | Periodic Top-20 full snapshots (`is_snapshot=true`) with ~90% unchanged levels — exercises auto Snapshot-Diff (`BODY_FLAG_SNAPSHOT_DIFF`) |
| `multi_symbol_50` | `20270103` | 7 (`exchange`, `symbol`, `ts`, `is_snapshot`, `side`, `price`, `qty`) | `500,000` | 50 symbols across 4 exchanges mixing snapshots, deltas, and 12-decimal meme coins (`1e-12` tick) — multi-book packing & O(1) `--symbol` seek |
| `wide_outlier_span` | `20270104` | 6 (`ts`, `seq`, `is_snapshot`, `side`, `price`, `qty`) | `500,000` | Active book around `$100.00` (`$0.01` tick) + 0.5% fat-finger outliers at `$0.01` and `$999,999.99` (`span ~ 10^8 > 2^20`) |
| `negative_spreads` | `20270105` | 6 (`ts`, `seq`, `is_snapshot`, `side`, `price`, `qty`) | `500,000` | Calendar spread crossing zero (`-12.50` to `+8.75`, `0.01` tick) with occasional crossed BBO |
| `extra_cme_okx_cols` | `20270106` | 10 (`ts`, `cts`, `seq`, `is_snapshot`, `side`, `price`, `qty`, `orders: int64`, `flags: uint32`, `venue_tag: string [nullable]`) | `500,000` | Extra typed & nullable side columns (`PART_FLAG_SIDE_COLUMNS`) matching CME MDP 3.0 / OKX L2 order-count feeds |
| `seeded_book_seek_1pct` | `20270107` | 8 (`ts`, `cts`, `u`, `seq`, `is_snapshot`, `side`, `price`, `qty`) | `min(rows*2, 1_048_576)` across `>= 8` parts (`part_rows = rows // 8`) | Single initial snapshot at `t=0` followed solely by deltas; benchmarks 1% mid-stream seek (`[50%, 51%]`) and verifies exact live BBO / resting-book reconstruction against a naive full-prefix reference book |

Select a subset with `--scenarios`:

```sh
python bench/run_bench.py \
  --synthetic \
  --scenarios deep_deltas,topn_snapshots,seeded_book_seek_1pct \
  --codecs lobz,lobz_fast,lobz_seed,lobz_py,parquet_zstd3,parquet_zstd12
```

---

## Reproducing Public Real-Market Benchmarks (`--inputs`)

The benchmark suite accepts any Arrow IPC (`.ipc` / `.arrow`) or Parquet
(`.parquet`) file via `--inputs`:

```sh
python bench/run_bench.py \
  --inputs data/bybit_ltcusdt_2025-06-01.ipc data/binance_avax_2024-04-01.ipc data/tardis_bybit_btcusdt_2025-06-01_6m.ipc \
  --workers 1,4 \
  --part-rows 524288 \
  --rounds 3 \
  --out-json bench/real_results.json \
  --out-md bench/real_report.md
```

### Reference Public Datasets & Normalized Arrow IPC SHA-256 Checksums

The three public L2 datasets reported in the root [README.md](../README.md)
(15,796,740 rows total; 835.67 MB uncompressed Arrow IPC) are sourced from
publicly accessible archives with zero paid subscriptions required:

| Dataset | Rows | Schema (normalized Arrow IPC) | Public source URL | Normalized uncompressed Arrow IPC SHA-256 |
|---|---:|---|---|---|
| **Bybit `LTCUSDT` `ob500`** (`2025-06-01`) | `5,853,409` | `ts: timestamp[ms, UTC]`, `cts: timestamp[ms, UTC]`, `u: int64`, `seq: int64`, `is_snapshot: bool`, `side: string`, `price: double`, `qty: double` | `https://quote-saver.bycsi.com/orderbook/linear/LTCUSDT/2025-06-01_LTCUSDT_ob500.data.zip` | `5a9105c31b9858c240629ddca2d5aa1ab30d0c6ad4fe19236e16d1b6e8f81d18` |
| **Crypto Lake Binance `AVAX-USDT` `book_delta_v2`** (`2024-04-01`) | `3,943,331` | `timestamp: int64`, `receipt_timestamp: int64`, `sequence_number: int64`, `side_is_bid: bool`, `price: double`, `size: double` | `s3://qnt.data/market-data/cryptofeed/book_delta_v2/exchange=BINANCE/symbol=AVAX-USDT/dt=2024-04-01/` (public anonymous sample via `lakeapi`) | `1b711a9a6e90ec3b736b1b0d1f6fca67cbe27eaebfcc7f74ca374f8e4659ad17` |
| **Tardis Bybit `BTCUSDT` `incremental_book_L2`** (`2025-06-01`, first `6,000,000` rows) | `6,000,000` | `exchange: string`, `symbol: string`, `timestamp: timestamp[us, UTC]`, `local_timestamp: timestamp[us, UTC]`, `is_snapshot: bool`, `side: string`, `price: double`, `amount: double` | `https://datasets.tardis.dev/v1/bybit/incremental_book_L2/2025/06/01/BTCUSDT.csv.gz` (free 1st-of-month public Tardis sample) | `b22b6cd3dd1109616c23ef7c0d40c1b55b1ffb8e5545f4e4c586ded4340f5622` |

#### 1. Bybit `LTCUSDT` `ob500` (`2025-06-01`)

Download the raw archive and flatten each JSON line (`data.b` bids then `data.a` asks) to uncompressed Arrow IPC:

```sh
mkdir -p data
curl -fL \
  "https://quote-saver.bycsi.com/orderbook/linear/LTCUSDT/2025-06-01_LTCUSDT_ob500.data.zip" \
  -o data/2025-06-01_LTCUSDT_ob500.data.zip
```

```python
import json, zipfile
import pyarrow as pa, pyarrow.ipc as ipc

ts, cts, u, seq, is_snap, side, price, qty = [], [], [], [], [], [], [], []
with zipfile.ZipFile("data/2025-06-01_LTCUSDT_ob500.data.zip") as zf:
    name = zf.namelist()[0]
    with zf.open(name) as f:
        for line in f:
            msg = json.loads(line)
            d = msg["data"]
            t, ct = int(msg["ts"]), int(msg["cts"])
            uid, sq = int(d["u"]), int(d["seq"])
            snap = msg["type"] == "snapshot"
            for s_name, key in (("bid", "b"), ("ask", "a")):
                for px_s, q_s in d[key]:
                    ts.append(t); cts.append(ct); u.append(uid); seq.append(sq)
                    is_snap.append(snap); side.append(s_name)
                    price.append(float(px_s)); qty.append(float(q_s))

tbl = pa.table({
    "ts": pa.array(ts, type=pa.timestamp("ms", tz="UTC")),
    "cts": pa.array(cts, type=pa.timestamp("ms", tz="UTC")),
    "u": pa.array(u, type=pa.int64()),
    "seq": pa.array(seq, type=pa.int64()),
    "is_snapshot": pa.array(is_snap, type=pa.bool_()),
    "side": pa.array(side, type=pa.string()),
    "price": pa.array(price, type=pa.float64()),
    "qty": pa.array(qty, type=pa.float64()),
})
with pa.OSFile("data/bybit_ltcusdt_2025-06-01.ipc", "wb") as sink:
    with ipc.new_file(sink, tbl.schema) as w:
        w.write_table(tbl)
```

#### 2. Crypto Lake Binance `AVAX-USDT` `book_delta_v2` (`2024-04-01`)

Fetch anonymously using the official public sample bucket (`pip install lakeapi`):

```python
import datetime, lakeapi
import pyarrow as pa, pyarrow.ipc as ipc

lakeapi.use_sample_data(anonymous_access=True)
df = lakeapi.load_data(
    table="book_delta_v2",
    start=datetime.datetime(2024, 4, 1),
    end=datetime.datetime(2024, 4, 2),
    symbols=["AVAX-USDT"],
    exchanges=["BINANCE"],
)
# Normalize to the exact 6-column schema (int64 ns timestamps + bool side_is_bid)
tbl = pa.table({
    "timestamp": pa.array(df["origin_time"].astype("int64"), type=pa.int64()),
    "receipt_timestamp": pa.array(df["received_time"].astype("int64"), type=pa.int64()),
    "sequence_number": pa.array(df["sequence_number"].astype("int64"), type=pa.int64()),
    "side_is_bid": pa.array(df["side"] == "bid", type=pa.bool_()),
    "price": pa.array(df["price"].astype("float64"), type=pa.float64()),
    "size": pa.array(df["quantity"].astype("float64"), type=pa.float64()),
})
with pa.OSFile("data/binance_avax_2024-04-01.ipc", "wb") as sink:
    with ipc.new_file(sink, tbl.schema) as w:
        w.write_table(tbl)
```

#### 3. Tardis Bybit `BTCUSDT` `incremental_book_L2` (`2025-06-01`)

The first day of every month is freely downloadable from `datasets.tardis.dev`
with no API key:

```sh
curl -fL \
  "https://datasets.tardis.dev/v1/bybit/incremental_book_L2/2025/06/01/BTCUSDT.csv.gz" \
  -o data/tardis_bybit_btcusdt_2025-06-01.csv.gz
```

Convert the first 6,000,000 rows to uncompressed Arrow IPC (or convert the full
file and pass `--limit-rows 6000000` to `run_bench.py`):

```python
import polars as pl

df = (
    pl.read_csv("data/tardis_bybit_btcusdt_2025-06-01.csv.gz", n_rows=6_000_000)
    .with_columns([
        pl.from_epoch(pl.col("timestamp"), time_unit="us").dt.replace_time_zone("UTC"),
        pl.from_epoch(pl.col("local_timestamp"), time_unit="us").dt.replace_time_zone("UTC"),
        pl.col("is_snapshot").cast(pl.Boolean),
        pl.col("price").cast(pl.Float64),
        pl.col("amount").cast(pl.Float64),
    ])
)
df.write_ipc("data/tardis_bybit_btcusdt_2025-06-01_6m.ipc", compression="uncompressed")
```

#### 4. CME MDP 3.0 / OKX Orders-Style Feeds

Any CME MDP 3.0 (e.g., Databento MBP-10) or OKX L2 export containing extra
per-level metadata columns (`orders: int64`, `flags: uint32`, nullable
`venue_tag: string`, etc.) can be benchmarked directly once converted to `.ipc`
or `.parquet`:

```sh
python bench/run_bench.py --inputs data/cme_es_mbp.parquet --limit-rows 5000000 --rounds 3
```

To benchmark this exact 10-column schema with zero data downloads, run
`--synthetic --scenarios extra_cme_okx_cols`.

---

## Optional Competitor Installation

Only `pyarrow` and `numpy` are required to run `bench/run_bench.py`. Install any
combination of optional codecs and ecosystem packages you want to compare:

```sh
# Required base
pip install pyarrow numpy

# lobz CLI (from repository root)
cargo build --release --bin lobz

# lobz zero-copy Python bindings (Arrow PyCapsule Interface)
pip install lobz
# or build from source in an active virtualenv:
# pip install maturin && maturin develop --release

# Ecosystem readers / Python verification tools
pip install polars duckdb

# Optional columnar & L2 competitors
pip install vortex-data          # enables `vortex` and `vortex_compact`
pip install pcodec               # enables Python `pcodec` (or pass --pco-bench-bin PATH for Rust pco-bench)
pip install tparquet             # enables `tparquet` (if published for your platform)
# Optional CLI competitors (auto-detected via PATH when installed):
# - `aura` (Aura L2 archive CLI)
# - `bookpack` (https://github.com/ndidichenko/bookpack; `pip install -e /path/to/bookpack`)
# - `pco-bench` (Rust Arrow IPC <-> Pcodec benchmark binary; pass `--pco-bench-bin /path/to/pco-bench`)
```

---

## Methodology & Fairness Disclosures

1. **Strict Pre-Timing Bit-Exact Verification Gate:**
   Before any timed round is accepted for a `(dataset, codec, workers)` tuple,
   `run_bench.py` packs, unpacks, and verifies:
   - Exact row count and column order.
   - Schema compatibility (exact Arrow types; string-representation
     normalization such as `string_view <-> string` is explicitly logged in
     `verification_notes`, never silently ignored).
   - Exact **IEEE-754 bit equality** on `Float64` (`view(np.uint64)`) and
     `Float32` (`view(np.uint32)`), catching even `-0.0` vs `+0.0` or 1-ULP
     rounding drift.
   - Exact equality on integers, timestamps, decimals, booleans, strings, and
     null validity bitmaps.
   - Exact equality on 1% mid-stream time slices (`[50%, 51%]`) and symbol seeks
     (`--symbol`) whenever a codec supports them.
   - On `seeded_book_seek_1pct`, exact live BBO and resting-book seed equality
     against a naive full-prefix reference L2 order book replayed from `t=0`.
   Any data mismatch marks the run `FAILED` and suppresses timings. Any missing
   feature (such as negative prices or extra columns on codecs that do not
   support them) marks the run `UNSUPPORTED` with the exact error reason.

2. **Subprocess Isolation & Portable Peak RSS:**
   Every timed pack, unpack, slice, and seek trial executes in a **fresh child
   subprocess** reaped via POSIX `os.wait4`. `rusage.ru_maxrss` is normalized
   portably across operating systems (`bytes` on macOS / `darwin`, `KiB × 1024`
   on Linux/BSD; `None` on Windows). Process isolation ensures native memory
   pools and async runtimes (such as Vortex's Tokio runtime or PyArrow's jemalloc
   arenas) cannot leak memory or distort peak RSS across trials or codecs.

3. **Warm Cache & Median Reporting:**
   Each benchmark executes `--warmups` unmeasured iterations (default `1`, after
   the verification round) so input pages are hot in OS page cache, followed by
   `--rounds` measured iterations (default `3`). Reports publish the **median**
   wall time, throughput in `M rows/s`, compression ratio vs uncompressed Arrow
   IPC (`ipc_bytes / archive_bytes`), `bytes/row`, and **maximum** child peak
   RSS across measured rounds.

4. **Matched Part / Row-Group Sizing (`524,288` rows):**
   `--part-rows` (default `524,288`) is passed identically to `lobz --rows`,
   Parquet `row_group_size`, and Pcodec chunk sizing. The `seeded_book_seek_1pct`
   scenario overrides `part_rows` to `rows // 8` so every run spans at least 8
   parts when testing mid-stream seek and resting-book reconstruction.

5. **Bookpack 5-Column Projection Caveat:**
   [Bookpack](https://github.com/ndidichenko/bookpack)'s specialized order-book
   codecs (`bk1` / `f3`) operate specifically on 5-column non-negative
   single-book `[ts, side, price, size, u]` gzipped JSONL streams. On tables
   with more than 5 columns, negative prices, nulls, or multiple symbols,
   `run_bench.py` records `bookpack_fast` and `bookpack_balanced` as
   `UNSUPPORTED` rather than silently dropping columns. When evaluated on a
   5-column input, `bookpack pack --verify-later` still runs its built-in
   first-reader verification during packing, while `bookpack` unpack times
   in-memory `bookpack.reader.read_records(check=False)` without rewriting JSON
   or Arrow IPC.

6. **File-to-File CLI vs In-Memory PyCapsule (`lobz_py`):**
   CLI codecs (`lobz`, `lobz_fast`, `lobz_seed`, `lobz_single`, `parquet_zstd*`,
   `vortex*`, `pcodec`, `tparquet`, `aura`) time full file-to-file roundtrips
   (`Arrow IPC -> archive -> Arrow IPC`, plus filtered slice -> `Arrow IPC`).
   `lobz_py` intentionally measures zero-copy **in-memory Arrow Table <->
   `.lobz`** via the Arrow PyCapsule Interface (`lobz.pack` / `lobz.scan` /
   `lobz.bbo` / `lobz.seed`), eliminating intermediate IPC file serialization.
   This difference is annotated on every `lobz_py` row in both JSON and Markdown
   reports.
