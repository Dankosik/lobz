//! Zero-copy Python Arrow C Data Interface bindings for `lobz`.

#![deny(unsafe_code)]

mod capsule;
mod stream;

use arrow_array::RecordBatchReader;
use arrow_schema::SchemaRef;
use lobz::{
    BookSeedEntry, EncodeMode, Error, FileInfo, Format, Options, PartBookSeed, PartMeta,
    SalvageReport,
};
use pyo3::{
    exceptions::{PyNotImplementedError, PyValueError},
    prelude::*,
    types::{PyCapsule, PyDict, PyList},
};
use std::{
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    sync::Arc,
};
use stream::{LobzBatchReader, NormalizedBatchIter, bbo_schema};
use tempfile::NamedTempFile;

const DEFAULT_READ_ROWS: usize = 2_097_152;
const DEFAULT_PACK_ROWS: usize = 524_288;
const DEFAULT_MAX_BYTES: usize = 134_217_728;

fn lobz_err_to_py(err: Error) -> PyErr {
    match err {
        Error::Io(io_err) => PyErr::from(io_err),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn validate_options(options: Options) -> PyResult<()> {
    if options.workers == 0
        || !(1..=i32::MAX as usize).contains(&options.rows)
        || !(1..=u32::MAX as usize).contains(&options.max_bytes)
    {
        return Err(PyValueError::new_err(
            "invalid lobz options: workers must be >= 1, rows in 1..=i32::MAX, and max_bytes in 1..=u32::MAX",
        ));
    }
    Ok(())
}

fn part_meta_to_dict(py: Python<'_>, part: PartMeta) -> PyResult<Bound<'_, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("offset", part.offset)?;
    dict.set_item("len", part.len)?;
    dict.set_item("rows", part.rows)?;
    dict.set_item("min_ts", part.min_ts)?;
    dict.set_item("max_ts", part.max_ts)?;
    Ok(dict)
}

fn parts_to_list<'py>(py: Python<'py>, parts: &[PartMeta]) -> PyResult<Bound<'py, PyList>> {
    let items: Vec<Bound<'py, PyDict>> = parts
        .iter()
        .copied()
        .map(|part| part_meta_to_dict(py, part))
        .collect::<PyResult<_>>()?;
    PyList::new(py, items)
}

fn columns_from_schema(schema: &SchemaRef) -> Vec<(String, String)> {
    schema
        .fields()
        .iter()
        .map(|field| (field.name().clone(), field.data_type().to_string()))
        .collect()
}

fn file_info_to_dict<'py>(py: Python<'py>, info: &FileInfo) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    let fmt = match info.format {
        Format::Single => "single",
        Format::Blocked => "blocked",
    };
    dict.set_item("format", fmt)?;
    dict.set_item("version", info.version)?;
    dict.set_item("total_bytes", info.total_bytes)?;
    dict.set_item("total_rows", info.total_rows)?;
    dict.set_item("min_ts", info.min_ts)?;
    dict.set_item("max_ts", info.max_ts)?;
    dict.set_item("parts", parts_to_list(py, &info.parts)?)?;
    dict.set_item("columns", columns_from_schema(&info.schema))?;
    dict.set_item("symbols", &info.symbols)?;
    dict.set_item("seeded", info.seeded)?;
    Ok(dict)
}

fn book_seed_entry_to_dict<'py>(
    py: Python<'py>,
    entry: &BookSeedEntry,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    let p_scale = entry.seed.p_scale;
    let q_scale = entry.seed.q_scale;
    let bids: Vec<(f64, f64)> = entry
        .seed
        .bids
        .iter()
        .map(|lvl| (lvl.price_f64(p_scale), lvl.qty_f64(q_scale)))
        .collect();
    let asks: Vec<(f64, f64)> = entry
        .seed
        .asks
        .iter()
        .map(|lvl| (lvl.price_f64(p_scale), lvl.qty_f64(q_scale)))
        .collect();
    let bid_ticks: Vec<(i64, u64)> = entry
        .seed
        .bids
        .iter()
        .map(|lvl| (lvl.price_ticks, lvl.qty_lots))
        .collect();
    let ask_ticks: Vec<(i64, u64)> = entry
        .seed
        .asks
        .iter()
        .map(|lvl| (lvl.price_ticks, lvl.qty_lots))
        .collect();
    dict.set_item("book_key", &entry.book_key)?;
    dict.set_item("symbol", entry.symbol.as_deref())?;
    dict.set_item("p_scale", p_scale)?;
    dict.set_item("q_scale", q_scale)?;
    dict.set_item("continues_snapshot", entry.seed.continues_snapshot)?;
    dict.set_item("bids", bids)?;
    dict.set_item("asks", asks)?;
    dict.set_item("bid_ticks", bid_ticks)?;
    dict.set_item("ask_ticks", ask_ticks)?;
    Ok(dict)
}

fn part_book_seed_to_dict<'py>(
    py: Python<'py>,
    part_seed: &PartBookSeed,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("part", part_meta_to_dict(py, part_seed.part)?)?;
    let seed_items: Vec<Bound<'py, PyDict>> = part_seed
        .seeds
        .iter()
        .map(|entry| book_seed_entry_to_dict(py, entry))
        .collect::<PyResult<_>>()?;
    dict.set_item("seeds", PyList::new(py, seed_items)?)?;
    Ok(dict)
}

fn salvage_report_to_dict<'py>(
    py: Python<'py>,
    report: &SalvageReport,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("input_bytes", report.input_bytes)?;
    dict.set_item("output_bytes", report.output_bytes)?;
    dict.set_item("recovered_parts", report.recovered_parts)?;
    dict.set_item("recovered_rows", report.recovered_rows)?;
    dict.set_item("stopped_at_offset", report.stopped_at_offset)?;
    dict.set_item("discarded_bytes", report.discarded_bytes)?;
    dict.set_item("was_intact", report.was_intact)?;
    dict.set_item("min_ts", report.min_ts)?;
    dict.set_item("max_ts", report.max_ts)?;
    dict.set_item("parts", parts_to_list(py, &report.parts)?)?;
    dict.set_item("columns", columns_from_schema(&report.schema))?;
    dict.set_item("symbols", &report.symbols)?;
    dict.set_item("seeded", report.seeded)?;
    Ok(dict)
}

/// Lazy Arrow `PyCapsule` stream over a `.lobz` or `.lobp` archive.
///
/// Implements the Arrow `PyCapsule` Interface (`__arrow_c_schema__` and
/// `__arrow_c_stream__`) for zero-copy consumption by Polars, `PyArrow`, and
/// `DuckDB` without intermediate Arrow IPC files.
#[pyclass(frozen, module = "lobz")]
pub struct LobzStream {
    path: PathBuf,
    options: Options,
    from_ts: Option<i64>,
    to_ts: Option<i64>,
    symbol: Option<String>,
    schema: SchemaRef,
    total_rows: u64,
    symbols: Vec<String>,
    seeded: bool,
}

#[pymethods]
impl LobzStream {
    /// Exports the Arrow schema as a `PyCapsule` named `"arrow_schema"`.
    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        capsule::export_schema_capsule(py, self.schema.as_ref())
    }

    /// Exports a lazy streaming Arrow `RecordBatchReader` as a `PyCapsule` named
    /// `"arrow_array_stream"`.
    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        if let Some(req) = requested_schema {
            let requested = capsule::import_borrowed_schema(req)?;
            if requested != *self.schema {
                return Err(PyNotImplementedError::new_err(
                    "lobz.scan does not support casting to a different requested_schema",
                ));
            }
        }
        let path = self.path.clone();
        let file = py.detach(move || File::open(&path)).map_err(PyErr::from)?;
        let reader = LobzBatchReader::new(
            file,
            Arc::clone(&self.schema),
            self.options,
            self.from_ts,
            self.to_ts,
            self.symbol.clone(),
        );
        capsule::export_stream_capsule(py, Box::new(reader))
    }

    /// Path to the underlying `.lobz` or `.lobp` archive.
    #[getter]
    fn path(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }

    /// Optional inclusive lower timestamp bound.
    #[getter]
    #[allow(clippy::wrong_self_convention)]
    fn from_ts(&self) -> Option<i64> {
        self.from_ts
    }

    /// Optional inclusive upper timestamp bound.
    #[getter]
    fn to_ts(&self) -> Option<i64> {
        self.to_ts
    }

    /// Optional symbol filter.
    #[getter]
    fn symbol(&self) -> Option<&str> {
        self.symbol.as_deref()
    }

    /// Total rows recorded in the file header/footer (prior to filtering).
    #[getter]
    fn total_rows(&self) -> u64 {
        self.total_rows
    }

    /// List of `(name, data_type)` pairs describing the archive schema.
    #[getter]
    fn columns(&self) -> Vec<(String, String)> {
        columns_from_schema(&self.schema)
    }

    /// Deduplicated `symbol` values present in the archive (empty if no `symbol` column).
    #[getter]
    fn symbols(&self) -> Vec<String> {
        self.symbols.clone()
    }

    /// Whether the archive was encoded with embedded per-part resting book seeds.
    #[getter]
    fn seeded(&self) -> bool {
        self.seeded
    }

    fn __repr__(&self) -> String {
        format!(
            "LobzStream(path={:?}, total_rows={}, from_ts={:?}, to_ts={:?}, symbol={:?}, seeded={})",
            self.path.to_string_lossy(),
            self.total_rows,
            self.from_ts,
            self.to_ts,
            self.symbol,
            self.seeded,
        )
    }
}

/// Lazy Arrow `PyCapsule` stream replaying L2 events with exact live top-of-book
/// (`best_bid`, `best_bid_qty`, `best_ask`, `best_ask_qty`) from a `.lobz` or
/// `.lobp` archive.
#[pyclass(frozen, module = "lobz")]
pub struct LobzBboStream {
    path: PathBuf,
    options: Options,
    from_ts: Option<i64>,
    to_ts: Option<i64>,
    symbol: Option<String>,
    schema: SchemaRef,
    symbols: Vec<String>,
    seeded: bool,
}

#[pymethods]
impl LobzBboStream {
    /// Exports the BBO Arrow schema as a `PyCapsule` named `"arrow_schema"`.
    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        capsule::export_schema_capsule(py, self.schema.as_ref())
    }

    /// Exports a lazy streaming Arrow `RecordBatchReader` as a `PyCapsule` named
    /// `"arrow_array_stream"`.
    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        if let Some(req) = requested_schema {
            let requested = capsule::import_borrowed_schema(req)?;
            if requested != *self.schema {
                return Err(PyNotImplementedError::new_err(
                    "lobz.bbo does not support casting to a different requested_schema",
                ));
            }
        }
        let path = self.path.clone();
        let file = py.detach(move || File::open(&path)).map_err(PyErr::from)?;
        let reader = LobzBatchReader::new_bbo(
            file,
            Arc::clone(&self.schema),
            self.options,
            self.from_ts,
            self.to_ts,
            self.symbol.clone(),
        );
        capsule::export_stream_capsule(py, Box::new(reader))
    }

    /// Path to the underlying `.lobz` or `.lobp` archive.
    #[getter]
    fn path(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }

    /// Optional inclusive lower timestamp bound.
    #[getter]
    #[allow(clippy::wrong_self_convention)]
    fn from_ts(&self) -> Option<i64> {
        self.from_ts
    }

    /// Optional inclusive upper timestamp bound.
    #[getter]
    fn to_ts(&self) -> Option<i64> {
        self.to_ts
    }

    /// Optional symbol filter.
    #[getter]
    fn symbol(&self) -> Option<&str> {
        self.symbol.as_deref()
    }

    /// List of `(name, data_type)` pairs describing the emitted BBO schema.
    #[getter]
    fn columns(&self) -> Vec<(String, String)> {
        columns_from_schema(&self.schema)
    }

    /// Deduplicated `symbol` values present in the archive (empty if no `symbol` column).
    #[getter]
    fn symbols(&self) -> Vec<String> {
        self.symbols.clone()
    }

    /// Whether the archive was encoded with embedded per-part resting book seeds.
    #[getter]
    fn seeded(&self) -> bool {
        self.seeded
    }

    fn __repr__(&self) -> String {
        format!(
            "LobzBboStream(path={:?}, from_ts={:?}, to_ts={:?}, symbol={:?}, seeded={})",
            self.path.to_string_lossy(),
            self.from_ts,
            self.to_ts,
            self.symbol,
            self.seeded,
        )
    }
}

/// Opens a `.lobz` or `.lobp` archive for zero-copy streaming via the Arrow
/// `PyCapsule` Interface.
#[pyfunction]
#[allow(clippy::needless_pass_by_value, clippy::too_many_arguments)]
#[pyo3(signature = (
    path,
    *,
    from_ts = None,
    to_ts = None,
    symbol = None,
    workers = 1,
    rows = DEFAULT_READ_ROWS,
    max_bytes = DEFAULT_MAX_BYTES,
))]
fn scan(
    py: Python<'_>,
    path: PathBuf,
    from_ts: Option<i64>,
    to_ts: Option<i64>,
    symbol: Option<String>,
    workers: usize,
    rows: usize,
    max_bytes: usize,
) -> PyResult<LobzStream> {
    let options = Options {
        workers,
        rows,
        max_bytes,
        ..Options::default()
    };
    validate_options(options)?;
    if let (Some(lo), Some(hi)) = (from_ts, to_ts)
        && lo > hi
    {
        return Err(PyValueError::new_err("from_ts must be <= to_ts"));
    }

    let inspect_path = path.clone();
    let info = py
        .detach(move || -> lobz::Result<FileInfo> {
            let file = File::open(&inspect_path)?;
            options.inspect(BufReader::new(file))
        })
        .map_err(lobz_err_to_py)?;

    if symbol.is_some() && info.schema.index_of("symbol").is_err() {
        return Err(PyValueError::new_err(
            "cannot filter by symbol: schema has no `symbol` column",
        ));
    }

    Ok(LobzStream {
        path,
        options,
        from_ts,
        to_ts,
        symbol,
        schema: info.schema,
        total_rows: info.total_rows,
        symbols: info.symbols,
        seeded: info.seeded,
    })
}

/// Opens a `.lobz` or `.lobp` archive for zero-copy live top-of-book (BBO)
/// streaming via the Arrow `PyCapsule` Interface.
#[pyfunction]
#[allow(clippy::needless_pass_by_value, clippy::too_many_arguments)]
#[pyo3(signature = (
    path,
    *,
    from_ts = None,
    to_ts = None,
    symbol = None,
    workers = 1,
    rows = DEFAULT_READ_ROWS,
    max_bytes = DEFAULT_MAX_BYTES,
))]
fn bbo(
    py: Python<'_>,
    path: PathBuf,
    from_ts: Option<i64>,
    to_ts: Option<i64>,
    symbol: Option<String>,
    workers: usize,
    rows: usize,
    max_bytes: usize,
) -> PyResult<LobzBboStream> {
    let options = Options {
        workers,
        rows,
        max_bytes,
        ..Options::default()
    };
    validate_options(options)?;
    if let (Some(lo), Some(hi)) = (from_ts, to_ts)
        && lo > hi
    {
        return Err(PyValueError::new_err("from_ts must be <= to_ts"));
    }

    let inspect_path = path.clone();
    let info = py
        .detach(move || -> lobz::Result<FileInfo> {
            let file = File::open(&inspect_path)?;
            options.inspect(BufReader::new(file))
        })
        .map_err(lobz_err_to_py)?;

    if symbol.is_some() && info.schema.index_of("symbol").is_err() {
        return Err(PyValueError::new_err(
            "cannot filter by symbol: schema has no `symbol` column",
        ));
    }
    if symbol.is_none() && info.symbols.len() > 1 {
        return Err(PyValueError::new_err(
            "symbol filter required for multi-book BBO replay",
        ));
    }

    Ok(LobzBboStream {
        path,
        options,
        from_ts,
        to_ts,
        symbol,
        schema: bbo_schema(),
        symbols: info.symbols,
        seeded: info.seeded,
    })
}

/// Seeks in O(1) to the first part overlapping `from_ts` and `symbol`, decoding
/// only its embedded starting resting book seed(s).
#[pyfunction]
#[allow(clippy::needless_pass_by_value)]
#[pyo3(signature = (
    path,
    *,
    from_ts = None,
    symbol = None,
    max_bytes = DEFAULT_MAX_BYTES,
))]
fn seed(
    py: Python<'_>,
    path: PathBuf,
    from_ts: Option<i64>,
    symbol: Option<String>,
    max_bytes: usize,
) -> PyResult<Option<Bound<'_, PyDict>>> {
    let options = Options {
        max_bytes,
        ..Options::default()
    };
    validate_options(options)?;

    let part_seed = py
        .detach(move || -> lobz::Result<Option<PartBookSeed>> {
            let file = File::open(&path)?;
            options.decode_seed_filtered(BufReader::new(file), from_ts, symbol.as_deref())
        })
        .map_err(lobz_err_to_py)?;

    part_seed
        .as_ref()
        .map(|ps| part_book_seed_to_dict(py, ps))
        .transpose()
}

/// Reads metadata (`format`, `version`, `total_bytes`, `total_rows`, `min_ts`,
/// `max_ts`, `parts`, `columns`, `symbols`, and `seeded`) in O(1) without
/// decoding part payloads.
#[pyfunction]
#[allow(clippy::needless_pass_by_value)]
#[pyo3(signature = (
    path,
    *,
    rows = DEFAULT_READ_ROWS,
    max_bytes = DEFAULT_MAX_BYTES,
))]
fn info(
    py: Python<'_>,
    path: PathBuf,
    rows: usize,
    max_bytes: usize,
) -> PyResult<Bound<'_, PyDict>> {
    let options = Options {
        workers: 1,
        rows,
        max_bytes,
        ..Options::default()
    };
    validate_options(options)?;

    let file_info = py
        .detach(move || -> lobz::Result<FileInfo> {
            let file = File::open(&path)?;
            options.inspect(BufReader::new(file))
        })
        .map_err(lobz_err_to_py)?;

    file_info_to_dict(py, &file_info)
}

/// Encodes any Arrow `PyCapsule` stream object (`__arrow_c_stream__`) atomically
/// into a `.lobz` (default) or `.lobp` (`single=True`) archive.
///
/// Set `fast=True` to use the single-pass `EncodeMode::Fast` encoder (faster
/// encoding with slightly larger output, 100% wire-compatible with LOBZ v1).
/// Set `seed=True` to embed per-part starting resting book seeds for O(1)
/// mid-file BBO reconstruction.
#[pyfunction]
#[allow(clippy::needless_pass_by_value, clippy::too_many_arguments)]
#[pyo3(signature = (
    data,
    path,
    *,
    rows = DEFAULT_PACK_ROWS,
    workers = 1,
    single = false,
    fast = false,
    seed = false,
    max_bytes = DEFAULT_MAX_BYTES,
))]
fn pack<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    path: PathBuf,
    rows: usize,
    workers: usize,
    single: bool,
    fast: bool,
    seed: bool,
    max_bytes: usize,
) -> PyResult<Bound<'py, PyList>> {
    let options = Options {
        workers,
        rows,
        max_bytes,
        ..Options::default()
    }
    .with_seed(seed);
    validate_options(options)?;

    let reader = capsule::import_stream(data)?;
    let schema = reader.schema();
    let format = if single {
        Format::Single
    } else {
        Format::Blocked
    };
    let mode = if fast {
        EncodeMode::Fast
    } else {
        EncodeMode::Optimal
    };

    let parts = py
        .detach(move || -> lobz::Result<Vec<PartMeta>> {
            let dir = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let tmp = NamedTempFile::new_in(dir)?;
            let parts = {
                let mut dst = BufWriter::new(tmp.as_file());
                let batches = NormalizedBatchIter::new(reader, &schema);
                let parts = options.encode_with_mode(batches, &mut dst, format, mode)?;
                dst.flush()?;
                parts
            };
            tmp.persist(&path).map_err(|err| err.error)?;
            Ok(parts)
        })
        .map_err(lobz_err_to_py)?;

    parts_to_list(py, &parts)
}

/// Verifies container CRC32, footer index consistency, per-part CRC32, and
/// full lossless decoding of every part, returning the file info dict.
#[pyfunction]
#[allow(clippy::needless_pass_by_value)]
#[pyo3(signature = (
    path,
    *,
    workers = 1,
    rows = DEFAULT_READ_ROWS,
    max_bytes = DEFAULT_MAX_BYTES,
))]
fn verify(
    py: Python<'_>,
    path: PathBuf,
    workers: usize,
    rows: usize,
    max_bytes: usize,
) -> PyResult<Bound<'_, PyDict>> {
    let options = Options {
        workers,
        rows,
        max_bytes,
        ..Options::default()
    };
    validate_options(options)?;

    let file_info = py
        .detach(move || -> lobz::Result<FileInfo> {
            let file = File::open(&path)?;
            options.verify(BufReader::new(file))
        })
        .map_err(lobz_err_to_py)?;

    file_info_to_dict(py, &file_info)
}

/// Crash-safe prefix recovery for truncated or partially corrupted `LOBZ` v1
/// containers, writing the intact prefix with a rebuilt `LOBX` footer atomically
/// to `dst` and returning a salvage report dict.
#[pyfunction]
#[allow(clippy::needless_pass_by_value)]
#[pyo3(signature = (
    src,
    dst,
    *,
    workers = 1,
    rows = DEFAULT_READ_ROWS,
    max_bytes = DEFAULT_MAX_BYTES,
))]
fn salvage(
    py: Python<'_>,
    src: PathBuf,
    dst: PathBuf,
    workers: usize,
    rows: usize,
    max_bytes: usize,
) -> PyResult<Bound<'_, PyDict>> {
    let options = Options {
        workers,
        rows,
        max_bytes,
        ..Options::default()
    };
    validate_options(options)?;

    let report = py
        .detach(move || -> lobz::Result<SalvageReport> {
            let src_file = File::open(&src)?;
            let dir = dst
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let tmp = NamedTempFile::new_in(dir)?;
            let report = {
                let mut reader = BufReader::new(src_file);
                let mut writer = BufWriter::new(tmp.as_file());
                let report = options.salvage(&mut reader, &mut writer)?;
                writer.flush()?;
                report
            };
            tmp.persist(&dst).map_err(|err| err.error)?;
            Ok(report)
        })
        .map_err(lobz_err_to_py)?;

    salvage_report_to_dict(py, &report)
}

#[pymodule]
#[pyo3(name = "_lobz")]
fn lobz_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<LobzStream>()?;
    m.add_class::<LobzBboStream>()?;
    m.add_function(wrap_pyfunction!(scan, m)?)?;
    m.add_function(wrap_pyfunction!(bbo, m)?)?;
    m.add_function(wrap_pyfunction!(seed, m)?)?;
    m.add_function(wrap_pyfunction!(info, m)?)?;
    m.add_function(wrap_pyfunction!(pack, m)?)?;
    m.add_function(wrap_pyfunction!(verify, m)?)?;
    m.add_function(wrap_pyfunction!(salvage, m)?)?;
    Ok(())
}
