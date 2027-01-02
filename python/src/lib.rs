//! Zero-copy Python Arrow C Data Interface bindings for `lobz`.

#![deny(unsafe_code)]

mod capsule;
mod stream;

use arrow_array::RecordBatchReader;
use arrow_schema::SchemaRef;
use lobz::{EncodeMode, Error, FileInfo, Format, Options, PartMeta};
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
use stream::{LobzBatchReader, NormalizedBatchIter};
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

    fn __repr__(&self) -> String {
        format!(
            "LobzStream(path={:?}, total_rows={}, from_ts={:?}, to_ts={:?}, symbol={:?})",
            self.path.to_string_lossy(),
            self.total_rows,
            self.from_ts,
            self.to_ts,
            self.symbol,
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
    })
}

/// Reads metadata (`format`, `version`, `total_bytes`, `total_rows`, `min_ts`,
/// `max_ts`, `parts`, and `columns`) in O(1) without decoding part payloads.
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
#[pyfunction]
#[allow(clippy::needless_pass_by_value)]
#[pyo3(signature = (
    data,
    path,
    *,
    rows = DEFAULT_PACK_ROWS,
    workers = 1,
    single = false,
    fast = false,
    max_bytes = DEFAULT_MAX_BYTES,
))]
#[allow(clippy::too_many_arguments)]
fn pack<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    path: PathBuf,
    rows: usize,
    workers: usize,
    single: bool,
    fast: bool,
    max_bytes: usize,
) -> PyResult<Bound<'py, PyList>> {
    let options = Options {
        workers,
        rows,
        max_bytes,
    };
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

#[pymodule]
#[pyo3(name = "_lobz")]
fn lobz_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<LobzStream>()?;
    m.add_function(wrap_pyfunction!(scan, m)?)?;
    m.add_function(wrap_pyfunction!(info, m)?)?;
    m.add_function(wrap_pyfunction!(pack, m)?)?;
    m.add_function(wrap_pyfunction!(verify, m)?)?;
    Ok(())
}
