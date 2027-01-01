//! Arrow `PyCapsule` Interface (`__arrow_c_schema__` and `__arrow_c_stream__`)
//! FFI boundary.
//!
//! This module is the sole location permitted to contain `unsafe` code in the
//! Python bindings crate. Ownership follows the Arrow `PyCapsule` specification:
//!
//! - Exported capsules heap-allocate `FFI_ArrowSchema` or `FFI_ArrowArrayStream`
//!   via `Box` and attach a C destructor that frees the `Box` when Python
//!   garbage-collects the capsule. Because Arrow's `Drop` implementations check
//!   `release.is_some()`, a consumed capsule (whose `release` callback was set
//!   to `NULL` by the consumer) only frees the outer `Box` without double-freeing,
//!   while an unconsumed capsule invokes the C release callback and frees cleanly.
//! - Imported stream capsules transfer ownership via
//!   [`FFI_ArrowArrayStream::from_raw`], which atomically replaces the capsule's
//!   struct with an empty released struct (`release = NULL`) while holding the
//!   GIL, leaving the capsule name intact for the producer's destructor.

use arrow_array::{
    RecordBatchReader,
    ffi_stream::{FFI_ArrowArrayStream, RecordBatchStreamReader},
};
use arrow_schema::{Schema, ffi::FFI_ArrowSchema};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    ffi,
    prelude::*,
    types::{PyCapsule, PyCapsuleMethods},
};
use std::{
    ffi::{CStr, c_void},
    panic::AssertUnwindSafe,
    ptr::NonNull,
};

/// Standard Arrow `PyCapsule` name for a C Data Interface `ArrowSchema`.
pub const ARROW_SCHEMA_CAPSULE_NAME: &CStr = c"arrow_schema";
/// Standard Arrow `PyCapsule` name for a C Stream Interface `ArrowArrayStream`.
pub const ARROW_STREAM_CAPSULE_NAME: &CStr = c"arrow_array_stream";

#[allow(unsafe_code)]
unsafe extern "C" fn release_schema_capsule(capsule: *mut ffi::PyObject) {
    if capsule.is_null() {
        return;
    }
    // SAFETY: CPython invokes a PyCapsule destructor only with a valid borrowed
    // pointer to the capsule being destroyed. Querying the capsule's current
    // name and retrieving its pointer with that same name succeeds even if a
    // consumer renamed the capsule (e.g. to mark it consumed).
    let ptr = unsafe {
        let name = ffi::PyCapsule_GetName(capsule);
        ffi::PyCapsule_GetPointer(capsule, name)
    };
    if ptr.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `export_schema_capsule` allocated `Box<FFI_ArrowSchema>` with
        // `Box::into_raw` and handed exclusive ownership to this capsule. CPython
        // calls this destructor at most once when refcount drops to zero. Dropping
        // `Box<FFI_ArrowSchema>` invokes Arrow's `release` callback if and only if
        // `release` is still `Some` (unconsumed), and frees the outer `Box` either
        // way. `catch_unwind` prevents any panic from crossing the C FFI boundary.
        unsafe {
            drop(Box::from_raw(ptr.cast::<FFI_ArrowSchema>()));
        }
    }));
}

#[allow(unsafe_code)]
unsafe extern "C" fn release_stream_capsule(capsule: *mut ffi::PyObject) {
    if capsule.is_null() {
        return;
    }
    // SAFETY: CPython invokes a PyCapsule destructor only with a valid borrowed
    // pointer to the capsule being destroyed. Passing the capsule's current
    // name to `PyCapsule_GetPointer` retrieves the stored pointer even if a
    // consumer renamed the capsule after moving the stream out.
    let ptr = unsafe {
        let name = ffi::PyCapsule_GetName(capsule);
        ffi::PyCapsule_GetPointer(capsule, name)
    };
    if ptr.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `export_stream_capsule` allocated `Box<FFI_ArrowArrayStream>`
        // with `Box::into_raw` and handed exclusive ownership to this capsule.
        // CPython calls this destructor at most once when refcount drops to zero.
        // Dropping `Box<FFI_ArrowArrayStream>` invokes the C stream `release`
        // callback if and only if `release` is still `Some` (unconsumed), and frees
        // the outer `Box` either way. `catch_unwind` prevents unwinding across FFI.
        unsafe {
            drop(Box::from_raw(ptr.cast::<FFI_ArrowArrayStream>()));
        }
    }));
}

/// Exports an Arrow [`Schema`] as a Python `PyCapsule` named `"arrow_schema"`.
#[allow(unsafe_code)]
pub fn export_schema_capsule<'py>(
    py: Python<'py>,
    schema: &Schema,
) -> PyResult<Bound<'py, PyCapsule>> {
    let ffi_schema = FFI_ArrowSchema::try_from(schema)
        .map_err(|err| PyValueError::new_err(format!("failed to export Arrow schema: {err}")))?;
    let raw = Box::into_raw(Box::new(ffi_schema));
    let ptr = NonNull::new(raw.cast::<c_void>()).expect("Box::into_raw is never null");
    // SAFETY: `ptr` points to a valid heap-allocated `FFI_ArrowSchema` owned by
    // the capsule until `release_schema_capsule` frees it; `ARROW_SCHEMA_CAPSULE_NAME`
    // is a `'static` NUL-terminated C string; `FFI_ArrowSchema: Send` so the
    // destructor is safe to invoke from any thread.
    let res = unsafe {
        PyCapsule::new_with_pointer_and_destructor(
            py,
            ptr,
            ARROW_SCHEMA_CAPSULE_NAME,
            Some(release_schema_capsule),
        )
    };
    match res {
        Ok(capsule) => Ok(capsule),
        Err(err) => {
            // SAFETY: `PyCapsule_New` failed, so Python never took ownership of `raw`.
            unsafe { drop(Box::from_raw(raw)) };
            Err(err)
        }
    }
}

/// Exports a boxed Arrow [`RecordBatchReader`] as a Python `PyCapsule` named
/// `"arrow_array_stream"`.
#[allow(unsafe_code)]
pub fn export_stream_capsule(
    py: Python<'_>,
    reader: Box<dyn RecordBatchReader + Send>,
) -> PyResult<Bound<'_, PyCapsule>> {
    let ffi_stream = FFI_ArrowArrayStream::new(reader);
    let raw = Box::into_raw(Box::new(ffi_stream));
    let ptr = NonNull::new(raw.cast::<c_void>()).expect("Box::into_raw is never null");
    // SAFETY: `ptr` points to a valid heap-allocated `FFI_ArrowArrayStream`
    // owned by the capsule until `release_stream_capsule` frees it;
    // `ARROW_STREAM_CAPSULE_NAME` is a `'static` NUL-terminated C string;
    // `FFI_ArrowArrayStream: Send` so the destructor is safe from any thread.
    let res = unsafe {
        PyCapsule::new_with_pointer_and_destructor(
            py,
            ptr,
            ARROW_STREAM_CAPSULE_NAME,
            Some(release_stream_capsule),
        )
    };
    match res {
        Ok(capsule) => Ok(capsule),
        Err(err) => {
            // SAFETY: `PyCapsule_New` failed, so Python never took ownership of `raw`.
            unsafe { drop(Box::from_raw(raw)) };
            Err(err)
        }
    }
}

/// Inspects a borrowed `"arrow_schema"` `PyCapsule` (such as `requested_schema`)
/// without taking ownership or releasing it.
#[allow(unsafe_code)]
pub fn import_borrowed_schema(obj: &Bound<'_, PyAny>) -> PyResult<Schema> {
    let capsule = obj.cast::<PyCapsule>().map_err(|_| {
        PyTypeError::new_err("requested_schema must be an Arrow PyCapsule named 'arrow_schema'")
    })?;
    let ptr = capsule
        .pointer_checked(Some(ARROW_SCHEMA_CAPSULE_NAME))
        .map_err(|_| {
            PyValueError::new_err("requested_schema PyCapsule must be named 'arrow_schema'")
        })?;
    let raw_schema = ptr.cast::<FFI_ArrowSchema>();
    if !raw_schema.as_ptr().is_aligned() {
        return Err(PyValueError::new_err(
            "requested_schema PyCapsule pointer is not properly aligned",
        ));
    }
    // SAFETY: `capsule` is verified to be a valid PyCapsule named `"arrow_schema"`
    // pointing to an aligned `FFI_ArrowSchema`. The GIL is held while borrowing
    // `ffi_schema` and `capsule` stays alive on the stack for this call. We only
    // read through `&FFI_ArrowSchema` and never move or release it.
    let ffi_schema = unsafe { raw_schema.as_ref() };
    if ffi_schema.release().is_none() {
        return Err(PyValueError::new_err(
            "requested_schema PyCapsule has already been released",
        ));
    }
    Schema::try_from(ffi_schema)
        .map_err(|err| PyValueError::new_err(format!("invalid Arrow schema capsule: {err}")))
}

/// Imports an Arrow stream from any Python object implementing the Arrow
/// `PyCapsule` Interface (`__arrow_c_stream__`).
#[allow(unsafe_code)]
pub fn import_stream(data: &Bound<'_, PyAny>) -> PyResult<RecordBatchStreamReader> {
    let export_fn = data.getattr("__arrow_c_stream__").map_err(|_| {
        PyTypeError::new_err(
            "data object does not implement the Arrow PyCapsule interface (__arrow_c_stream__)",
        )
    })?;
    let capsule_obj = export_fn.call0()?;
    let capsule = capsule_obj
        .cast::<PyCapsule>()
        .map_err(|_| PyTypeError::new_err("__arrow_c_stream__() did not return a PyCapsule"))?;
    let ptr = capsule
        .pointer_checked(Some(ARROW_STREAM_CAPSULE_NAME))
        .map_err(|_| {
            PyValueError::new_err(
                "__arrow_c_stream__() PyCapsule must be named 'arrow_array_stream'",
            )
        })?;
    let raw_stream = ptr.cast::<FFI_ArrowArrayStream>();
    if !raw_stream.as_ptr().is_aligned() {
        return Err(PyValueError::new_err(
            "arrow_array_stream PyCapsule pointer is not properly aligned",
        ));
    }
    // SAFETY: `capsule` is verified to be a valid PyCapsule named
    // `"arrow_array_stream"` pointing to an aligned, initialized
    // `FFI_ArrowArrayStream`, and the GIL prevents concurrent Python access to
    // the capsule during the move. `FFI_ArrowArrayStream::from_raw` atomically
    // moves the stream out and writes `FFI_ArrowArrayStream::empty()` (`release
    // = None`) back in place, so the producer's capsule destructor will free
    // only the outer struct without double-releasing, while the returned
    // `RecordBatchStreamReader` takes sole responsibility for calling `release`.
    let ffi_stream = unsafe { FFI_ArrowArrayStream::from_raw(raw_stream.as_ptr()) };
    RecordBatchStreamReader::try_new(ffi_stream)
        .map_err(|err| PyValueError::new_err(format!("failed to import Arrow stream: {err}")))
}
