//! Streaming Arrow `RecordBatchReader` backed by a bounded background decoder
//! thread, plus string-view normalization for Polars/Arrow stream imports.

use arrow_array::{
    Array, ArrayRef, LargeStringArray, RecordBatch, RecordBatchOptions, RecordBatchReader,
    StringArray, StringViewArray, builder::StringBuilder,
};
use arrow_buffer::{Buffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use lobz::Options;
use std::{
    fs::File,
    io::{self, BufReader},
    sync::{
        Arc,
        mpsc::{Receiver, sync_channel},
    },
    thread::{self, JoinHandle},
};

struct StreamInit {
    file: File,
    options: Options,
    from_ts: Option<i64>,
    to_ts: Option<i64>,
    symbol: Option<String>,
}

enum ReaderState {
    /// File is open, but no background thread has been spawned yet. If the
    /// Arrow stream capsule is dropped unconsumed, zero decoder work happens.
    Idle(Option<StreamInit>),
    /// Background thread is streaming batches into a bounded channel.
    Running {
        rx: Option<Receiver<Result<RecordBatch, ArrowError>>>,
        handle: Option<JoinHandle<()>>,
    },
    /// Stream has reached EOF or errored and joined its worker thread.
    Finished,
}

/// Pull-based [`RecordBatchReader`] streaming decoded parts lazily from a
/// `LOBP` or `LOBZ` file without materializing the entire file in memory.
pub struct LobzBatchReader {
    schema: SchemaRef,
    state: ReaderState,
}

impl LobzBatchReader {
    pub fn new(
        file: File,
        schema: SchemaRef,
        options: Options,
        from_ts: Option<i64>,
        to_ts: Option<i64>,
        symbol: Option<String>,
    ) -> Self {
        Self {
            schema,
            state: ReaderState::Idle(Some(StreamInit {
                file,
                options,
                from_ts,
                to_ts,
                symbol,
            })),
        }
    }

    fn start(&mut self, init: StreamInit) -> Result<(), ArrowError> {
        let capacity = init.options.workers.clamp(2, 8);
        let (tx, rx) = sync_channel::<Result<RecordBatch, ArrowError>>(capacity);
        let handle = thread::Builder::new()
            .name("lobz-decode".to_string())
            .spawn(move || {
                let reader = BufReader::new(init.file);
                let mut cancelled = false;
                let mut emit = |batch: RecordBatch| -> lobz::Result<()> {
                    if tx.send(Ok(batch)).is_err() {
                        cancelled = true;
                        return Err(lobz::Error::Io(io::Error::new(
                            io::ErrorKind::BrokenPipe,
                            "stream consumer closed",
                        )));
                    }
                    Ok(())
                };
                let res = if init.from_ts.is_some() || init.to_ts.is_some() || init.symbol.is_some()
                {
                    init.options.decode_filtered(
                        reader,
                        init.from_ts,
                        init.to_ts,
                        init.symbol.as_deref(),
                        &mut emit,
                    )
                } else {
                    init.options.decode(reader, &mut emit)
                };
                if !cancelled && let Err(err) = res {
                    let _ = tx.send(Err(lobz_error_to_arrow(err)));
                }
            })
            .map_err(|err| {
                ArrowError::IoError(
                    sanitize_nul(&format!("failed to spawn lobz decoder thread: {err}")),
                    err,
                )
            })?;
        self.state = ReaderState::Running {
            rx: Some(rx),
            handle: Some(handle),
        };
        Ok(())
    }
}

impl Iterator for LobzBatchReader {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if let ReaderState::Idle(ref mut slot) = self.state {
            let Some(init) = slot.take() else {
                self.state = ReaderState::Finished;
                return None;
            };
            if let Err(err) = self.start(init) {
                self.state = ReaderState::Finished;
                return Some(Err(err));
            }
        }

        let recv_result = match &self.state {
            ReaderState::Running { rx: Some(rx), .. } => rx.recv(),
            ReaderState::Running { rx: None, .. } | ReaderState::Finished => return None,
            ReaderState::Idle(_) => unreachable!("Idle transitioned above"),
        };

        if let Ok(item) = recv_result {
            if item.is_err() {
                let _ = self.finish_and_join();
            }
            Some(item)
        } else {
            // Sender closed: join the thread to surface any unexpected panic.
            if let Err(panic_err) = self.finish_and_join() {
                return Some(Err(panic_err));
            }
            None
        }
    }
}

impl LobzBatchReader {
    fn finish_and_join(&mut self) -> Result<(), ArrowError> {
        if let ReaderState::Running {
            ref mut rx,
            ref mut handle,
        } = self.state
        {
            // Drop receiver first so any blocked sender wakes up immediately.
            drop(rx.take());
            let join_res = handle.take().map(JoinHandle::join);
            self.state = ReaderState::Finished;
            if let Some(Err(_)) = join_res {
                return Err(ArrowError::ExternalError(
                    "lobz decoder thread panicked".into(),
                ));
            }
        } else {
            self.state = ReaderState::Finished;
        }
        Ok(())
    }
}

impl Drop for LobzBatchReader {
    fn drop(&mut self) {
        let _ = self.finish_and_join();
    }
}

impl RecordBatchReader for LobzBatchReader {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

/// Sanitizes error strings for `arrow_array::ffi_stream`, which constructs a
/// `CString` for `get_last_error` and would panic on interior NUL bytes.
fn sanitize_nul(msg: &str) -> String {
    if msg.contains('\0') {
        msg.replace('\0', "\\0")
    } else {
        msg.to_string()
    }
}

fn lobz_error_to_arrow(err: lobz::Error) -> ArrowError {
    match err {
        lobz::Error::Io(io_err) => {
            let msg = sanitize_nul(&format!("lobz I/O error: {io_err}"));
            ArrowError::IoError(msg, io_err)
        }
        other => ArrowError::ExternalError(sanitize_nul(&other.to_string()).into()),
    }
}

/// Iterator adapter that normalizes `Utf8View` (exported by Polars 1.x/2.x for
/// `pl.String`) and `LargeUtf8` columns to standard Arrow `Utf8`, while passing
/// batches with no string-view / large-string columns through zero-copy.
pub struct NormalizedBatchIter<I> {
    inner: I,
    target_schema: Option<SchemaRef>,
}

impl<I> NormalizedBatchIter<I> {
    pub fn new(inner: I, schema: &SchemaRef) -> Self {
        let needs_normalization = schema
            .fields()
            .iter()
            .any(|f| matches!(f.data_type(), DataType::Utf8View | DataType::LargeUtf8));
        let target_schema = if needs_normalization {
            let fields: Vec<Field> = schema
                .fields()
                .iter()
                .map(|f| match f.data_type() {
                    DataType::Utf8View | DataType::LargeUtf8 => {
                        Field::new(f.name(), DataType::Utf8, f.is_nullable())
                            .with_metadata(f.metadata().clone())
                    }
                    _ => f.as_ref().clone(),
                })
                .collect();
            Some(Arc::new(
                Schema::new(fields).with_metadata(schema.metadata().clone()),
            ))
        } else {
            None
        };
        Self {
            inner,
            target_schema,
        }
    }
}

impl<I: Iterator<Item = Result<RecordBatch, ArrowError>>> Iterator for NormalizedBatchIter<I> {
    type Item = lobz::Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        let batch = match self.inner.next()? {
            Ok(b) => b,
            Err(ArrowError::IoError(_, io_err)) => return Some(Err(lobz::Error::Io(io_err))),
            Err(err) => {
                return Some(Err(lobz::Error::InvalidInput(format!(
                    "Arrow input stream error: {err}"
                ))));
            }
        };

        let Some(ref target_schema) = self.target_schema else {
            return Some(Ok(batch));
        };

        Some(normalize_batch(&batch, target_schema))
    }
}

fn normalize_batch(batch: &RecordBatch, target_schema: &SchemaRef) -> lobz::Result<RecordBatch> {
    let mut columns = Vec::with_capacity(batch.num_columns());
    for col in batch.columns() {
        match col.data_type() {
            DataType::Utf8View => {
                let arr = col
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .ok_or_else(|| {
                        lobz::Error::UnsupportedSchema("expected StringViewArray".to_string())
                    })?;
                columns.push(string_view_to_utf8(arr)?);
            }
            DataType::LargeUtf8 => {
                let arr = col
                    .as_any()
                    .downcast_ref::<LargeStringArray>()
                    .ok_or_else(|| {
                        lobz::Error::UnsupportedSchema("expected LargeStringArray".to_string())
                    })?;
                columns.push(large_string_to_utf8(arr)?);
            }
            _ => columns.push(Arc::clone(col)),
        }
    }
    let opts = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    Ok(RecordBatch::try_new_with_options(
        Arc::clone(target_schema),
        columns,
        &opts,
    )?)
}

fn build_constant_utf8(value: &str, rows: usize) -> lobz::Result<ArrayRef> {
    let step = value.len();
    let total = rows.checked_mul(step).ok_or(lobz::Error::LimitExceeded(
        "string column byte length overflow",
    ))?;
    if i32::try_from(total).is_err() {
        return Err(lobz::Error::LimitExceeded(
            "string column exceeds i32::MAX bytes for Arrow Utf8",
        ));
    }
    let rows_i32 = i32::try_from(rows)
        .map_err(|_| lobz::Error::LimitExceeded("row count exceeds i32::MAX for Arrow Utf8"))?;
    let step_i32 = i32::try_from(step).map_err(|_| {
        lobz::Error::LimitExceeded("string column exceeds i32::MAX bytes for Arrow Utf8")
    })?;
    let offsets: Vec<i32> = (0..=rows_i32).map(|i| i * step_i32).collect();
    let mut values = vec![0u8; total];
    if step > 0 && rows > 0 {
        values[..step].copy_from_slice(value.as_bytes());
        let mut filled = step;
        while filled < total {
            let copy = filled.min(total - filled);
            values.copy_within(..copy, filled);
            filled += copy;
        }
    }
    Ok(Arc::new(StringArray::try_new(
        OffsetBuffer::new(ScalarBuffer::from(offsets)),
        Buffer::from_vec(values),
        None,
    )?))
}

#[inline]
fn view_len(view: u128) -> usize {
    let b = view.to_le_bytes();
    u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize
}

fn string_view_to_utf8(arr: &StringViewArray) -> lobz::Result<ArrayRef> {
    let rows = arr.len();
    if arr.null_count() == 0 {
        if rows == 0 {
            return Ok(Arc::new(StringBuilder::new().finish()));
        }
        let views = arr.views();
        let first_view = views[0];
        // Fast path 1: constant column (e.g. `exchange`, `symbol`) — identical u128 views
        // guarantee identical strings for both inline (<=12 B) and buffered (>12 B) views.
        if views.iter().all(|&v| v == first_view) {
            return build_constant_utf8(arr.value(0), rows);
        }

        let mut total_bytes: usize = 0;
        let mut all_inline = true;
        let mut all_len3 = true;
        for &v in views {
            let len = view_len(v);
            total_bytes = total_bytes
                .checked_add(len)
                .ok_or(lobz::Error::LimitExceeded(
                    "string column byte length overflow",
                ))?;
            all_inline &= len <= 12;
            all_len3 &= len == 3;
        }
        if i32::try_from(total_bytes).is_err() {
            return Err(lobz::Error::LimitExceeded(
                "string column exceeds i32::MAX bytes for Arrow Utf8",
            ));
        }

        // Fast path 2: fixed 3-byte inline strings (e.g. `side` = "bid" / "ask").
        if all_len3 {
            let rows_i32 = i32::try_from(rows).map_err(|_| {
                lobz::Error::LimitExceeded("row count exceeds i32::MAX for Arrow Utf8")
            })?;
            let offsets: Vec<i32> = (0..=rows_i32).map(|i| i * 3).collect();
            let mut values = vec![0u8; total_bytes];
            for (dst, &v) in values.as_chunks_mut::<3>().0.iter_mut().zip(views.iter()) {
                let b = v.to_le_bytes();
                *dst = [b[4], b[5], b[6]];
            }
            return Ok(Arc::new(StringArray::try_new(
                OffsetBuffer::new(ScalarBuffer::from(offsets)),
                Buffer::from_vec(values),
                None,
            )?));
        }

        // Fast path 3: variable-length inline strings (<= 12 B), zero data-buffer lookups.
        if all_inline {
            let mut offsets = Vec::with_capacity(rows + 1);
            let mut values = Vec::with_capacity(total_bytes);
            offsets.push(0i32);
            let mut off = 0i32;
            for &v in views {
                let b = v.to_le_bytes();
                let len = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                let len_usize = len as usize;
                values.extend_from_slice(&b[4..4 + len_usize]);
                off += i32::try_from(len).unwrap_or(0);
                offsets.push(off);
            }
            return Ok(Arc::new(StringArray::try_new(
                OffsetBuffer::new(ScalarBuffer::from(offsets)),
                Buffer::from_vec(values),
                None,
            )?));
        }

        let mut builder = StringBuilder::with_capacity(rows, total_bytes);
        for i in 0..rows {
            builder.append_value(arr.value(i));
        }
        return Ok(Arc::new(builder.finish()));
    }

    let mut total_bytes: usize = 0;
    for s in arr.iter().flatten() {
        total_bytes = total_bytes
            .checked_add(s.len())
            .ok_or(lobz::Error::LimitExceeded(
                "string column byte length overflow",
            ))?;
    }
    if i32::try_from(total_bytes).is_err() {
        return Err(lobz::Error::LimitExceeded(
            "string column exceeds i32::MAX bytes for Arrow Utf8",
        ));
    }
    let mut builder = StringBuilder::with_capacity(rows, total_bytes);
    for opt in arr {
        builder.append_option(opt);
    }
    Ok(Arc::new(builder.finish()))
}

fn large_string_to_utf8(arr: &LargeStringArray) -> lobz::Result<ArrayRef> {
    let rows = arr.len();
    let offsets = arr.value_offsets();
    let base = offsets[0];
    let total_bytes = usize::try_from(offsets[rows] - base)
        .map_err(|_| lobz::Error::LimitExceeded("string column byte length overflow"))?;
    if i32::try_from(total_bytes).is_err() {
        return Err(lobz::Error::LimitExceeded(
            "string column exceeds i32::MAX bytes for Arrow Utf8",
        ));
    }
    if arr.null_count() == 0 {
        let base_usize = usize::try_from(base)
            .map_err(|_| lobz::Error::LimitExceeded("string column byte length overflow"))?;
        let mut out_offsets = Vec::with_capacity(rows + 1);
        for &o in offsets {
            let rel = i32::try_from(o - base).map_err(|_| {
                lobz::Error::LimitExceeded("string column exceeds i32::MAX bytes for Arrow Utf8")
            })?;
            out_offsets.push(rel);
        }
        let values = arr.values().slice_with_length(base_usize, total_bytes);
        return Ok(Arc::new(StringArray::try_new(
            OffsetBuffer::new(ScalarBuffer::from(out_offsets)),
            values,
            None,
        )?));
    }
    let mut builder = StringBuilder::with_capacity(rows, total_bytes);
    for opt in arr {
        builder.append_option(opt);
    }
    Ok(Arc::new(builder.finish()))
}
