//! Streaming Arrow `RecordBatchReader` backed by a bounded background decoder
//! thread (for both full L2 scans and live BBO replay), plus view/large
//! string & binary normalization for Polars/Arrow stream imports.

use arrow_array::{
    Array, ArrayRef, BinaryArray, BinaryViewArray, Float64Array, Int64Array, LargeBinaryArray,
    LargeStringArray, RecordBatch, RecordBatchOptions, RecordBatchReader, StringArray,
    StringViewArray,
    builder::{BinaryBuilder, BooleanBuilder, Float64Builder, StringBuilder},
};
use arrow_buffer::{Buffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use lobz::{BookState, Options, core::BookEvent};
use std::{
    fs::File,
    io::{self, BufReader},
    sync::{
        Arc,
        mpsc::{Receiver, SyncSender, sync_channel},
    },
    thread::{self, JoinHandle},
};

const BBO_BATCH_ROWS: usize = 65_536;

/// Returns the fixed Arrow schema emitted by [`LobzBboBatchReader`] / `lobz.bbo`.
pub fn bbo_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("is_bid", DataType::Boolean, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
        Field::new("best_bid", DataType::Float64, true),
        Field::new("best_bid_qty", DataType::Float64, true),
        Field::new("best_ask", DataType::Float64, true),
        Field::new("best_ask_qty", DataType::Float64, true),
    ]))
}

#[derive(Clone, Copy)]
enum StreamKind {
    Scan,
    Bbo,
}

struct StreamInit {
    kind: StreamKind,
    file: File,
    schema: SchemaRef,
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

/// Pull-based [`RecordBatchReader`] streaming decoded parts or live BBO rows
/// lazily from a `LOBP` or `LOBZ` file without materializing the entire file
/// in memory.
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
        Self::with_kind(
            StreamKind::Scan,
            file,
            schema,
            options,
            from_ts,
            to_ts,
            symbol,
        )
    }

    pub fn new_bbo(
        file: File,
        schema: SchemaRef,
        options: Options,
        from_ts: Option<i64>,
        to_ts: Option<i64>,
        symbol: Option<String>,
    ) -> Self {
        Self::with_kind(
            StreamKind::Bbo,
            file,
            schema,
            options,
            from_ts,
            to_ts,
            symbol,
        )
    }

    fn with_kind(
        kind: StreamKind,
        file: File,
        schema: SchemaRef,
        options: Options,
        from_ts: Option<i64>,
        to_ts: Option<i64>,
        symbol: Option<String>,
    ) -> Self {
        Self {
            schema: Arc::clone(&schema),
            state: ReaderState::Idle(Some(StreamInit {
                kind,
                file,
                schema,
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
        let thread_name = match init.kind {
            StreamKind::Scan => "lobz-decode",
            StreamKind::Bbo => "lobz-bbo",
        };
        let handle = thread::Builder::new()
            .name(thread_name.to_string())
            .spawn(move || match init.kind {
                StreamKind::Scan => run_scan_worker(init, &tx),
                StreamKind::Bbo => run_bbo_worker(init, &tx),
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

fn run_scan_worker(init: StreamInit, tx: &SyncSender<Result<RecordBatch, ArrowError>>) {
    let reader = BufReader::new(init.file);
    let mut cancelled = false;
    let mut emit = |batch: RecordBatch| -> lobz::Result<()> {
        if batch.schema_ref().as_ref() != init.schema.as_ref() {
            let _ = tx.send(Err(ArrowError::SchemaError(
                "lobz file schema changed after scan() was initialized".to_string(),
            )));
            cancelled = true;
            return Err(lobz::Error::CorruptData(
                "lobz file schema changed after scan() was initialized".to_string(),
            ));
        }
        if tx.send(Ok(batch)).is_err() {
            cancelled = true;
            return Err(lobz::Error::Io(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "stream consumer closed",
            )));
        }
        Ok(())
    };
    let res = if init.from_ts.is_some() || init.to_ts.is_some() || init.symbol.is_some() {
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
}

struct BboBatchBuilder {
    schema: SchemaRef,
    ts: Vec<i64>,
    is_bid: BooleanBuilder,
    price: Vec<f64>,
    qty: Vec<f64>,
    best_bid: Float64Builder,
    best_bid_qty: Float64Builder,
    best_ask: Float64Builder,
    best_ask_qty: Float64Builder,
}

impl BboBatchBuilder {
    fn new(schema: SchemaRef) -> Self {
        Self {
            schema,
            ts: Vec::new(),
            is_bid: BooleanBuilder::new(),
            price: Vec::new(),
            qty: Vec::new(),
            best_bid: Float64Builder::new(),
            best_bid_qty: Float64Builder::new(),
            best_ask: Float64Builder::new(),
            best_ask_qty: Float64Builder::new(),
        }
    }

    fn len(&self) -> usize {
        self.ts.len()
    }

    fn is_empty(&self) -> bool {
        self.ts.is_empty()
    }

    fn push(&mut self, ev: BookEvent, book: &BookState) {
        self.ts.push(ev.ts);
        self.is_bid.append_value(ev.is_bid);
        self.price.push(ev.price_f64());
        self.qty.push(ev.qty_f64());
        if let Some((bid_px, bid_qty)) = book.best_bid() {
            self.best_bid.append_value(bid_px);
            self.best_bid_qty.append_value(bid_qty);
        } else {
            self.best_bid.append_null();
            self.best_bid_qty.append_null();
        }
        if let Some((ask_px, ask_qty)) = book.best_ask() {
            self.best_ask.append_value(ask_px);
            self.best_ask_qty.append_value(ask_qty);
        } else {
            self.best_ask.append_null();
            self.best_ask_qty.append_null();
        }
    }

    fn finish_batch(&mut self) -> lobz::Result<RecordBatch> {
        let rows = self.ts.len();
        let ts: ArrayRef = Arc::new(Int64Array::from(std::mem::take(&mut self.ts)));
        let is_bid: ArrayRef = Arc::new(self.is_bid.finish());
        let price: ArrayRef = Arc::new(Float64Array::from(std::mem::take(&mut self.price)));
        let qty: ArrayRef = Arc::new(Float64Array::from(std::mem::take(&mut self.qty)));
        let best_bid: ArrayRef = Arc::new(self.best_bid.finish());
        let best_bid_qty: ArrayRef = Arc::new(self.best_bid_qty.finish());
        let best_ask: ArrayRef = Arc::new(self.best_ask.finish());
        let best_ask_qty: ArrayRef = Arc::new(self.best_ask_qty.finish());
        let opts = RecordBatchOptions::new().with_row_count(Some(rows));
        Ok(RecordBatch::try_new_with_options(
            Arc::clone(&self.schema),
            vec![
                ts,
                is_bid,
                price,
                qty,
                best_bid,
                best_bid_qty,
                best_ask,
                best_ask_qty,
            ],
            &opts,
        )?)
    }
}

fn run_bbo_worker(init: StreamInit, tx: &SyncSender<Result<RecordBatch, ArrowError>>) {
    let reader = BufReader::new(init.file);
    let mut builder = BboBatchBuilder::new(init.schema);
    let mut cancelled = false;
    let res = init.options.decode_events_with_book_filtered(
        reader,
        init.from_ts,
        init.to_ts,
        init.symbol.as_deref(),
        |ev, book| {
            builder.push(ev, book);
            if builder.len() >= BBO_BATCH_ROWS {
                let batch = builder.finish_batch()?;
                if tx.send(Ok(batch)).is_err() {
                    cancelled = true;
                    return Err(lobz::Error::Io(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "stream consumer closed",
                    )));
                }
            }
            Ok(())
        },
    );
    if !cancelled {
        match res {
            Ok(()) => {
                if !builder.is_empty() {
                    match builder.finish_batch() {
                        Ok(batch) => {
                            let _ = tx.send(Ok(batch));
                        }
                        Err(err) => {
                            let _ = tx.send(Err(lobz_error_to_arrow(err)));
                        }
                    }
                }
            }
            Err(err) => {
                let _ = tx.send(Err(lobz_error_to_arrow(err)));
            }
        }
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

/// Iterator adapter that normalizes `Utf8View` / `LargeUtf8` columns to standard
/// Arrow `Utf8` and `BinaryView` / `LargeBinary` columns to standard Arrow
/// `Binary` (preserving null buffers), while passing batches without those
/// types through zero-copy.
pub struct NormalizedBatchIter<I> {
    inner: I,
    target_schema: Option<SchemaRef>,
}

impl<I> NormalizedBatchIter<I> {
    pub fn new(inner: I, schema: &SchemaRef) -> Self {
        let needs_normalization = schema.fields().iter().any(|f| {
            matches!(
                f.data_type(),
                DataType::Utf8View
                    | DataType::LargeUtf8
                    | DataType::BinaryView
                    | DataType::LargeBinary
            )
        });
        let target_schema = if needs_normalization {
            let fields: Vec<Field> = schema
                .fields()
                .iter()
                .map(|f| match f.data_type() {
                    DataType::Utf8View | DataType::LargeUtf8 => {
                        Field::new(f.name(), DataType::Utf8, f.is_nullable())
                            .with_metadata(f.metadata().clone())
                    }
                    DataType::BinaryView | DataType::LargeBinary => {
                        Field::new(f.name(), DataType::Binary, f.is_nullable())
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
            DataType::BinaryView => {
                let arr = col
                    .as_any()
                    .downcast_ref::<BinaryViewArray>()
                    .ok_or_else(|| {
                        lobz::Error::UnsupportedSchema("expected BinaryViewArray".to_string())
                    })?;
                columns.push(binary_view_to_binary(arr)?);
            }
            DataType::LargeBinary => {
                let arr = col
                    .as_any()
                    .downcast_ref::<LargeBinaryArray>()
                    .ok_or_else(|| {
                        lobz::Error::UnsupportedSchema("expected LargeBinaryArray".to_string())
                    })?;
                columns.push(large_binary_to_binary(arr)?);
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
    if arr.null_count() == 0 {
        let offsets = arr.value_offsets();
        let base = offsets[0];
        let total_bytes = usize::try_from(offsets[rows] - base)
            .map_err(|_| lobz::Error::LimitExceeded("string column byte length overflow"))?;
        if i32::try_from(total_bytes).is_err() {
            return Err(lobz::Error::LimitExceeded(
                "string column exceeds i32::MAX bytes for Arrow Utf8",
            ));
        }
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

fn binary_view_to_binary(arr: &BinaryViewArray) -> lobz::Result<ArrayRef> {
    let rows = arr.len();
    if arr.null_count() == 0 {
        if rows == 0 {
            return Ok(Arc::new(BinaryBuilder::new().finish()));
        }
        let views = arr.views();
        let mut total_bytes: usize = 0;
        let mut all_inline = true;
        for &v in views {
            let len = view_len(v);
            total_bytes = total_bytes
                .checked_add(len)
                .ok_or(lobz::Error::LimitExceeded(
                    "binary column byte length overflow",
                ))?;
            all_inline &= len <= 12;
        }
        if i32::try_from(total_bytes).is_err() {
            return Err(lobz::Error::LimitExceeded(
                "binary column exceeds i32::MAX bytes for Arrow Binary",
            ));
        }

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
            return Ok(Arc::new(BinaryArray::try_new(
                OffsetBuffer::new(ScalarBuffer::from(offsets)),
                Buffer::from_vec(values),
                None,
            )?));
        }

        let mut builder = BinaryBuilder::with_capacity(rows, total_bytes);
        for i in 0..rows {
            builder.append_value(arr.value(i));
        }
        return Ok(Arc::new(builder.finish()));
    }

    let mut total_bytes: usize = 0;
    for b in arr.iter().flatten() {
        total_bytes = total_bytes
            .checked_add(b.len())
            .ok_or(lobz::Error::LimitExceeded(
                "binary column byte length overflow",
            ))?;
    }
    if i32::try_from(total_bytes).is_err() {
        return Err(lobz::Error::LimitExceeded(
            "binary column exceeds i32::MAX bytes for Arrow Binary",
        ));
    }
    let mut builder = BinaryBuilder::with_capacity(rows, total_bytes);
    for opt in arr {
        builder.append_option(opt);
    }
    Ok(Arc::new(builder.finish()))
}

fn large_binary_to_binary(arr: &LargeBinaryArray) -> lobz::Result<ArrayRef> {
    let rows = arr.len();
    if arr.null_count() == 0 {
        let offsets = arr.value_offsets();
        let base = offsets[0];
        let total_bytes = usize::try_from(offsets[rows] - base)
            .map_err(|_| lobz::Error::LimitExceeded("binary column byte length overflow"))?;
        if i32::try_from(total_bytes).is_err() {
            return Err(lobz::Error::LimitExceeded(
                "binary column exceeds i32::MAX bytes for Arrow Binary",
            ));
        }
        let base_usize = usize::try_from(base)
            .map_err(|_| lobz::Error::LimitExceeded("binary column byte length overflow"))?;
        let mut out_offsets = Vec::with_capacity(rows + 1);
        for &o in offsets {
            let rel = i32::try_from(o - base).map_err(|_| {
                lobz::Error::LimitExceeded("binary column exceeds i32::MAX bytes for Arrow Binary")
            })?;
            out_offsets.push(rel);
        }
        let values = arr.values().slice_with_length(base_usize, total_bytes);
        return Ok(Arc::new(BinaryArray::try_new(
            OffsetBuffer::new(ScalarBuffer::from(out_offsets)),
            values,
            None,
        )?));
    }
    let mut total_bytes: usize = 0;
    for b in arr.iter().flatten() {
        total_bytes = total_bytes
            .checked_add(b.len())
            .ok_or(lobz::Error::LimitExceeded(
                "binary column byte length overflow",
            ))?;
    }
    if i32::try_from(total_bytes).is_err() {
        return Err(lobz::Error::LimitExceeded(
            "binary column exceeds i32::MAX bytes for Arrow Binary",
        ));
    }
    let mut builder = BinaryBuilder::with_capacity(rows, total_bytes);
    for opt in arr {
        builder.append_option(opt);
    }
    Ok(Arc::new(builder.finish()))
}
