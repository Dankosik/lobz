//! **lobz** — lossless compression codec and seekable container format for
//! Level-2 (L2) order-book update streams.
//!
//! # Crate layers
//!
//! - **Core codec (always enabled, zero Arrow dependency):** [`core::encode_book`],
//!   [`core::encode_book_with_mode`], [`core::decode_book`],
//!   [`core::decode_events`], and [`core::decode_meta`] compress and restore
//!   plain Rust slices or streaming L2 events in self-contained, CRC32-checked
//!   `LOBC` v1 blocks.
//! - **Arrow tables & seekable `LOBZ` v1 containers (`feature = "arrow"`, enabled
//!   by default):** [`Options::encode`], [`Options::encode_with_mode`],
//!   [`Options::decode`], [`Options::decode_range`], [`Options::decode_events`],
//!   [`Options::decode_events_range`], [`Options::decode_meta`],
//!   [`Options::decode_meta_range`], [`Options::inspect`], and
//!   [`Options::verify`] stream Apache Arrow `RecordBatch`es, raw L2 events, or
//!   frame metadata to and from `LOBP`/`LOBZ` files with an embedded `LOBX`
//!   per-part time index (`min_ts..=max_ts`).
//!
//! # Quick start (core API, no Arrow required)
//!
//! ```rust
//! use lobz::core::{BookSlice, decode_book, encode_book};
//!
//! let ts = [1_700_000_000_000i64; 3];
//! let is_bid = [true, true, false];
//! let price = [100.0, 99.5, 100.5];
//! let qty = [12.5, 4.0, 8.25];
//!
//! let compressed = encode_book(&BookSlice {
//!     ts: &ts,
//!     cts: None,
//!     u: None,
//!     seq: None,
//!     is_snapshot: None,
//!     is_bid: &is_bid,
//!     price: &price,
//!     qty: &qty,
//! })?;
//!
//! let restored = decode_book(&compressed, 1024)?;
//! assert_eq!(restored.price, price);
//! assert_eq!(restored.qty, qty);
//! assert_eq!(restored.is_bid, is_bid);
//! # Ok::<(), lobz::Error>(())
//! ```

#![forbid(unsafe_code)]

mod cluster;
mod codec;
mod error;
mod levels;
mod meta;
mod model;
#[cfg(feature = "arrow")]
mod part;
mod rans;
#[cfg(feature = "arrow")]
mod workers;

pub use codec::EncodeMode;
pub use error::{Error, Result};

/// Arrow-free core L2 order-book codec operating directly on Rust slices.
pub mod core {
    pub use crate::codec::{
        BookBbo, BookEvent, BookHeader, BookSlice, CORE_MAGIC, CORE_VERSION, DecodedBook,
        DecodedMeta, EncodeMode, Frame, MAX_PRICE_SPAN, Scratch, decode_book, decode_book_with,
        decode_events, decode_events_with, decode_events_with_bbo, decode_meta, encode_book,
        encode_book_with, encode_book_with_mode,
    };
}

#[cfg(feature = "arrow")]
pub use crate::part::{PART_MAGIC, PART_VERSION};

#[cfg(feature = "arrow")]
mod container {
    use crate::{
        codec::{BookEvent, BookHeader, EncodeMode, Frame, Scratch, take},
        error::{Error, Result},
        part::{self, PART_MAGIC, PartStats},
        workers,
    };
    use arrow_array::RecordBatch;
    use arrow_schema::{DataType, SchemaRef};
    use arrow_select::concat::concat_batches;
    use crc32fast::Hasher;
    use std::io::{Read, Seek, SeekFrom, Write};

    /// Magic bytes prefixing every blocked `LOBZ` v1 container.
    pub const CONTAINER_MAGIC: &[u8; 4] = b"LOBZ";
    /// Wire format version for `LOBZ` containers.
    pub const CONTAINER_VERSION: u8 = 1;
    /// Magic tag identifying the `LOBX` seekable footer index inside `LOBZ` v1.
    pub const FOOTER_MAGIC: &[u8; 4] = b"LOBX";

    const CONTAINER_HEADER_LEN: u64 = 8;
    const FOOTER_ENTRY_LEN: usize = 32;
    const FOOTER_TRAILER_LEN: u64 = 12;
    const MAX_FOOTER_BYTES: usize = 64 << 20;

    /// Container layout produced by [`Options::encode`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Format {
        /// One standalone `LOBP` v1 part (must fit configured row/byte limits).
        Single,
        /// A `LOBZ` v1 stream of independent `LOBP` v1 parts with a trailing
        /// `LOBX` time-range footer index and whole-file CRC32.
        Blocked,
    }

    /// Per-part metadata stored in the `LOBX` seekable footer index.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PartMeta {
        /// Byte offset of the `LOBP` part payload from the start of the file.
        pub offset: u64,
        /// Encoded byte length of the `LOBP` part.
        pub len: u32,
        /// Number of L2 rows stored in the part.
        pub rows: u32,
        /// Minimum primary timestamp in the part.
        pub min_ts: i64,
        /// Maximum primary timestamp in the part.
        pub max_ts: i64,
    }

    /// Summary returned by [`Options::inspect`] and [`Options::verify`].
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct FileInfo {
        pub format: Format,
        pub version: u8,
        pub total_bytes: u64,
        pub total_rows: u64,
        pub min_ts: i64,
        pub max_ts: i64,
        pub schema: SchemaRef,
        pub parts: Vec<PartMeta>,
    }

    /// Decoded per-part header and frame metadata returned by
    /// [`Options::decode_meta`] and [`Options::decode_meta_range`].
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct PartFrames {
        /// `LOBX` index entry (or single-part metadata for standalone `LOBP`).
        pub part: PartMeta,
        /// Validated block header and price-grid bounds for this part.
        pub header: BookHeader,
        /// Decoded L2 frame headers in this part (filtered to `[min_ts, max_ts]` on range queries).
        pub frames: Vec<Frame>,
    }

    /// Encoding, decoding, and resource-budget configuration.
    ///
    /// Limits apply separately to each in-flight part and bound decoded
    /// allocations before reading untrusted payloads.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Options {
        /// Maximum concurrent parts processed in parallel (must be `>= 1`).
        pub workers: usize,
        /// Target rows per part on write, and upper bound per part on read.
        pub rows: usize,
        /// Upper bound on both logical Arrow column bytes and encoded bytes per part.
        pub max_bytes: usize,
    }

    impl Default for Options {
        fn default() -> Self {
            Self {
                workers: 1,
                rows: 1 << 21,
                max_bytes: 128 << 20,
            }
        }
    }

    impl Options {
        fn validate(self) -> Result<()> {
            if self.workers == 0
                || !(1..=i32::MAX as usize).contains(&self.rows)
                || !(1..=u32::MAX as usize).contains(&self.max_bytes)
            {
                return Err(Error::InvalidOptions(
                    "workers must be >= 1, rows in 1..=i32::MAX, and max_bytes in 1..=u32::MAX",
                ));
            }
            Ok(())
        }

        /// Encodes a stream of Arrow [`RecordBatch`]es into `dst` in either
        /// [`Format::Single`] (`LOBP` v1) or [`Format::Blocked`] (`LOBZ` v1 with
        /// `LOBX` seekable time index) using [`EncodeMode::Optimal`].
        ///
        /// Splits input batches at row boundaries independently of incoming batch
        /// sizes. The caller owns flushing and atomic file publication.
        pub fn encode(
            self,
            batches: impl IntoIterator<Item = Result<RecordBatch>>,
            dst: impl Write,
            format: Format,
        ) -> Result<Vec<PartMeta>> {
            self.encode_with_mode(batches, dst, format, EncodeMode::Optimal)
        }

        /// Same as [`Options::encode`], selecting [`EncodeMode::Optimal`] (2-pass)
        /// or [`EncodeMode::Fast`] (single-pass).
        ///
        /// Both modes emit 100% wire-compatible `LOBP`/`LOBZ` v1 containers.
        pub fn encode_with_mode(
            self,
            batches: impl IntoIterator<Item = Result<RecordBatch>>,
            mut dst: impl Write,
            format: Format,
            mode: EncodeMode,
        ) -> Result<Vec<PartMeta>> {
            self.validate()?;
            let mut input = Batches {
                source: batches.into_iter().fuse(),
                pending: None,
                schema: None,
            };
            let mut crc = Hasher::new();
            let mut pos = 0u64;
            if format == Format::Blocked {
                let header = [
                    CONTAINER_MAGIC[0],
                    CONTAINER_MAGIC[1],
                    CONTAINER_MAGIC[2],
                    CONTAINER_MAGIC[3],
                    CONTAINER_VERSION,
                    0,
                    0,
                    0,
                ];
                dst.write_all(&header)?;
                crc.update(&header);
                pos += CONTAINER_HEADER_LEN;
            }

            let mut parts: Vec<PartMeta> = Vec::new();
            workers::ordered(
                if format == Format::Single {
                    1
                } else {
                    self.workers
                },
                |_| input.next_part(self),
                |batch, scratch, bytes| part::encode(&batch, mode, scratch, bytes),
                |stats: PartStats, bytes| {
                    if bytes.len() > self.max_bytes {
                        return Err(Error::LimitExceeded("compressed part exceeds max_bytes"));
                    }
                    let len = u32::try_from(bytes.len())
                        .map_err(|_| Error::LimitExceeded("compressed part exceeds u32 length"))?;
                    if format == Format::Blocked {
                        let size_bytes = len.to_le_bytes();
                        dst.write_all(&size_bytes)?;
                        crc.update(&size_bytes);
                        pos += 4;
                        let offset = pos;
                        dst.write_all(bytes)?;
                        if let Some(crc_bytes) = bytes.last_chunk::<4>() {
                            combine_part_crc(&mut crc, u32::from_le_bytes(*crc_bytes), bytes.len());
                        } else {
                            crc.update(bytes);
                        }
                        pos += u64::from(len);
                        parts.push(PartMeta {
                            offset,
                            len,
                            rows: stats.rows,
                            min_ts: stats.min_ts,
                            max_ts: stats.max_ts,
                        });
                    } else {
                        if !parts.is_empty() {
                            return Err(Error::LimitExceeded(
                                "single LOBP part exceeds configured row or byte limit",
                            ));
                        }
                        dst.write_all(bytes)?;
                        parts.push(PartMeta {
                            offset: 0,
                            len,
                            rows: stats.rows,
                            min_ts: stats.min_ts,
                            max_ts: stats.max_ts,
                        });
                    }
                    Ok(())
                },
            )?;

            if parts.is_empty() {
                return Err(Error::invalid_input("cannot encode an empty L2 table"));
            }

            if format == Format::Blocked {
                let mut footer = Vec::with_capacity(4 + parts.len() * FOOTER_ENTRY_LEN);
                let part_count = u32::try_from(parts.len())
                    .map_err(|_| Error::LimitExceeded("part count exceeds u32"))?;
                footer.extend_from_slice(&part_count.to_le_bytes());
                for p in &parts {
                    footer.extend_from_slice(&p.offset.to_le_bytes());
                    footer.extend_from_slice(&p.len.to_le_bytes());
                    footer.extend_from_slice(&p.rows.to_le_bytes());
                    footer.extend_from_slice(&p.min_ts.to_le_bytes());
                    footer.extend_from_slice(&p.max_ts.to_le_bytes());
                }
                let footer_len = u32::try_from(footer.len())
                    .map_err(|_| Error::LimitExceeded("footer index exceeds u32 length"))?;
                dst.write_all(&footer)?;
                crc.update(&footer);
                let flen_bytes = footer_len.to_le_bytes();
                dst.write_all(&flen_bytes)?;
                crc.update(&flen_bytes);
                dst.write_all(FOOTER_MAGIC)?;
                crc.update(FOOTER_MAGIC);
                let file_crc = crc.finalize();
                dst.write_all(&file_crc.to_le_bytes())?;
            }
            Ok(parts)
        }

        /// Reads metadata (`Format`, schema, row count, timestamp bounds, and part
        /// index) in O(1) without decoding compressed part payloads.
        pub fn inspect(self, mut src: impl Read + Seek) -> Result<FileInfo> {
            self.validate()?;
            let total_bytes = src.seek(SeekFrom::End(0))?;
            src.rewind()?;
            let mut magic = [0u8; 4];
            src.read_exact(&mut magic)
                .map_err(|_| Error::corrupt("truncated LOBP/LOBZ header"))?;
            match &magic {
                PART_MAGIC => {
                    src.rewind()?;
                    let mut bytes = Vec::new();
                    read_part(&mut src, &mut bytes, total_bytes, self.max_bytes)?;
                    let hdr = part::inspect_part(&bytes)?;
                    let len = u32::try_from(total_bytes)
                        .map_err(|_| Error::LimitExceeded("LOBP part exceeds u32 length"))?;
                    Ok(FileInfo {
                        format: Format::Single,
                        version: part::PART_VERSION,
                        total_bytes,
                        total_rows: u64::from(hdr.rows),
                        min_ts: hdr.min_ts,
                        max_ts: hdr.max_ts,
                        schema: hdr.schema,
                        parts: vec![PartMeta {
                            offset: 0,
                            len,
                            rows: hdr.rows,
                            min_ts: hdr.min_ts,
                            max_ts: hdr.max_ts,
                        }],
                    })
                }
                CONTAINER_MAGIC => {
                    let (version, parts) = read_container_index(&mut src, total_bytes)?;
                    let first = parts[0];
                    src.seek(SeekFrom::Start(first.offset))?;
                    let mut first_bytes = Vec::new();
                    read_part(
                        &mut src,
                        &mut first_bytes,
                        u64::from(first.len),
                        self.max_bytes,
                    )?;
                    let hdr = part::inspect_part(&first_bytes)?;
                    if hdr.rows != first.rows
                        || hdr.min_ts != first.min_ts
                        || hdr.max_ts != first.max_ts
                    {
                        return Err(Error::corrupt("LOBZ footer mismatches first part header"));
                    }
                    let mut total_rows = 0u64;
                    let mut min_ts = i64::MAX;
                    let mut max_ts = i64::MIN;
                    for p in &parts {
                        total_rows = total_rows
                            .checked_add(u64::from(p.rows))
                            .ok_or(Error::LimitExceeded("total row count overflow"))?;
                        min_ts = min_ts.min(p.min_ts);
                        max_ts = max_ts.max(p.max_ts);
                    }
                    Ok(FileInfo {
                        format: Format::Blocked,
                        version,
                        total_bytes,
                        total_rows,
                        min_ts,
                        max_ts,
                        schema: hdr.schema,
                        parts,
                    })
                }
                _ => Err(Error::corrupt("unrecognized LOBP/LOBZ file magic")),
            }
        }

        /// Decodes an entire `lobz` v1 or `LOBZ` v1 file, verifying container
        /// CRC32, footer integrity, per-part CRC32, and schema consistency across
        /// all parts.
        pub fn decode(
            self,
            mut src: impl Read + Seek,
            mut consume: impl FnMut(RecordBatch) -> Result<()>,
        ) -> Result<()> {
            self.validate()?;
            let total_bytes = src.seek(SeekFrom::End(0))?;
            src.rewind()?;
            let mut magic = [0u8; 4];
            src.read_exact(&mut magic)
                .map_err(|_| Error::corrupt("truncated LOBP/LOBZ header"))?;
            match &magic {
                PART_MAGIC => {
                    src.rewind()?;
                    let mut bytes = Vec::new();
                    read_part(&mut src, &mut bytes, total_bytes, self.max_bytes)?;
                    let (batch, _) =
                        part::decode(&bytes, self.rows, self.max_bytes, &mut Scratch::default())?;
                    return consume(batch);
                }
                CONTAINER_MAGIC => (),
                _ => return Err(Error::corrupt("unrecognized LOBP/LOBZ file magic")),
            }

            let (_, parts) = read_container_index(&mut src, total_bytes)?;
            verify_container_crc(&mut src, total_bytes)?;

            let mut schema = None;
            let mut idx = 0usize;
            workers::ordered(
                self.workers,
                |bytes| {
                    let Some(&meta) = parts.get(idx) else {
                        return Ok(None);
                    };
                    idx += 1;
                    read_indexed_part(&mut src, meta, bytes, self.max_bytes)?;
                    Ok(Some(meta))
                },
                |meta, scratch, bytes| {
                    let (batch, stats) = part::decode(bytes, self.rows, self.max_bytes, scratch)?;
                    if stats.rows != meta.rows
                        || stats.min_ts != meta.min_ts
                        || stats.max_ts != meta.max_ts
                    {
                        return Err(Error::corrupt(
                            "decoded part metadata mismatches LOBZ footer",
                        ));
                    }
                    Ok(batch)
                },
                |batch, _| {
                    check_schema_ref(&mut schema, batch.schema_ref())?;
                    consume(batch)
                },
            )
        }

        /// Decodes only rows whose primary timestamp lies within `[min_ts, max_ts]`
        /// (inclusive on any provided bound).
        ///
        /// On `LOBZ` v1 containers, uses the `LOBX` footer index to skip every
        /// non-overlapping part via `Seek`. Every decoded part still undergoes full
        /// CRC32 and header verification.
        pub fn decode_range(
            self,
            mut src: impl Read + Seek,
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            mut consume: impl FnMut(RecordBatch) -> Result<()>,
        ) -> Result<()> {
            self.validate()?;
            if let (Some(lo), Some(hi)) = (min_ts, max_ts)
                && lo > hi
            {
                return Err(Error::InvalidOptions("min_ts must be <= max_ts"));
            }
            if min_ts.is_none() && max_ts.is_none() {
                return self.decode(src, consume);
            }

            let lo = min_ts.unwrap_or(i64::MIN);
            let hi = max_ts.unwrap_or(i64::MAX);
            let total_bytes = src.seek(SeekFrom::End(0))?;
            src.rewind()?;
            let mut magic = [0u8; 4];
            src.read_exact(&mut magic)
                .map_err(|_| Error::corrupt("truncated LOBP/LOBZ header"))?;
            match &magic {
                PART_MAGIC => {
                    src.rewind()?;
                    let mut bytes = Vec::new();
                    read_part(&mut src, &mut bytes, total_bytes, self.max_bytes)?;
                    let hdr = part::inspect_part(&bytes)?;
                    if hdr.max_ts < lo || hdr.min_ts > hi {
                        return Ok(());
                    }
                    let (batch, _) =
                        part::decode(&bytes, self.rows, self.max_bytes, &mut Scratch::default())?;
                    let filtered = part::filter_time_range(&batch, min_ts, max_ts)?;
                    if filtered.num_rows() > 0 {
                        consume(filtered)?;
                    }
                    Ok(())
                }
                CONTAINER_MAGIC => {
                    let (_, parts) = read_container_index(&mut src, total_bytes)?;
                    let selected: Vec<PartMeta> = parts
                        .into_iter()
                        .filter(|p| p.max_ts >= lo && p.min_ts <= hi)
                        .collect();
                    if selected.is_empty() {
                        return Ok(());
                    }
                    let mut schema = None;
                    let mut idx = 0usize;
                    workers::ordered(
                        self.workers,
                        |bytes| {
                            let Some(&meta) = selected.get(idx) else {
                                return Ok(None);
                            };
                            idx += 1;
                            read_indexed_part(&mut src, meta, bytes, self.max_bytes)?;
                            Ok(Some(meta))
                        },
                        |meta, scratch, bytes| {
                            let (batch, stats) =
                                part::decode(bytes, self.rows, self.max_bytes, scratch)?;
                            if stats.rows != meta.rows
                                || stats.min_ts != meta.min_ts
                                || stats.max_ts != meta.max_ts
                            {
                                return Err(Error::corrupt(
                                    "decoded part metadata mismatches LOBZ footer",
                                ));
                            }
                            part::filter_time_range(&batch, min_ts, max_ts)
                        },
                        |batch, _| {
                            check_schema_ref(&mut schema, batch.schema_ref())?;
                            if batch.num_rows() > 0 {
                                consume(batch)?;
                            }
                            Ok(())
                        },
                    )
                }
                _ => Err(Error::corrupt("unrecognized LOBP/LOBZ file magic")),
            }
        }

        /// Streams decoded [`BookEvent`] updates directly from a `LOBP` v1 or
        /// `LOBZ` v1 archive without constructing Arrow `RecordBatch`es or
        /// performing per-row `f64` divisions.
        ///
        /// Verifies container CRC32 (for `LOBZ`), footer bounds, per-part CRC32,
        /// and schema consistency across all parts. With `workers == 1`, events
        /// stream directly from the predictor with zero per-part event buffers.
        pub fn decode_events(
            self,
            mut src: impl Read + Seek,
            mut consume: impl FnMut(BookEvent) -> Result<()>,
        ) -> Result<()> {
            self.validate()?;
            let total_bytes = src.seek(SeekFrom::End(0))?;
            src.rewind()?;
            let mut magic = [0u8; 4];
            src.read_exact(&mut magic)
                .map_err(|_| Error::corrupt("truncated LOBP/LOBZ header"))?;
            match &magic {
                PART_MAGIC => {
                    src.rewind()?;
                    let mut bytes = Vec::new();
                    read_part(&mut src, &mut bytes, total_bytes, self.max_bytes)?;
                    part::decode_events(
                        &bytes,
                        self.rows,
                        &mut Scratch::default(),
                        None,
                        None,
                        None,
                        None,
                        consume,
                    )?;
                    Ok(())
                }
                CONTAINER_MAGIC => {
                    let (_, parts) = read_container_index(&mut src, total_bytes)?;
                    verify_container_crc(&mut src, total_bytes)?;
                    self.stream_container_events(&mut src, &parts, None, None, &mut consume)
                }
                _ => Err(Error::corrupt("unrecognized LOBP/LOBZ file magic")),
            }
        }

        /// Streams decoded [`BookEvent`] updates whose primary timestamp lies
        /// within `[min_ts, max_ts]` (inclusive on any provided bound).
        ///
        /// On `LOBZ` v1 containers, uses the `LOBX` footer index to skip every
        /// non-overlapping part via `Seek` while verifying CRC32, footer bounds,
        /// and schema consistency for every selected part.
        pub fn decode_events_range(
            self,
            mut src: impl Read + Seek,
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            mut consume: impl FnMut(BookEvent) -> Result<()>,
        ) -> Result<()> {
            self.validate()?;
            if let (Some(lo), Some(hi)) = (min_ts, max_ts)
                && lo > hi
            {
                return Err(Error::InvalidOptions("min_ts must be <= max_ts"));
            }
            if min_ts.is_none() && max_ts.is_none() {
                return self.decode_events(src, consume);
            }

            let lo = min_ts.unwrap_or(i64::MIN);
            let hi = max_ts.unwrap_or(i64::MAX);
            let total_bytes = src.seek(SeekFrom::End(0))?;
            src.rewind()?;
            let mut magic = [0u8; 4];
            src.read_exact(&mut magic)
                .map_err(|_| Error::corrupt("truncated LOBP/LOBZ header"))?;
            match &magic {
                PART_MAGIC => {
                    src.rewind()?;
                    let mut bytes = Vec::new();
                    read_part(&mut src, &mut bytes, total_bytes, self.max_bytes)?;
                    let hdr = part::inspect_part(&bytes)?;
                    if hdr.max_ts < lo || hdr.min_ts > hi {
                        return Ok(());
                    }
                    part::decode_events(
                        &bytes,
                        self.rows,
                        &mut Scratch::default(),
                        None,
                        None,
                        min_ts,
                        max_ts,
                        consume,
                    )?;
                    Ok(())
                }
                CONTAINER_MAGIC => {
                    let (_, parts) = read_container_index(&mut src, total_bytes)?;
                    let selected: Vec<PartMeta> = parts
                        .into_iter()
                        .filter(|p| p.max_ts >= lo && p.min_ts <= hi)
                        .collect();
                    if selected.is_empty() {
                        return Ok(());
                    }
                    self.stream_container_events(&mut src, &selected, min_ts, max_ts, &mut consume)
                }
                _ => Err(Error::corrupt("unrecognized LOBP/LOBZ file magic")),
            }
        }

        fn stream_container_events(
            self,
            src: &mut (impl Read + Seek),
            parts: &[PartMeta],
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            consume: &mut impl FnMut(BookEvent) -> Result<()>,
        ) -> Result<()> {
            let mut schema: Option<SchemaRef> = None;
            if self.workers == 1 {
                let mut scratch = Scratch::default();
                let mut bytes = Vec::new();
                for &meta in parts {
                    read_indexed_part(src, meta, &mut bytes, self.max_bytes)?;
                    let expected = PartStats {
                        rows: meta.rows,
                        min_ts: meta.min_ts,
                        max_ts: meta.max_ts,
                    };
                    let (_, part_schema) = part::decode_events(
                        &bytes,
                        self.rows,
                        &mut scratch,
                        Some(expected),
                        schema.as_ref(),
                        min_ts,
                        max_ts,
                        &mut *consume,
                    )?;
                    if schema.is_none() {
                        schema = Some(part_schema);
                    }
                }
                return Ok(());
            }

            let mut idx = 0usize;
            workers::ordered_with_buf::<(Vec<u8>, Vec<BookEvent>), _, _>(
                self.workers,
                |buf| {
                    let Some(&meta) = parts.get(idx) else {
                        return Ok(None);
                    };
                    idx += 1;
                    read_indexed_part(src, meta, &mut buf.0, self.max_bytes)?;
                    Ok(Some(meta))
                },
                |meta, scratch, buf| {
                    let expected = PartStats {
                        rows: meta.rows,
                        min_ts: meta.min_ts,
                        max_ts: meta.max_ts,
                    };
                    // Defer allocation until the first emitted event, after `part::decode_events`
                    // has verified part CRC32, `rows <= self.rows`, `stats == expected`, and headers.
                    buf.1.clear();
                    let full_part = min_ts.is_none() && max_ts.is_none();
                    let (_, part_schema) = part::decode_events(
                        &buf.0,
                        self.rows,
                        scratch,
                        Some(expected),
                        None,
                        min_ts,
                        max_ts,
                        |ev| {
                            if buf.1.is_empty()
                                && full_part
                                && buf.1.capacity() < meta.rows as usize
                            {
                                buf.1.reserve_exact(meta.rows as usize);
                            }
                            buf.1.push(ev);
                            Ok(())
                        },
                    )?;
                    Ok(part_schema)
                },
                |part_schema, buf| {
                    check_schema_ref(&mut schema, &part_schema)?;
                    for ev in buf.1.drain(..) {
                        consume(ev)?;
                    }
                    Ok(())
                },
            )
        }

        /// Decodes per-part [`PartFrames`] metadata (headers, price-grid bounds,
        /// and `Pcodec` frame headers) across an entire `LOBP` v1 or `LOBZ` v1
        /// archive while checking CRC32 and skipping vocabulary/`rANS` decoding.
        pub fn decode_meta(
            self,
            mut src: impl Read + Seek,
            mut consume: impl FnMut(PartFrames) -> Result<()>,
        ) -> Result<()> {
            self.validate()?;
            let total_bytes = src.seek(SeekFrom::End(0))?;
            src.rewind()?;
            let mut magic = [0u8; 4];
            src.read_exact(&mut magic)
                .map_err(|_| Error::corrupt("truncated LOBP/LOBZ header"))?;
            match &magic {
                PART_MAGIC => {
                    src.rewind()?;
                    let mut bytes = Vec::new();
                    read_part(&mut src, &mut bytes, total_bytes, self.max_bytes)?;
                    let (stats, _, header, frames) = part::decode_meta(&bytes, self.rows)?;
                    let len = u32::try_from(total_bytes)
                        .map_err(|_| Error::LimitExceeded("LOBP part exceeds u32 length"))?;
                    consume(PartFrames {
                        part: PartMeta {
                            offset: 0,
                            len,
                            rows: stats.rows,
                            min_ts: stats.min_ts,
                            max_ts: stats.max_ts,
                        },
                        header,
                        frames,
                    })
                }
                CONTAINER_MAGIC => {
                    let (_, parts) = read_container_index(&mut src, total_bytes)?;
                    verify_container_crc(&mut src, total_bytes)?;
                    self.stream_container_meta(&mut src, &parts, None, None, &mut consume)
                }
                _ => Err(Error::corrupt("unrecognized LOBP/LOBZ file magic")),
            }
        }

        /// Decodes per-part [`PartFrames`] metadata filtered to frames whose
        /// primary timestamp lies within `[min_ts, max_ts]` (inclusive on any
        /// provided bound), skipping non-overlapping parts via the `LOBX` index
        /// and skipping vocabulary/`rANS` decoding completely.
        pub fn decode_meta_range(
            self,
            mut src: impl Read + Seek,
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            mut consume: impl FnMut(PartFrames) -> Result<()>,
        ) -> Result<()> {
            self.validate()?;
            if let (Some(lo), Some(hi)) = (min_ts, max_ts)
                && lo > hi
            {
                return Err(Error::InvalidOptions("min_ts must be <= max_ts"));
            }
            if min_ts.is_none() && max_ts.is_none() {
                return self.decode_meta(src, consume);
            }

            let lo = min_ts.unwrap_or(i64::MIN);
            let hi = max_ts.unwrap_or(i64::MAX);
            let total_bytes = src.seek(SeekFrom::End(0))?;
            src.rewind()?;
            let mut magic = [0u8; 4];
            src.read_exact(&mut magic)
                .map_err(|_| Error::corrupt("truncated LOBP/LOBZ header"))?;
            match &magic {
                PART_MAGIC => {
                    src.rewind()?;
                    let mut bytes = Vec::new();
                    read_part(&mut src, &mut bytes, total_bytes, self.max_bytes)?;
                    let hdr = part::inspect_part(&bytes)?;
                    if hdr.max_ts < lo || hdr.min_ts > hi {
                        return Ok(());
                    }
                    let (stats, _, header, mut frames) = part::decode_meta(&bytes, self.rows)?;
                    if stats.min_ts < lo || stats.max_ts > hi {
                        frames.retain(|f| {
                            let t = f.ts as i64;
                            t >= lo && t <= hi
                        });
                    }
                    if frames.is_empty() {
                        return Ok(());
                    }
                    let len = u32::try_from(total_bytes)
                        .map_err(|_| Error::LimitExceeded("LOBP part exceeds u32 length"))?;
                    consume(PartFrames {
                        part: PartMeta {
                            offset: 0,
                            len,
                            rows: stats.rows,
                            min_ts: stats.min_ts,
                            max_ts: stats.max_ts,
                        },
                        header,
                        frames,
                    })
                }
                CONTAINER_MAGIC => {
                    let (_, parts) = read_container_index(&mut src, total_bytes)?;
                    let selected: Vec<PartMeta> = parts
                        .into_iter()
                        .filter(|p| p.max_ts >= lo && p.min_ts <= hi)
                        .collect();
                    if selected.is_empty() {
                        return Ok(());
                    }
                    self.stream_container_meta(&mut src, &selected, min_ts, max_ts, &mut consume)
                }
                _ => Err(Error::corrupt("unrecognized LOBP/LOBZ file magic")),
            }
        }

        fn stream_container_meta(
            self,
            src: &mut (impl Read + Seek),
            parts: &[PartMeta],
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            consume: &mut impl FnMut(PartFrames) -> Result<()>,
        ) -> Result<()> {
            let lo = min_ts.unwrap_or(i64::MIN);
            let hi = max_ts.unwrap_or(i64::MAX);
            let filtered = min_ts.is_some() || max_ts.is_some();
            let mut schema: Option<SchemaRef> = None;
            let mut idx = 0usize;
            workers::ordered(
                self.workers,
                |bytes| {
                    let Some(&meta) = parts.get(idx) else {
                        return Ok(None);
                    };
                    idx += 1;
                    read_indexed_part(src, meta, bytes, self.max_bytes)?;
                    Ok(Some(meta))
                },
                |meta, _, bytes| {
                    let (stats, part_schema, header, mut frames) =
                        part::decode_meta(bytes, self.rows)?;
                    if stats.rows != meta.rows
                        || stats.min_ts != meta.min_ts
                        || stats.max_ts != meta.max_ts
                    {
                        return Err(Error::corrupt(
                            "decoded part metadata mismatches LOBZ footer",
                        ));
                    }
                    if filtered && (stats.min_ts < lo || stats.max_ts > hi) {
                        frames.retain(|f| {
                            let t = f.ts as i64;
                            t >= lo && t <= hi
                        });
                    }
                    Ok((
                        part_schema,
                        PartFrames {
                            part: meta,
                            header,
                            frames,
                        },
                    ))
                },
                |(part_schema, part_frames), _| {
                    check_schema_ref(&mut schema, &part_schema)?;
                    if !part_frames.frames.is_empty() {
                        consume(part_frames)?;
                    }
                    Ok(())
                },
            )
        }

        /// Fully verifies container CRC32, footer index consistency, per-part
        /// CRC32, and lossless decodability of every part, returning [`FileInfo`].
        pub fn verify(self, mut src: impl Read + Seek) -> Result<FileInfo> {
            self.validate()?;
            let total_bytes = src.seek(SeekFrom::End(0))?;
            src.rewind()?;
            let mut magic = [0u8; 4];
            src.read_exact(&mut magic)
                .map_err(|_| Error::corrupt("truncated LOBP/LOBZ header"))?;
            match &magic {
                PART_MAGIC => {
                    src.rewind()?;
                    let mut bytes = Vec::new();
                    read_part(&mut src, &mut bytes, total_bytes, self.max_bytes)?;
                    let (stats, schema, _) = part::verify_part(
                        &bytes,
                        self.rows,
                        self.max_bytes,
                        &mut Scratch::default(),
                    )?;
                    let len = u32::try_from(total_bytes)
                        .map_err(|_| Error::LimitExceeded("LOBP part exceeds u32 length"))?;
                    Ok(FileInfo {
                        format: Format::Single,
                        version: part::PART_VERSION,
                        total_bytes,
                        total_rows: u64::from(stats.rows),
                        min_ts: stats.min_ts,
                        max_ts: stats.max_ts,
                        schema,
                        parts: vec![PartMeta {
                            offset: 0,
                            len,
                            rows: stats.rows,
                            min_ts: stats.min_ts,
                            max_ts: stats.max_ts,
                        }],
                    })
                }
                CONTAINER_MAGIC => {
                    let index = read_container_index_raw(&mut src, total_bytes)?;
                    let mut container_crc = Hasher::new();
                    container_crc.update(&index.header);
                    src.seek(SeekFrom::Start(CONTAINER_HEADER_LEN))?;

                    let mut schema: Option<SchemaRef> = None;
                    let mut total_rows = 0u64;
                    let mut min_ts = i64::MAX;
                    let mut max_ts = i64::MIN;
                    let mut idx = 0usize;
                    workers::ordered(
                        self.workers,
                        |bytes| {
                            let Some(&meta) = index.parts.get(idx) else {
                                return Ok(None);
                            };
                            idx += 1;
                            let mut len_buf = [0u8; 4];
                            src.read_exact(&mut len_buf)?;
                            if u32::from_le_bytes(len_buf) != meta.len {
                                return Err(Error::corrupt(
                                    "LOBZ part length prefix mismatches footer",
                                ));
                            }
                            read_part(&mut src, bytes, u64::from(meta.len), self.max_bytes)?;
                            Ok(Some(meta))
                        },
                        |meta, scratch, bytes| {
                            let (stats, part_schema, part_crc) =
                                part::verify_part(bytes, self.rows, self.max_bytes, scratch)?;
                            if stats.rows != meta.rows
                                || stats.min_ts != meta.min_ts
                                || stats.max_ts != meta.max_ts
                            {
                                return Err(Error::corrupt(
                                    "decoded part metadata mismatches LOBZ footer",
                                ));
                            }
                            Ok((meta, part_schema, part_crc))
                        },
                        |(meta, part_schema, part_crc), _| {
                            check_schema_ref(&mut schema, &part_schema)?;
                            total_rows = total_rows
                                .checked_add(u64::from(meta.rows))
                                .ok_or(Error::LimitExceeded("total row count overflow"))?;
                            min_ts = min_ts.min(meta.min_ts);
                            max_ts = max_ts.max(meta.max_ts);
                            container_crc.update(&meta.len.to_le_bytes());
                            combine_part_crc(&mut container_crc, part_crc, meta.len as usize);
                            Ok(())
                        },
                    )?;
                    container_crc.update(&index.footer);
                    container_crc.update(&index.footer_len_bytes);
                    container_crc.update(FOOTER_MAGIC);
                    if container_crc.finalize() != index.file_crc {
                        return Err(Error::corrupt("LOBZ container checksum mismatch"));
                    }
                    let schema =
                        schema.ok_or_else(|| Error::corrupt("LOBZ container contains no parts"))?;
                    Ok(FileInfo {
                        format: Format::Blocked,
                        version: index.version,
                        total_bytes,
                        total_rows,
                        min_ts,
                        max_ts,
                        schema,
                        parts: index.parts,
                    })
                }
                _ => Err(Error::corrupt("unrecognized LOBP/LOBZ file magic")),
            }
        }
    }

    struct RawContainerIndex {
        header: [u8; 8],
        version: u8,
        parts: Vec<PartMeta>,
        footer: Vec<u8>,
        footer_len_bytes: [u8; 4],
        file_crc: u32,
    }

    fn combine_part_crc(crc: &mut Hasher, part_body_crc: u32, part_len: usize) {
        debug_assert!(part_len >= 4);
        let mut part_hasher = Hasher::new_with_initial_len(part_body_crc, (part_len - 4) as u64);
        part_hasher.update(&part_body_crc.to_le_bytes());
        crc.combine(&part_hasher);
    }

    fn read_container_index(
        src: &mut (impl Read + Seek),
        total_bytes: u64,
    ) -> Result<(u8, Vec<PartMeta>)> {
        let index = read_container_index_raw(src, total_bytes)?;
        Ok((index.version, index.parts))
    }

    fn read_container_index_raw(
        src: &mut (impl Read + Seek),
        total_bytes: u64,
    ) -> Result<RawContainerIndex> {
        let min_len = CONTAINER_HEADER_LEN + 4 + 4 + FOOTER_ENTRY_LEN as u64 + FOOTER_TRAILER_LEN;
        if total_bytes < min_len {
            return Err(Error::corrupt("truncated LOBZ container"));
        }
        src.rewind()?;
        let mut hdr = [0u8; 8];
        src.read_exact(&mut hdr)?;
        if &hdr[0..4] != CONTAINER_MAGIC {
            return Err(Error::corrupt("invalid LOBZ container magic"));
        }
        let version = hdr[4];
        if version != CONTAINER_VERSION {
            return Err(Error::corrupt(format!(
                "unsupported LOBZ version {version} (expected {CONTAINER_VERSION})"
            )));
        }
        if hdr[5] != 0 || hdr[6] != 0 || hdr[7] != 0 {
            return Err(Error::corrupt("non-zero reserved flags in LOBZ header"));
        }

        src.seek(SeekFrom::Start(total_bytes - FOOTER_TRAILER_LEN))?;
        let mut trailer = [0u8; 12];
        src.read_exact(&mut trailer)?;
        let mut trailer_body = trailer.as_slice();
        let footer_len_bytes = take::<4>(&mut trailer_body)?;
        let footer_len = u32::from_le_bytes(footer_len_bytes) as usize;
        if take::<4>(&mut trailer_body)? != *FOOTER_MAGIC {
            return Err(Error::corrupt("missing LOBX footer magic"));
        }
        let file_crc = u32::from_le_bytes(take::<4>(&mut trailer_body)?);
        if footer_len < 4 + FOOTER_ENTRY_LEN
            || !(footer_len - 4).is_multiple_of(FOOTER_ENTRY_LEN)
            || footer_len > MAX_FOOTER_BYTES
        {
            return Err(Error::corrupt("invalid LOBX footer length"));
        }
        let footer_start = total_bytes
            .checked_sub(FOOTER_TRAILER_LEN + footer_len as u64)
            .filter(|&start| start > CONTAINER_HEADER_LEN)
            .ok_or_else(|| Error::corrupt("LOBX footer overlaps LOBZ header"))?;

        src.seek(SeekFrom::Start(footer_start))?;
        let mut footer = vec![0u8; footer_len];
        src.read_exact(&mut footer)?;
        let (&part_count_bytes, entries_bytes) = footer
            .split_first_chunk::<4>()
            .ok_or_else(|| Error::corrupt("invalid LOBX footer length"))?;
        let part_count = u32::from_le_bytes(part_count_bytes) as usize;
        if part_count == 0 || 4 + part_count * FOOTER_ENTRY_LEN != footer_len {
            return Err(Error::corrupt("LOBX part count mismatches footer length"));
        }

        let mut parts = Vec::with_capacity(part_count);
        let mut expected_cursor = CONTAINER_HEADER_LEN;
        let (entries, rem) = entries_bytes.as_chunks::<FOOTER_ENTRY_LEN>();
        if !rem.is_empty() {
            return Err(Error::corrupt("unaligned LOBX footer index"));
        }
        for chunk in entries {
            let mut entry = chunk.as_slice();
            let offset = u64::from_le_bytes(take(&mut entry)?);
            let len = u32::from_le_bytes(take(&mut entry)?);
            let rows = u32::from_le_bytes(take(&mut entry)?);
            let min_ts = i64::from_le_bytes(take(&mut entry)?);
            let max_ts = i64::from_le_bytes(take(&mut entry)?);
            if offset != expected_cursor + 4 || len == 0 || rows == 0 || min_ts > max_ts {
                return Err(Error::corrupt("invalid LOBX part index entry"));
            }
            expected_cursor = offset
                .checked_add(u64::from(len))
                .ok_or_else(|| Error::corrupt("LOBX part offset overflow"))?;
            parts.push(PartMeta {
                offset,
                len,
                rows,
                min_ts,
                max_ts,
            });
        }
        if expected_cursor != footer_start {
            return Err(Error::corrupt(
                "LOBX part index does not cover LOBZ payload contiguously",
            ));
        }
        Ok(RawContainerIndex {
            header: hdr,
            version,
            parts,
            footer,
            footer_len_bytes,
            file_crc,
        })
    }

    fn verify_container_crc(src: &mut (impl Read + Seek), total_bytes: u64) -> Result<()> {
        src.rewind()?;
        let mut remaining = total_bytes
            .checked_sub(4)
            .ok_or_else(|| Error::corrupt("truncated LOBZ checksum"))?;
        let mut crc = Hasher::new();
        let mut buf = vec![0u8; 64 * 1024];
        while remaining > 0 {
            let n = remaining.min(buf.len() as u64) as usize;
            src.read_exact(&mut buf[..n])?;
            crc.update(&buf[..n]);
            remaining -= n as u64;
        }
        let mut trailer = [0u8; 4];
        src.read_exact(&mut trailer)?;
        (crc.finalize() == u32::from_le_bytes(trailer))
            .ok_or_else(|| Error::corrupt("LOBZ container checksum mismatch"))
    }

    fn read_indexed_part(
        src: &mut (impl Read + Seek),
        meta: PartMeta,
        out: &mut Vec<u8>,
        max_bytes: usize,
    ) -> Result<()> {
        // Verify the inline u32 part length prefix immediately preceding `meta.offset`.
        src.seek(SeekFrom::Start(meta.offset - 4))?;
        let mut len_buf = [0u8; 4];
        src.read_exact(&mut len_buf)?;
        if u32::from_le_bytes(len_buf) != meta.len {
            return Err(Error::corrupt("LOBZ part length prefix mismatches footer"));
        }
        read_part(src, out, u64::from(meta.len), max_bytes)
    }

    fn read_part(src: &mut impl Read, out: &mut Vec<u8>, len: u64, limit: usize) -> Result<()> {
        if len == 0 || len > limit as u64 {
            return Err(Error::LimitExceeded(
                "LOBP part length is zero or exceeds max_bytes",
            ));
        }
        out.resize(len as usize, 0);
        src.read_exact(out)?;
        Ok(())
    }

    fn check_schema_ref(schema: &mut Option<SchemaRef>, candidate: &SchemaRef) -> Result<()> {
        (schema.get_or_insert_with(|| candidate.clone()).as_ref() == candidate.as_ref())
            .ok_or_else(|| Error::corrupt("inconsistent schemas across LOBP parts"))
    }

    struct Batches<I> {
        source: I,
        pending: Option<RecordBatch>,
        schema: Option<SchemaRef>,
    }

    impl<I: Iterator<Item = Result<RecordBatch>>> Batches<I> {
        fn next_part(&mut self, options: Options) -> Result<Option<RecordBatch>> {
            let mut chunks = Vec::new();
            let mut left = options.rows;
            let mut bytes = options.max_bytes;
            while left > 0 {
                let batch = if let Some(batch) = self.pending.take() {
                    batch
                } else {
                    let Some(batch) = self.source.next() else {
                        break;
                    };
                    batch?
                };
                check_schema_ref(&mut self.schema, batch.schema_ref())?;
                if batch.num_rows() == 0 {
                    continue;
                }
                let chunk = if batch.num_rows() > left {
                    self.pending = Some(batch.slice(left, batch.num_rows() - left));
                    batch.slice(0, left)
                } else {
                    batch
                };
                if !chunks.is_empty() {
                    bytes += 4 * chunk
                        .columns()
                        .iter()
                        .filter(|c| c.data_type() == &DataType::Utf8)
                        .count();
                }
                bytes -= part::check_size(&chunk, bytes)?;
                left -= chunk.num_rows();
                chunks.push(chunk);
            }
            if chunks.len() <= 1 {
                return Ok(chunks.pop());
            }
            Ok(Some(concat_batches(chunks[0].schema_ref(), &chunks)?))
        }
    }
}

#[cfg(feature = "arrow")]
pub use container::{
    CONTAINER_MAGIC, CONTAINER_VERSION, FOOTER_MAGIC, FileInfo, Format, Options, PartFrames,
    PartMeta,
};
