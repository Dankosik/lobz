//! **lobz** — lossless compression codec and seekable container format for
//! Level-2 (L2) order-book update streams.
//!
//! # Crate layers
//!
//! - **Core codec (always enabled, zero Arrow dependency):** [`core::encode_book`]
//!   and [`core::decode_book`] compress and restore plain Rust slices of L2
//!   order-book updates into self-contained, CRC32-checked `LOBC` v1 blocks.
//! - **Arrow tables & seekable `LOBZ` v1 containers (`feature = "arrow"`, enabled
//!   by default):** [`Options::encode`], [`Options::decode`],
//!   [`Options::decode_range`], [`Options::inspect`], and [`Options::verify`]
//!   stream Apache Arrow `RecordBatch`es to and from `lobz`/`LOBZ` files with
//!   an embedded `LOBX` per-part time index (`min_ts..=max_ts`).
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

pub use error::{Error, Result};

/// Arrow-free core L2 order-book codec operating directly on Rust slices.
pub mod core {
    pub use crate::codec::{
        BookSlice, CORE_MAGIC, CORE_VERSION, DecodedBook, Frame, MAX_PRICE_SPAN, Scratch,
        decode_book, decode_book_with, encode_book, encode_book_with,
    };
}

#[cfg(feature = "arrow")]
pub use crate::part::{PART_MAGIC, PART_VERSION};

#[cfg(feature = "arrow")]
mod container {
    use crate::{
        codec::{Scratch, take},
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
        /// [`Format::Single`] (`lobz` v1) or [`Format::Blocked`] (`LOBZ` v1 with
        /// `LOBX` seekable time index).
        ///
        /// Splits input batches at row boundaries independently of incoming batch
        /// sizes. The caller owns flushing and atomic file publication.
        pub fn encode(
            self,
            batches: impl IntoIterator<Item = Result<RecordBatch>>,
            mut dst: impl Write,
            format: Format,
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
                |batch, scratch, bytes| part::encode(&batch, scratch, bytes),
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
                        crc.update(bytes);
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
                    // Verify the inline u32 part length prefix immediately preceding `meta.offset`.
                    src.seek(SeekFrom::Start(meta.offset - 4))?;
                    let mut len_buf = [0u8; 4];
                    src.read_exact(&mut len_buf)?;
                    if u32::from_le_bytes(len_buf) != meta.len {
                        return Err(Error::corrupt("LOBZ part length prefix mismatches footer"));
                    }
                    read_part(&mut src, bytes, u64::from(meta.len), self.max_bytes)?;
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
                    check_schema(&mut schema, &batch)?;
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
                            src.seek(SeekFrom::Start(meta.offset - 4))?;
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
                            check_schema(&mut schema, &batch)?;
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

        /// Fully verifies container CRC32, footer index consistency, per-part
        /// CRC32, and lossless decodability of every part, returning [`FileInfo`].
        pub fn verify(self, mut src: impl Read + Seek) -> Result<FileInfo> {
            let info = self.inspect(&mut src)?;
            src.rewind()?;
            let mut decoded_rows = 0u64;
            self.decode(&mut src, |batch| {
                if batch.schema_ref().as_ref() != info.schema.as_ref() {
                    return Err(Error::corrupt("part schema mismatches file schema"));
                }
                decoded_rows += batch.num_rows() as u64;
                Ok(())
            })?;
            if decoded_rows != info.total_rows {
                return Err(Error::corrupt(
                    "decoded row count mismatches file header/footer",
                ));
            }
            Ok(info)
        }
    }

    fn read_container_index(
        src: &mut (impl Read + Seek),
        total_bytes: u64,
    ) -> Result<(u8, Vec<PartMeta>)> {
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
        let footer_len = u32::from_le_bytes(take(&mut trailer_body)?) as usize;
        if take::<4>(&mut trailer_body)? != *FOOTER_MAGIC {
            return Err(Error::corrupt("missing LOBX footer magic"));
        }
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
        Ok((version, parts))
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

    fn check_schema(schema: &mut Option<SchemaRef>, batch: &RecordBatch) -> Result<()> {
        (schema.get_or_insert_with(|| batch.schema()).as_ref() == batch.schema_ref().as_ref())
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
                check_schema(&mut self.schema, &batch)?;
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
    CONTAINER_MAGIC, CONTAINER_VERSION, FOOTER_MAGIC, FileInfo, Format, Options, PartMeta,
};
