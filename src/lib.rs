//! **lobz** — lossless compression codec and seekable container format for
//! Level-2 (L2) order-book update streams.
//!
//! # Crate layers
//!
//! - **Core codec (always enabled, zero Arrow dependency):** [`core::encode_book`],
//!   [`core::encode_book_with_mode`], [`core::decode_book`],
//!   [`core::decode_events`], and [`core::decode_meta`] compress and restore
//!   plain Rust slices or streaming L2 events in self-contained, CRC32-checked
//!   `LOBC` blocks. Optimal writes v2, Fast writes v1, and readers accept both.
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
        DecodedMeta, DecodedTicksBook, EncodeMode, Frame, MAX_PRICE_SPAN, MAX_SCALE, MAX_TICKS,
        Scratch, TicksBookSlice, decode_book, decode_book_with, decode_events, decode_events_with,
        decode_events_with_bbo, decode_meta, decode_ticks, decode_ticks_with, encode_book,
        encode_book_with, encode_book_with_mode, encode_ticks, encode_ticks_with,
        encode_ticks_with_mode,
    };
}

#[cfg(feature = "arrow")]
pub use crate::part::{PART_MAGIC, PART_VERSION};

#[cfg(feature = "arrow")]
mod container {
    use crate::{
        codec::{
            BookEvent, BookHeader, EncodeMode, Frame, Scratch, read_varint, take, write_varint,
        },
        error::{Error, Result},
        part::{self, PART_MAGIC, PartStats},
        workers,
    };
    use arrow_array::RecordBatch;
    use arrow_schema::{DataType, SchemaRef};
    use arrow_select::concat::concat_batches;
    use crc32fast::Hasher;
    use std::{
        collections::{HashMap, HashSet},
        io::{Read, Seek, SeekFrom, Write},
    };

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
    const LOBX_EXT_SYMBOLS: u8 = 1;

    /// Container layout produced by [`Options::encode`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Format {
        /// One standalone `LOBP` part (must fit configured row/byte limits).
        Single,
        /// A `LOBZ` v1 stream of independent `LOBP` parts with a trailing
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
        /// The stored `LOBP` version for a single part or the outer `LOBZ` version for a container.
        pub version: u8,
        pub total_bytes: u64,
        pub total_rows: u64,
        pub min_ts: i64,
        pub max_ts: i64,
        pub schema: SchemaRef,
        pub parts: Vec<PartMeta>,
        /// Deduplicated values of the `symbol` column across the archive (empty
        /// when the schema has no `symbol` column).
        pub symbols: Vec<String>,
    }

    struct ContainerIndex {
        header: [u8; 8],
        version: u8,
        parts: Vec<PartMeta>,
        symbols: Vec<String>,
        part_symbol_ids: Vec<Vec<u32>>,
        footer: Vec<u8>,
        footer_len_bytes: [u8; 4],
        file_crc: u32,
    }

    impl ContainerIndex {
        fn select_parts(
            &self,
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            symbol: Option<&str>,
        ) -> Option<Vec<(usize, PartMeta)>> {
            let lo = min_ts.unwrap_or(i64::MIN);
            let hi = max_ts.unwrap_or(i64::MAX);
            let target_sym_id = if let Some(target) = symbol {
                if self.symbols.is_empty() {
                    return None;
                }
                let Some(idx) = self.symbols.iter().position(|s| s == target) else {
                    return Some(Vec::new());
                };
                Some(idx as u32)
            } else {
                None
            };
            let selected = self
                .parts
                .iter()
                .enumerate()
                .filter(|&(idx, p)| {
                    p.max_ts >= lo
                        && p.min_ts <= hi
                        && target_sym_id
                            .is_none_or(|tid| self.part_symbol_ids[idx].binary_search(&tid).is_ok())
                })
                .map(|(idx, &p)| (idx, p))
                .collect();
            Some(selected)
        }

        fn resolve_parts(
            &self,
            src: &mut (impl Read + Seek),
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            symbol: Option<&str>,
            max_bytes: usize,
        ) -> Result<Vec<(usize, PartMeta)>> {
            if let Some(selected) = self.select_parts(min_ts, max_ts, symbol) {
                return Ok(selected);
            }
            // Container has no LOBX symbol index: verify whether schema has `symbol`.
            let first = self.parts[0];
            let mut first_bytes = Vec::new();
            read_indexed_part(src, first, &mut first_bytes, max_bytes)?;
            let hdr = part::inspect_part(&first_bytes)?;
            if hdr.schema.index_of("symbol").is_err() {
                return Err(Error::InvalidOptions(
                    "cannot filter by symbol: schema has no `symbol` column",
                ));
            }
            let lo = min_ts.unwrap_or(i64::MIN);
            let hi = max_ts.unwrap_or(i64::MAX);
            Ok(self
                .parts
                .iter()
                .enumerate()
                .filter(|(_, p)| p.max_ts >= lo && p.min_ts <= hi)
                .map(|(i, &p)| (i, p))
                .collect())
        }

        fn verify_part_symbols(&self, part_idx: usize, actual: &[String]) -> Result<()> {
            if self.symbols.is_empty() {
                return Ok(());
            }
            let expected_ids = &self.part_symbol_ids[part_idx];
            if actual.len() != expected_ids.len() {
                return Err(Error::corrupt(
                    "decoded part symbols mismatch LOBZ footer symbol index",
                ));
            }
            let mut expected: Vec<&str> = expected_ids
                .iter()
                .map(|&id| self.symbols[id as usize].as_str())
                .collect();
            let mut got: Vec<&str> = actual.iter().map(String::as_str).collect();
            expected.sort_unstable();
            got.sort_unstable();
            if expected != got {
                return Err(Error::corrupt(
                    "decoded part symbols mismatch LOBZ footer symbol index",
                ));
            }
            Ok(())
        }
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
        /// [`Format::Single`] (`LOBP` v2) or [`Format::Blocked`] (`LOBZ` v1 with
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
        /// Optimal emits `LOBP` v2 parts and Fast emits v1 parts. The outer
        /// `LOBZ` container uses v1 with both modes.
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
            let mut part_symbols: Vec<Vec<String>> = Vec::new();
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
                        part_symbols.push(stats.symbols);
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
                if part_symbols.iter().any(|s| !s.is_empty()) {
                    let mut sym_map: HashMap<&str, u32> = HashMap::new();
                    let mut global_syms: Vec<&str> = Vec::new();
                    let mut part_ids: Vec<Vec<u32>> = Vec::with_capacity(part_symbols.len());
                    for syms in &part_symbols {
                        let mut ids = Vec::with_capacity(syms.len());
                        for sym in syms {
                            let id = if let Some(&id) = sym_map.get(sym.as_str()) {
                                id
                            } else {
                                let id = u32::try_from(global_syms.len()).map_err(|_| {
                                    Error::LimitExceeded("symbol count exceeds u32")
                                })?;
                                global_syms.push(sym.as_str());
                                sym_map.insert(sym.as_str(), id);
                                id
                            };
                            ids.push(id);
                        }
                        ids.sort_unstable();
                        ids.dedup();
                        part_ids.push(ids);
                    }
                    footer.push(LOBX_EXT_SYMBOLS);
                    let sym_count = u32::try_from(global_syms.len())
                        .map_err(|_| Error::LimitExceeded("symbol count exceeds u32"))?;
                    footer.extend_from_slice(&sym_count.to_le_bytes());
                    for sym in &global_syms {
                        let slen = u32::try_from(sym.len())
                            .map_err(|_| Error::LimitExceeded("symbol string exceeds u32"))?;
                        footer.extend_from_slice(&slen.to_le_bytes());
                        footer.extend_from_slice(sym.as_bytes());
                    }
                    if global_syms.len() > 1 {
                        for ids in &part_ids {
                            write_varint(&mut footer, ids.len() as u64);
                            let mut prev = 0u64;
                            for (i, &id) in ids.iter().enumerate() {
                                let v = u64::from(id);
                                if i == 0 {
                                    write_varint(&mut footer, v);
                                } else {
                                    write_varint(&mut footer, v - prev - 1);
                                }
                                prev = v;
                            }
                        }
                    }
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

        /// Reads metadata (`Format`, schema, row count, timestamp bounds, part
        /// index, and symbols) in O(1) without decoding compressed part payloads.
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
                        version: hdr.version,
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
                        symbols: hdr.symbols,
                    })
                }
                CONTAINER_MAGIC => {
                    let index = read_container_index(&mut src, total_bytes)?;
                    let first = index.parts[0];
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
                    index.verify_part_symbols(0, &hdr.symbols)?;
                    let mut total_rows = 0u64;
                    let mut min_ts = i64::MAX;
                    let mut max_ts = i64::MIN;
                    for p in &index.parts {
                        total_rows = total_rows
                            .checked_add(u64::from(p.rows))
                            .ok_or(Error::LimitExceeded("total row count overflow"))?;
                        min_ts = min_ts.min(p.min_ts);
                        max_ts = max_ts.max(p.max_ts);
                    }
                    let symbols = if index.symbols.is_empty() {
                        hdr.symbols
                    } else {
                        index.symbols
                    };
                    Ok(FileInfo {
                        format: Format::Blocked,
                        version: index.version,
                        total_bytes,
                        total_rows,
                        min_ts,
                        max_ts,
                        schema: hdr.schema,
                        parts: index.parts,
                        symbols,
                    })
                }
                _ => Err(Error::corrupt("unrecognized LOBP/LOBZ file magic")),
            }
        }

        /// Decodes an entire `LOBP` or `LOBZ` file, verifying container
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

            let index = read_container_index(&mut src, total_bytes)?;
            verify_container_crc(&mut src, total_bytes)?;

            let mut schema = None;
            let mut idx = 0usize;
            workers::ordered(
                self.workers,
                |bytes| {
                    let Some(&meta) = index.parts.get(idx) else {
                        return Ok(None);
                    };
                    let part_idx = idx;
                    idx += 1;
                    read_indexed_part(&mut src, meta, bytes, self.max_bytes)?;
                    Ok(Some((part_idx, meta)))
                },
                |(part_idx, meta), scratch, bytes| {
                    let (batch, stats) = part::decode(bytes, self.rows, self.max_bytes, scratch)?;
                    if stats.rows != meta.rows
                        || stats.min_ts != meta.min_ts
                        || stats.max_ts != meta.max_ts
                    {
                        return Err(Error::corrupt(
                            "decoded part metadata mismatches LOBZ footer",
                        ));
                    }
                    index.verify_part_symbols(part_idx, &stats.symbols)?;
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
            src: impl Read + Seek,
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            consume: impl FnMut(RecordBatch) -> Result<()>,
        ) -> Result<()> {
            self.decode_filtered(src, min_ts, max_ts, None, consume)
        }

        /// Decodes only rows matching an optional `[min_ts, max_ts]` timestamp
        /// range and an optional `symbol` filter.
        ///
        /// On `LOBZ` v1 containers, uses the `LOBX` footer time and symbol
        /// index to skip every non-matching part in O(1) via `Seek`.
        pub fn decode_filtered(
            self,
            mut src: impl Read + Seek,
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            symbol: Option<&str>,
            mut consume: impl FnMut(RecordBatch) -> Result<()>,
        ) -> Result<()> {
            self.validate()?;
            if let (Some(lo), Some(hi)) = (min_ts, max_ts)
                && lo > hi
            {
                return Err(Error::InvalidOptions("min_ts must be <= max_ts"));
            }
            if min_ts.is_none() && max_ts.is_none() && symbol.is_none() {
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
                    if symbol.is_some() && hdr.schema.index_of("symbol").is_err() {
                        return Err(Error::InvalidOptions(
                            "cannot filter by symbol: schema has no `symbol` column",
                        ));
                    }
                    if hdr.max_ts < lo
                        || hdr.min_ts > hi
                        || symbol.is_some_and(|s| !hdr.symbols.iter().any(|x| x == s))
                    {
                        return Ok(());
                    }
                    let (batch, _) = part::decode_filtered(
                        &bytes,
                        self.rows,
                        self.max_bytes,
                        symbol,
                        &mut Scratch::default(),
                    )?;
                    if batch.num_rows() == 0 {
                        return Ok(());
                    }
                    let filtered = part::filter_time_range(&batch, min_ts, max_ts)?;
                    if filtered.num_rows() > 0 {
                        consume(filtered)?;
                    }
                    Ok(())
                }
                CONTAINER_MAGIC => {
                    let index = read_container_index(&mut src, total_bytes)?;
                    let selected =
                        index.resolve_parts(&mut src, min_ts, max_ts, symbol, self.max_bytes)?;
                    if selected.is_empty() {
                        return Ok(());
                    }
                    let mut schema = None;
                    let mut idx = 0usize;
                    workers::ordered(
                        self.workers,
                        |bytes| {
                            let Some(&(part_idx, meta)) = selected.get(idx) else {
                                return Ok(None);
                            };
                            idx += 1;
                            read_indexed_part(&mut src, meta, bytes, self.max_bytes)?;
                            Ok(Some((part_idx, meta)))
                        },
                        |(part_idx, meta), scratch, bytes| {
                            let (batch, stats) = part::decode_filtered(
                                bytes,
                                self.rows,
                                self.max_bytes,
                                symbol,
                                scratch,
                            )?;
                            if stats.rows != meta.rows
                                || stats.min_ts != meta.min_ts
                                || stats.max_ts != meta.max_ts
                            {
                                return Err(Error::corrupt(
                                    "decoded part metadata mismatches LOBZ footer",
                                ));
                            }
                            index.verify_part_symbols(part_idx, &stats.symbols)?;
                            if batch.num_rows() == 0 {
                                return Ok(batch);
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

        /// Streams decoded [`BookEvent`] updates directly from a `LOBP` part or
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
                        None,
                        consume,
                    )?;
                    Ok(())
                }
                CONTAINER_MAGIC => {
                    let index = read_container_index(&mut src, total_bytes)?;
                    verify_container_crc(&mut src, total_bytes)?;
                    let selected: Vec<(usize, PartMeta)> =
                        index.parts.iter().copied().enumerate().collect();
                    self.stream_container_events(
                        &mut src,
                        &index,
                        &selected,
                        None,
                        None,
                        None,
                        &mut consume,
                    )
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
            src: impl Read + Seek,
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            consume: impl FnMut(BookEvent) -> Result<()>,
        ) -> Result<()> {
            self.decode_events_filtered(src, min_ts, max_ts, None, consume)
        }

        /// Streams decoded [`BookEvent`] updates matching an optional
        /// `[min_ts, max_ts]` timestamp range and an optional `symbol` filter.
        pub fn decode_events_filtered(
            self,
            mut src: impl Read + Seek,
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            symbol: Option<&str>,
            mut consume: impl FnMut(BookEvent) -> Result<()>,
        ) -> Result<()> {
            self.validate()?;
            if let (Some(lo), Some(hi)) = (min_ts, max_ts)
                && lo > hi
            {
                return Err(Error::InvalidOptions("min_ts must be <= max_ts"));
            }
            if min_ts.is_none() && max_ts.is_none() && symbol.is_none() {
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
                    if symbol.is_some() && hdr.schema.index_of("symbol").is_err() {
                        return Err(Error::InvalidOptions(
                            "cannot filter by symbol: schema has no `symbol` column",
                        ));
                    }
                    if hdr.max_ts < lo
                        || hdr.min_ts > hi
                        || symbol.is_some_and(|s| !hdr.symbols.iter().any(|x| x == s))
                    {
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
                        symbol,
                        consume,
                    )?;
                    Ok(())
                }
                CONTAINER_MAGIC => {
                    let index = read_container_index(&mut src, total_bytes)?;
                    let selected =
                        index.resolve_parts(&mut src, min_ts, max_ts, symbol, self.max_bytes)?;
                    if selected.is_empty() {
                        return Ok(());
                    }
                    self.stream_container_events(
                        &mut src,
                        &index,
                        &selected,
                        min_ts,
                        max_ts,
                        symbol,
                        &mut consume,
                    )
                }
                _ => Err(Error::corrupt("unrecognized LOBP/LOBZ file magic")),
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn stream_container_events(
            self,
            src: &mut (impl Read + Seek),
            index: &ContainerIndex,
            parts: &[(usize, PartMeta)],
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            symbol: Option<&str>,
            consume: &mut impl FnMut(BookEvent) -> Result<()>,
        ) -> Result<()> {
            let mut schema: Option<SchemaRef> = None;
            if self.workers == 1 {
                let mut scratch = Scratch::default();
                let mut bytes = Vec::new();
                for &(part_idx, meta) in parts {
                    read_indexed_part(src, meta, &mut bytes, self.max_bytes)?;
                    let expected = PartStats {
                        rows: meta.rows,
                        min_ts: meta.min_ts,
                        max_ts: meta.max_ts,
                        symbols: Vec::new(),
                    };
                    let (stats, part_schema) = part::decode_events(
                        &bytes,
                        self.rows,
                        &mut scratch,
                        Some(&expected),
                        schema.as_ref(),
                        min_ts,
                        max_ts,
                        symbol,
                        &mut *consume,
                    )?;
                    index.verify_part_symbols(part_idx, &stats.symbols)?;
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
                    let Some(&(part_idx, meta)) = parts.get(idx) else {
                        return Ok(None);
                    };
                    idx += 1;
                    read_indexed_part(src, meta, &mut buf.0, self.max_bytes)?;
                    Ok(Some((part_idx, meta)))
                },
                |(part_idx, meta), scratch, buf| {
                    let expected = PartStats {
                        rows: meta.rows,
                        min_ts: meta.min_ts,
                        max_ts: meta.max_ts,
                        symbols: Vec::new(),
                    };
                    // Defer allocation until the first emitted event, after `part::decode_events`
                    // has verified part CRC32, `rows <= self.rows`, `stats == expected`, and headers.
                    buf.1.clear();
                    let full_part = min_ts.is_none() && max_ts.is_none() && symbol.is_none();
                    let (stats, part_schema) = part::decode_events(
                        &buf.0,
                        self.rows,
                        scratch,
                        Some(&expected),
                        None,
                        min_ts,
                        max_ts,
                        symbol,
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
                    index.verify_part_symbols(part_idx, &stats.symbols)?;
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
        /// and `Pcodec` frame headers) across an entire `LOBP` or `LOBZ` v1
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
                    let (stats, _, header, frames) = part::decode_meta(&bytes, self.rows, None)?;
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
                    let index = read_container_index(&mut src, total_bytes)?;
                    verify_container_crc(&mut src, total_bytes)?;
                    let selected: Vec<(usize, PartMeta)> =
                        index.parts.iter().copied().enumerate().collect();
                    self.stream_container_meta(
                        &mut src,
                        &index,
                        &selected,
                        None,
                        None,
                        None,
                        &mut consume,
                    )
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
            src: impl Read + Seek,
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            consume: impl FnMut(PartFrames) -> Result<()>,
        ) -> Result<()> {
            self.decode_meta_filtered(src, min_ts, max_ts, None, consume)
        }

        /// Decodes per-part [`PartFrames`] metadata filtered to frames matching
        /// an optional `[min_ts, max_ts]` range and an optional `symbol`,
        /// skipping non-matching parts via the `LOBX` index and skipping
        /// vocabulary/`rANS` decoding completely.
        pub fn decode_meta_filtered(
            self,
            mut src: impl Read + Seek,
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            symbol: Option<&str>,
            mut consume: impl FnMut(PartFrames) -> Result<()>,
        ) -> Result<()> {
            self.validate()?;
            if let (Some(lo), Some(hi)) = (min_ts, max_ts)
                && lo > hi
            {
                return Err(Error::InvalidOptions("min_ts must be <= max_ts"));
            }
            if min_ts.is_none() && max_ts.is_none() && symbol.is_none() {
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
                    if symbol.is_some() && hdr.schema.index_of("symbol").is_err() {
                        return Err(Error::InvalidOptions(
                            "cannot filter by symbol: schema has no `symbol` column",
                        ));
                    }
                    if hdr.max_ts < lo
                        || hdr.min_ts > hi
                        || symbol.is_some_and(|s| !hdr.symbols.iter().any(|x| x == s))
                    {
                        return Ok(());
                    }
                    let (stats, _, header, mut frames) =
                        part::decode_meta(&bytes, self.rows, symbol)?;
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
                    let index = read_container_index(&mut src, total_bytes)?;
                    let selected =
                        index.resolve_parts(&mut src, min_ts, max_ts, symbol, self.max_bytes)?;
                    if selected.is_empty() {
                        return Ok(());
                    }
                    self.stream_container_meta(
                        &mut src,
                        &index,
                        &selected,
                        min_ts,
                        max_ts,
                        symbol,
                        &mut consume,
                    )
                }
                _ => Err(Error::corrupt("unrecognized LOBP/LOBZ file magic")),
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn stream_container_meta(
            self,
            src: &mut (impl Read + Seek),
            index: &ContainerIndex,
            parts: &[(usize, PartMeta)],
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            symbol: Option<&str>,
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
                    let Some(&(part_idx, meta)) = parts.get(idx) else {
                        return Ok(None);
                    };
                    idx += 1;
                    read_indexed_part(src, meta, bytes, self.max_bytes)?;
                    Ok(Some((part_idx, meta)))
                },
                |(part_idx, meta), _, bytes| {
                    let (stats, part_schema, header, mut frames) =
                        part::decode_meta(bytes, self.rows, symbol)?;
                    if stats.rows != meta.rows
                        || stats.min_ts != meta.min_ts
                        || stats.max_ts != meta.max_ts
                    {
                        return Err(Error::corrupt(
                            "decoded part metadata mismatches LOBZ footer",
                        ));
                    }
                    index.verify_part_symbols(part_idx, &stats.symbols)?;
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
                    let (hdr, _) = part::verify_part(
                        &bytes,
                        self.rows,
                        self.max_bytes,
                        &mut Scratch::default(),
                    )?;
                    let len = u32::try_from(total_bytes)
                        .map_err(|_| Error::LimitExceeded("LOBP part exceeds u32 length"))?;
                    Ok(FileInfo {
                        format: Format::Single,
                        version: hdr.version,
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
                        symbols: hdr.symbols,
                    })
                }
                CONTAINER_MAGIC => {
                    let index = read_container_index(&mut src, total_bytes)?;
                    let mut container_crc = Hasher::new();
                    container_crc.update(&index.header);
                    src.seek(SeekFrom::Start(CONTAINER_HEADER_LEN))?;

                    let mut schema: Option<SchemaRef> = None;
                    let mut first_part_symbols: Option<Vec<String>> = None;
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
                            let part_idx = idx;
                            idx += 1;
                            let mut len_buf = [0u8; 4];
                            src.read_exact(&mut len_buf)?;
                            if u32::from_le_bytes(len_buf) != meta.len {
                                return Err(Error::corrupt(
                                    "LOBZ part length prefix mismatches footer",
                                ));
                            }
                            read_part(&mut src, bytes, u64::from(meta.len), self.max_bytes)?;
                            Ok(Some((part_idx, meta)))
                        },
                        |(part_idx, meta), scratch, bytes| {
                            let (hdr, part_crc) =
                                part::verify_part(bytes, self.rows, self.max_bytes, scratch)?;
                            if hdr.rows != meta.rows
                                || hdr.min_ts != meta.min_ts
                                || hdr.max_ts != meta.max_ts
                            {
                                return Err(Error::corrupt(
                                    "decoded part metadata mismatches LOBZ footer",
                                ));
                            }
                            index.verify_part_symbols(part_idx, &hdr.symbols)?;
                            Ok((meta, hdr.schema, part_crc, hdr.symbols))
                        },
                        |(meta, part_schema, part_crc, part_symbols), _| {
                            check_schema_ref(&mut schema, &part_schema)?;
                            if first_part_symbols.is_none() {
                                first_part_symbols = Some(part_symbols);
                            }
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
                    let symbols = if index.symbols.is_empty() {
                        first_part_symbols.unwrap_or_default()
                    } else {
                        index.symbols
                    };
                    Ok(FileInfo {
                        format: Format::Blocked,
                        version: index.version,
                        total_bytes,
                        total_rows,
                        min_ts,
                        max_ts,
                        schema,
                        parts: index.parts,
                        symbols,
                    })
                }
                _ => Err(Error::corrupt("unrecognized LOBP/LOBZ file magic")),
            }
        }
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
    ) -> Result<ContainerIndex> {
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
        if !(4 + FOOTER_ENTRY_LEN..=MAX_FOOTER_BYTES).contains(&footer_len) {
            return Err(Error::corrupt("invalid LOBX footer length"));
        }
        let footer_start = total_bytes
            .checked_sub(FOOTER_TRAILER_LEN + footer_len as u64)
            .filter(|&start| start > CONTAINER_HEADER_LEN)
            .ok_or_else(|| Error::corrupt("LOBX footer overlaps LOBZ header"))?;

        src.seek(SeekFrom::Start(footer_start))?;
        let mut footer = vec![0u8; footer_len];
        src.read_exact(&mut footer)?;
        let (&part_count_bytes, after_count) = footer
            .split_first_chunk::<4>()
            .ok_or_else(|| Error::corrupt("invalid LOBX footer length"))?;
        let part_count = u32::from_le_bytes(part_count_bytes) as usize;
        let entries_len = part_count
            .checked_mul(FOOTER_ENTRY_LEN)
            .ok_or_else(|| Error::corrupt("LOBX part count overflow"))?;
        if part_count == 0 || 4 + entries_len > footer_len {
            return Err(Error::corrupt("LOBX part count mismatches footer length"));
        }
        let (entries_bytes, mut ext) = after_count
            .split_at_checked(entries_len)
            .ok_or_else(|| Error::corrupt("truncated LOBX part index"))?;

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

        let (symbols, part_symbol_ids) = if ext.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let tag = take::<1>(&mut ext)?[0];
            if tag != LOBX_EXT_SYMBOLS {
                return Err(Error::corrupt("unknown LOBX footer extension tag"));
            }
            let sym_count = u32::from_le_bytes(take(&mut ext)?) as usize;
            if sym_count == 0 || sym_count > footer_len {
                return Err(Error::corrupt("invalid LOBX symbol count"));
            }
            let mut symbols = Vec::with_capacity(sym_count);
            let mut seen = HashSet::with_capacity(sym_count);
            for _ in 0..sym_count {
                let slen = u32::from_le_bytes(take(&mut ext)?) as usize;
                let (raw, rest) = ext
                    .split_at_checked(slen)
                    .ok_or_else(|| Error::corrupt("truncated LOBX symbol string"))?;
                ext = rest;
                let s = std::str::from_utf8(raw)
                    .map_err(|_| Error::corrupt("non-UTF-8 symbol in LOBX footer"))?;
                if !seen.insert(s) {
                    return Err(Error::corrupt("duplicate symbol in LOBX footer"));
                }
                symbols.push(s.to_string());
            }
            let part_symbol_ids = if sym_count == 1 {
                vec![vec![0u32]; part_count]
            } else {
                let mut per_part = Vec::with_capacity(part_count);
                for _ in 0..part_count {
                    let count = usize::try_from(read_varint(&mut ext)?)
                        .map_err(|_| Error::corrupt("LOBX part symbol count overflow"))?;
                    if count == 0 || count > sym_count {
                        return Err(Error::corrupt("invalid LOBX part symbol count"));
                    }
                    let mut ids = Vec::with_capacity(count);
                    let mut prev = 0u64;
                    for i in 0..count {
                        let delta = read_varint(&mut ext)?;
                        let id = if i == 0 {
                            delta
                        } else {
                            prev.checked_add(1)
                                .and_then(|v| v.checked_add(delta))
                                .ok_or_else(|| Error::corrupt("LOBX symbol id overflow"))?
                        };
                        if id >= sym_count as u64 {
                            return Err(Error::corrupt("LOBX part symbol id out of range"));
                        }
                        ids.push(id as u32);
                        prev = id;
                    }
                    per_part.push(ids);
                }
                per_part
            };
            if !ext.is_empty() {
                return Err(Error::corrupt("trailing bytes in LOBX symbol index"));
            }
            (symbols, part_symbol_ids)
        };

        Ok(ContainerIndex {
            header: hdr,
            version,
            parts,
            symbols,
            part_symbol_ids,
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
                    bytes += chunk
                        .columns()
                        .iter()
                        .map(|c| match c.data_type() {
                            DataType::Utf8 => 4,
                            DataType::LargeUtf8 => 8,
                            _ => 0,
                        })
                        .sum::<usize>();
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
