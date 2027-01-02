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
mod side;
#[cfg(feature = "arrow")]
mod workers;

pub use codec::EncodeMode;
pub use error::{Error, Result};

/// Arrow-free core L2 order-book codec operating directly on Rust slices.
pub mod core {
    pub use crate::codec::{
        BookBbo, BookEvent, BookHeader, BookSeed, BookSeedLevel, BookSeedSlice, BookSlice,
        CORE_MAGIC, CORE_VERSION, DecodedBook, DecodedMeta, DecodedTicksBook, EncodeMode, Frame,
        MAX_PRICE_SPAN, MAX_SCALE, MAX_SEED_LEVELS, MAX_TICKS, Scratch, TicksBookSlice,
        decode_book, decode_book_seed, decode_book_with, decode_events, decode_events_with,
        decode_events_with_bbo, decode_events_with_seed, decode_meta, decode_ticks,
        decode_ticks_with, encode_book, encode_book_seeded, encode_book_with,
        encode_book_with_mode, encode_ticks, encode_ticks_seeded, encode_ticks_with,
        encode_ticks_with_mode,
    };
}

#[cfg(feature = "arrow")]
pub use crate::part::{PART_MAGIC, PART_VERSION};

#[cfg(feature = "arrow")]
mod container {
    use crate::{
        codec::{
            BookBbo, BookEvent, BookHeader, BookSeed, BookSeedLevel, EncodeMode, Frame, MAX_SCALE,
            MAX_SEED_LEVELS, MAX_TICKS, POW10_U64, PriceInput, QtyInput, Scratch, pow10_f64,
            read_varint, take, write_varint,
        },
        error::{Error, Result},
        part::{
            self, BookPartItem, Layout, PART_FLAG_MULTI_BOOK, PART_MAGIC, PartSeedInput, PartStats,
            StrCol, array, extract_price_column, extract_qty_column, fixed_scale_for_type,
            integer_values, parse_side_str,
        },
        workers,
    };
    use arrow_array::{Array, BooleanArray, RecordBatch};
    use arrow_schema::{DataType, SchemaRef};
    use arrow_select::concat::concat_batches;
    use crc32fast::Hasher;
    use std::{
        cell::Cell,
        collections::{BTreeMap, HashMap, HashSet},
        io::{Read, Seek, SeekFrom, Write},
    };

    /// Magic bytes prefixing every blocked `LOBZ` v1 container.
    pub const CONTAINER_MAGIC: &[u8; 4] = b"LOBZ";
    /// Wire format version for `LOBZ` containers.
    pub const CONTAINER_VERSION: u8 = 1;
    /// Container header flag (`hdr[5]`) indicating automatic cross-part book seeding.
    pub const CONTAINER_FLAG_SEEDED: u8 = 1 << 0;
    /// Magic tag identifying the `LOBX` seekable footer index inside `LOBZ` v1.
    pub const FOOTER_MAGIC: &[u8; 4] = b"LOBX";

    const CONTAINER_HEADER_LEN: u64 = 8;
    const MIN_LOBP_LEN: u32 = 36;
    const FOOTER_ENTRY_LEN: usize = 32;
    const FOOTER_TRAILER_LEN: u64 = 12;
    const MAX_FOOTER_BYTES: usize = 64 << 20;
    const LOBX_EXT_SYMBOLS: u8 = 1;

    trait ReadSeek: Read + Seek {}
    impl<T: Read + Seek> ReadSeek for T {}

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
        /// `true` when the `LOBZ` container was encoded with [`Options::seed`].
        pub seeded: bool,
    }

    /// One decoded starting resting order-book seed entry returned by
    /// [`Options::decode_seed_filtered`].
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct BookSeedEntry {
        /// Book-identity key column values in schema order (empty when no book-key columns).
        pub book_key: Vec<String>,
        /// Value of the `symbol` column when present in the schema.
        pub symbol: Option<String>,
        /// Decoded starting resting L2 book state for this book.
        pub seed: BookSeed,
    }

    /// Decoded starting resting book seeds for one part returned by
    /// [`Options::decode_seed_filtered`].
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct PartBookSeed {
        /// `LOBX` index entry (or single-part metadata for standalone `LOBP`).
        pub part: PartMeta,
        /// Embedded book seed entries matching the optional `symbol` filter.
        pub seeds: Vec<BookSeedEntry>,
    }

    /// Summary returned by crash-safe recovery [`Options::salvage`].
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct SalvageReport {
        pub input_bytes: u64,
        pub output_bytes: u64,
        pub recovered_parts: usize,
        pub recovered_rows: u64,
        pub stopped_at_offset: u64,
        pub discarded_bytes: u64,
        pub was_intact: bool,
        pub min_ts: i64,
        pub max_ts: i64,
        pub schema: SchemaRef,
        pub parts: Vec<PartMeta>,
        pub symbols: Vec<String>,
        pub seeded: bool,
    }

    /// Live L2 order-book state maintained in exact `10^-18` fixed-point units,
    /// supporting cross-part mixed-scale replay, signed prices, and mid-snapshot
    /// seed continuation.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct BookState {
        bids: BTreeMap<i128, u128>,
        asks: BTreeMap<i128, u128>,
        last_snap_key: Option<(i64, i64)>,
        continues_snapshot: bool,
    }

    impl BookState {
        /// Creates an empty order-book state.
        #[must_use]
        pub fn new() -> Self {
            Self::default()
        }

        /// Initializes a [`BookState`] from a decoded resting [`BookSeed`].
        #[must_use]
        pub fn from_seed(seed: &BookSeed) -> Self {
            let p_scale = seed.p_scale.min(MAX_SCALE);
            let q_scale = seed.q_scale.min(MAX_SCALE);
            let mut bids = BTreeMap::new();
            for lvl in &seed.bids {
                if lvl.qty_lots > 0 {
                    bids.insert(
                        price_to_18(lvl.price_ticks, p_scale),
                        qty_to_18(lvl.qty_lots, q_scale),
                    );
                }
            }
            let mut asks = BTreeMap::new();
            for lvl in &seed.asks {
                if lvl.qty_lots > 0 {
                    asks.insert(
                        price_to_18(lvl.price_ticks, p_scale),
                        qty_to_18(lvl.qty_lots, q_scale),
                    );
                }
            }
            Self {
                bids,
                asks,
                last_snap_key: None,
                continues_snapshot: seed.continues_snapshot,
            }
        }

        /// Applies one decoded [`BookEvent`], handling new-snapshot resets and
        /// zero-quantity level removals.
        pub fn apply(&mut self, ev: BookEvent) {
            if ev.is_snapshot {
                let key = (ev.ts, ev.u);
                if self.continues_snapshot {
                    self.continues_snapshot = false;
                } else if self.last_snap_key != Some(key) {
                    self.bids.clear();
                    self.asks.clear();
                }
                self.last_snap_key = Some(key);
            } else {
                self.continues_snapshot = false;
                self.last_snap_key = None;
            }

            let p18 = price_to_18(ev.price_ticks, ev.p_scale.min(MAX_SCALE));
            let side = if ev.is_bid {
                &mut self.bids
            } else {
                &mut self.asks
            };
            if ev.qty_lots == 0 {
                side.remove(&p18);
            } else {
                side.insert(p18, qty_to_18(ev.qty_lots, ev.q_scale.min(MAX_SCALE)));
            }
        }

        /// Returns the current best bid `(price, qty)` in exact `f64`, or `None`.
        #[must_use]
        pub fn best_bid(&self) -> Option<(f64, f64)> {
            self.bids
                .iter()
                .next_back()
                .map(|(&p18, &q18)| (price18_to_f64(p18), qty18_to_f64(q18)))
        }

        /// Returns the current best ask `(price, qty)` in exact `f64`, or `None`.
        #[must_use]
        pub fn best_ask(&self) -> Option<(f64, f64)> {
            self.asks
                .iter()
                .next()
                .map(|(&p18, &q18)| (price18_to_f64(p18), qty18_to_f64(q18)))
        }

        /// Returns the current best bid price in exact `10^-p_scale` ticks, or
        /// `None` if no bid is active or `p_scale` cannot represent the level exactly.
        #[must_use]
        pub fn best_bid_ticks(&self, p_scale: u8) -> Option<i64> {
            self.bids
                .keys()
                .next_back()
                .and_then(|&p18| price18_to_ticks(p18, p_scale))
        }

        /// Returns the current best ask price in exact `10^-p_scale` ticks, or
        /// `None` if no ask is active or `p_scale` cannot represent the level exactly.
        #[must_use]
        pub fn best_ask_ticks(&self, p_scale: u8) -> Option<i64> {
            self.asks
                .keys()
                .next()
                .and_then(|&p18| price18_to_ticks(p18, p_scale))
        }

        /// Returns the current top-of-book [`BookBbo`] in `10^-p_scale` ticks.
        #[must_use]
        pub fn bbo(&self, p_scale: u8) -> BookBbo {
            BookBbo {
                best_bid_ticks: self.best_bid_ticks(p_scale),
                best_ask_ticks: self.best_ask_ticks(p_scale),
            }
        }

        /// Number of currently resting bid price levels.
        #[must_use]
        pub fn bids_len(&self) -> usize {
            self.bids.len()
        }

        /// Number of currently resting ask price levels.
        #[must_use]
        pub fn asks_len(&self) -> usize {
            self.asks.len()
        }

        /// Clears all resting bid/ask levels and resets frame tracking state.
        pub fn clear(&mut self) {
            self.bids.clear();
            self.asks.clear();
            self.last_snap_key = None;
            self.continues_snapshot = false;
        }

        fn bbo_min_p_scale(&self) -> u8 {
            let b = self
                .bids
                .keys()
                .next_back()
                .map_or(0, |&p18| min_scale_18(p18.unsigned_abs()));
            let a = self
                .asks
                .keys()
                .next()
                .map_or(0, |&p18| min_scale_18(p18.unsigned_abs()));
            b.max(a)
        }
    }

    struct ContainerIndex {
        header: [u8; 8],
        version: u8,
        seeded: bool,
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
            src: &mut (impl Read + Seek + ?Sized),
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
        /// Embed starting resting book seeds (`BODY_FLAG_BOOK_SEED`) into each
        /// `LOBZ` part for O(1) mid-file BBO reconstruction.
        pub seed: bool,
    }

    impl Default for Options {
        fn default() -> Self {
            Self {
                workers: 1,
                rows: 1 << 21,
                max_bytes: 128 << 20,
                seed: false,
            }
        }
    }

    impl Options {
        /// Returns a copy of `self` with [`Options::seed`] set to `seed`.
        #[must_use]
        pub const fn with_seed(mut self, seed: bool) -> Self {
            self.seed = seed;
            self
        }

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
            let track_seeds = self.seed && format == Format::Blocked;
            let mut input = Batches {
                source: batches.into_iter().fuse(),
                pending: None,
                schema: None,
                tracker: track_seeds.then(BookTracker::default),
            };
            let mut crc = Hasher::new();
            let mut pos = 0u64;
            if format == Format::Blocked {
                let flags = if self.seed { CONTAINER_FLAG_SEEDED } else { 0 };
                let header = [
                    CONTAINER_MAGIC[0],
                    CONTAINER_MAGIC[1],
                    CONTAINER_MAGIC[2],
                    CONTAINER_MAGIC[3],
                    CONTAINER_VERSION,
                    flags,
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
                |(batch, seed_input), scratch, bytes| {
                    part::encode(&batch, seed_input.as_ref(), mode, scratch, bytes)
                },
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
                let (footer, _) = build_lobx_footer(&parts, &part_symbols)?;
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
        /// index, symbols, and seeded flag) in O(1) without decoding compressed
        /// part payloads.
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
                        seeded: false,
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
                        seeded: index.seeded,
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
            self.decode_events_dyn(&mut src, &mut consume)
        }

        fn decode_events_dyn(
            self,
            src: &mut dyn ReadSeek,
            consume: &mut dyn FnMut(BookEvent) -> Result<()>,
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
                    read_part(src, &mut bytes, total_bytes, self.max_bytes)?;
                    part::decode_events(
                        &bytes,
                        self.rows,
                        self.max_bytes,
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
                    let index = read_container_index(src, total_bytes)?;
                    verify_container_crc(src, total_bytes)?;
                    let selected: Vec<(usize, PartMeta)> =
                        index.parts.iter().copied().enumerate().collect();
                    self.stream_container_events(src, &index, &selected, None, None, None, consume)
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
            self.decode_events_filtered_dyn(&mut src, min_ts, max_ts, symbol, &mut consume)
        }

        fn decode_events_filtered_dyn(
            self,
            src: &mut dyn ReadSeek,
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            symbol: Option<&str>,
            consume: &mut dyn FnMut(BookEvent) -> Result<()>,
        ) -> Result<()> {
            self.validate()?;
            if let (Some(lo), Some(hi)) = (min_ts, max_ts)
                && lo > hi
            {
                return Err(Error::InvalidOptions("min_ts must be <= max_ts"));
            }
            if min_ts.is_none() && max_ts.is_none() && symbol.is_none() {
                return self.decode_events_dyn(src, consume);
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
                    read_part(src, &mut bytes, total_bytes, self.max_bytes)?;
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
                        self.max_bytes,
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
                    let index = read_container_index(src, total_bytes)?;
                    let selected =
                        index.resolve_parts(src, min_ts, max_ts, symbol, self.max_bytes)?;
                    if selected.is_empty() {
                        return Ok(());
                    }
                    self.stream_container_events(
                        src, &index, &selected, min_ts, max_ts, symbol, consume,
                    )
                }
                _ => Err(Error::corrupt("unrecognized LOBP/LOBZ file magic")),
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn stream_container_events(
            self,
            src: &mut dyn ReadSeek,
            index: &ContainerIndex,
            parts: &[(usize, PartMeta)],
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            symbol: Option<&str>,
            consume: &mut dyn FnMut(BookEvent) -> Result<()>,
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
                        self.max_bytes,
                        &mut scratch,
                        Some(&expected),
                        schema.as_ref(),
                        min_ts,
                        max_ts,
                        symbol,
                        consume,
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
                        self.max_bytes,
                        scratch,
                        Some(&expected),
                        None,
                        min_ts,
                        max_ts,
                        symbol,
                        &mut |ev| {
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
                    let (stats, _, header, frames) =
                        part::decode_meta(&bytes, self.rows, self.max_bytes, None)?;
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
                        part::decode_meta(&bytes, self.rows, self.max_bytes, symbol)?;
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
                        part::decode_meta(bytes, self.rows, self.max_bytes, symbol)?;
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
                        seeded: false,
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
                        seeded: index.seeded,
                    })
                }
                _ => Err(Error::corrupt("unrecognized LOBP/LOBZ file magic")),
            }
        }

        /// Seeks in O(1) via the `LOBX` index to the first part overlapping
        /// `min_ts` and `symbol`, decoding ONLY its embedded starting resting
        /// book seed(s) without decoding `side_bytes`, dictionary, or `rANS`.
        ///
        /// Returns `Ok(None)` if no part matches or the first matching part has
        /// no embedded book seed for the requested filter.
        pub fn decode_seed_filtered(
            self,
            mut src: impl Read + Seek,
            min_ts: Option<i64>,
            symbol: Option<&str>,
        ) -> Result<Option<PartBookSeed>> {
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
                    if min_ts.is_some() || symbol.is_some() {
                        let hdr = part::inspect_part(&bytes)?;
                        if symbol.is_some() && hdr.schema.index_of("symbol").is_err() {
                            return Err(Error::InvalidOptions(
                                "cannot filter by symbol: schema has no `symbol` column",
                            ));
                        }
                        if min_ts.is_some_and(|lo| hdr.max_ts < lo)
                            || symbol.is_some_and(|s| !hdr.symbols.iter().any(|x| x == s))
                        {
                            return Ok(None);
                        }
                    }
                    let (stats, _, raw_seeds) =
                        part::decode_seed(&bytes, self.rows, self.max_bytes, symbol)?;
                    if raw_seeds.is_empty() {
                        return Ok(None);
                    }
                    let len = u32::try_from(total_bytes)
                        .map_err(|_| Error::LimitExceeded("LOBP part exceeds u32 length"))?;
                    Ok(Some(PartBookSeed {
                        part: PartMeta {
                            offset: 0,
                            len,
                            rows: stats.rows,
                            min_ts: stats.min_ts,
                            max_ts: stats.max_ts,
                        },
                        seeds: raw_seeds
                            .into_iter()
                            .map(|(book_key, symbol, seed)| BookSeedEntry {
                                book_key,
                                symbol,
                                seed,
                            })
                            .collect(),
                    }))
                }
                CONTAINER_MAGIC => {
                    let index = read_container_index(&mut src, total_bytes)?;
                    let selected =
                        index.resolve_parts(&mut src, min_ts, None, symbol, self.max_bytes)?;
                    let mut bytes = Vec::new();
                    for &(part_idx, meta) in &selected {
                        read_indexed_part(&mut src, meta, &mut bytes, self.max_bytes)?;
                        let (stats, _, raw_seeds) =
                            part::decode_seed(&bytes, self.rows, self.max_bytes, symbol)?;
                        if stats.rows != meta.rows
                            || stats.min_ts != meta.min_ts
                            || stats.max_ts != meta.max_ts
                        {
                            return Err(Error::corrupt(
                                "decoded part metadata mismatches LOBZ footer",
                            ));
                        }
                        index.verify_part_symbols(part_idx, &stats.symbols)?;
                        if let Some(target) = symbol
                            && !stats.symbols.iter().any(|s| s == target)
                        {
                            continue;
                        }
                        if raw_seeds.is_empty() {
                            return Ok(None);
                        }
                        return Ok(Some(PartBookSeed {
                            part: meta,
                            seeds: raw_seeds
                                .into_iter()
                                .map(|(book_key, symbol, seed)| BookSeedEntry {
                                    book_key,
                                    symbol,
                                    seed,
                                })
                                .collect(),
                        }));
                    }
                    Ok(None)
                }
                _ => Err(Error::corrupt("unrecognized LOBP/LOBZ file magic")),
            }
        }

        /// Replays L2 events in `[min_ts, max_ts]` with a live [`BookState`]
        /// initialized from the first selected part's embedded `BODY_FLAG_BOOK_SEED`
        /// (if present).
        ///
        /// Rows in the first selected part with `ts < min_ts` still update
        /// `BookState` without being emitted, ensuring exact live BBO on the
        /// very first emitted event. Multi-book archives require `symbol.is_some()`.
        pub fn decode_events_with_book_filtered(
            self,
            mut src: impl Read + Seek,
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            symbol: Option<&str>,
            mut consume: impl FnMut(BookEvent, &BookState) -> Result<()>,
        ) -> Result<()> {
            self.decode_events_with_book_filtered_dyn(
                &mut src,
                min_ts,
                max_ts,
                symbol,
                &mut consume,
            )
        }

        fn decode_events_with_book_filtered_dyn(
            self,
            src: &mut dyn ReadSeek,
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            symbol: Option<&str>,
            consume: &mut dyn FnMut(BookEvent, &BookState) -> Result<()>,
        ) -> Result<()> {
            self.validate()?;
            if let (Some(lo), Some(hi)) = (min_ts, max_ts)
                && lo > hi
            {
                return Err(Error::InvalidOptions("min_ts must be <= max_ts"));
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
                    read_part(src, &mut bytes, total_bytes, self.max_bytes)?;
                    if min_ts.is_some() || max_ts.is_some() || symbol.is_some() {
                        let hdr = part::inspect_part(&bytes)?;
                        if symbol.is_some() && hdr.schema.index_of("symbol").is_err() {
                            return Err(Error::InvalidOptions(
                                "cannot filter by symbol: schema has no `symbol` column",
                            ));
                        }
                        if hdr.flags & PART_FLAG_MULTI_BOOK != 0 && symbol.is_none() {
                            return Err(Error::invalid_input(
                                "symbol filter required for multi-book BBO replay",
                            ));
                        }
                        if hdr.max_ts < lo
                            || hdr.min_ts > hi
                            || symbol.is_some_and(|s| !hdr.symbols.iter().any(|x| x == s))
                        {
                            return Ok(());
                        }
                    }
                    let mut book = BookState::new();
                    part::decode_events_for_book(
                        &bytes,
                        self.rows,
                        self.max_bytes,
                        &mut Scratch::default(),
                        None,
                        None,
                        None,
                        symbol,
                        true,
                        &mut |item| match item {
                            BookPartItem::Seed(seed) => {
                                if let Some(s) = seed {
                                    book = BookState::from_seed(&s);
                                }
                                Ok(())
                            }
                            BookPartItem::Event(ev) => {
                                book.apply(ev);
                                if ev.ts >= lo && ev.ts <= hi {
                                    consume(ev, &book)?;
                                }
                                Ok(())
                            }
                        },
                    )?;
                    Ok(())
                }
                CONTAINER_MAGIC => {
                    let index = read_container_index(src, total_bytes)?;
                    if symbol.is_none() && index.symbols.len() > 1 {
                        return Err(Error::invalid_input(
                            "symbol filter required for multi-book BBO replay",
                        ));
                    }
                    let selected = if min_ts.is_none() && max_ts.is_none() && symbol.is_none() {
                        verify_container_crc(src, total_bytes)?;
                        index.parts.iter().copied().enumerate().collect()
                    } else {
                        index.resolve_parts(src, min_ts, max_ts, symbol, self.max_bytes)?
                    };
                    if selected.is_empty() {
                        return Ok(());
                    }

                    let mut schema: Option<SchemaRef> = None;
                    let mut first_book_key: Option<Vec<String>> = None;
                    let mut book = BookState::new();
                    let mut initialized = false;

                    if self.workers == 1 {
                        let mut scratch = Scratch::default();
                        let mut bytes = Vec::new();
                        for &(part_idx, meta) in &selected {
                            read_indexed_part(src, meta, &mut bytes, self.max_bytes)?;
                            let expected = PartStats {
                                rows: meta.rows,
                                min_ts: meta.min_ts,
                                max_ts: meta.max_ts,
                                symbols: Vec::new(),
                            };
                            let want_seed = !initialized;
                            let part_meta = part::decode_events_for_book(
                                &bytes,
                                self.rows,
                                self.max_bytes,
                                &mut scratch,
                                Some(&expected),
                                schema.as_ref(),
                                first_book_key.as_deref(),
                                symbol,
                                want_seed,
                                &mut |item| match item {
                                    BookPartItem::Seed(seed) => {
                                        if let Some(s) = seed {
                                            book = BookState::from_seed(&s);
                                        }
                                        initialized = true;
                                        Ok(())
                                    }
                                    BookPartItem::Event(ev) => {
                                        book.apply(ev);
                                        if ev.ts >= lo && ev.ts <= hi {
                                            consume(ev, &book)?;
                                        }
                                        Ok(())
                                    }
                                },
                            )?;
                            index.verify_part_symbols(part_idx, &part_meta.stats.symbols)?;
                            check_schema_ref(&mut schema, &part_meta.schema)?;
                            if let Some(key) = part_meta.book_key {
                                if let Some(ref first_key) = first_book_key {
                                    if first_key != &key {
                                        return Err(Error::invalid_input(
                                            "symbol filter required for multi-book BBO replay",
                                        ));
                                    }
                                } else {
                                    first_book_key = Some(key);
                                }
                            }
                        }
                        return Ok(());
                    }

                    let mut idx = 0usize;
                    workers::ordered_with_buf::<(Vec<u8>, Vec<BookEvent>), _, _>(
                        self.workers,
                        |buf| {
                            let Some(&(part_idx, meta)) = selected.get(idx) else {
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
                            buf.1.clear();
                            let mut part_seed = None;
                            let part_meta = part::decode_events_for_book(
                                &buf.0,
                                self.rows,
                                self.max_bytes,
                                scratch,
                                Some(&expected),
                                None,
                                None,
                                symbol,
                                true,
                                &mut |item| match item {
                                    BookPartItem::Seed(seed) => {
                                        part_seed = seed;
                                        Ok(())
                                    }
                                    BookPartItem::Event(ev) => {
                                        buf.1.push(ev);
                                        Ok(())
                                    }
                                },
                            )?;
                            index.verify_part_symbols(part_idx, &part_meta.stats.symbols)?;
                            Ok((part_meta.schema, part_meta.book_key, part_seed))
                        },
                        |(part_schema, part_book_key, part_seed), buf| {
                            check_schema_ref(&mut schema, &part_schema)?;
                            if let Some(key) = part_book_key {
                                if let Some(ref first_key) = first_book_key {
                                    if first_key != &key {
                                        return Err(Error::invalid_input(
                                            "symbol filter required for multi-book BBO replay",
                                        ));
                                    }
                                } else {
                                    first_book_key = Some(key);
                                }
                                if !initialized {
                                    if let Some(s) = part_seed {
                                        book = BookState::from_seed(&s);
                                    }
                                    initialized = true;
                                }
                            }
                            for ev in buf.1.drain(..) {
                                book.apply(ev);
                                if ev.ts >= lo && ev.ts <= hi {
                                    consume(ev, &book)?;
                                }
                            }
                            Ok(())
                        },
                    )
                }
                _ => Err(Error::corrupt("unrecognized LOBP/LOBZ file magic")),
            }
        }

        /// Replays L2 events in `[min_ts, max_ts]` with exact live top-of-book
        /// [`BookBbo`] normalized to `ev.p_scale` (upscaling `ev.p_scale` if a
        /// resting level has finer decimal resolution).
        ///
        /// Initializes the live book from the first selected part's embedded
        /// `BODY_FLAG_BOOK_SEED` (if present). Requires single-book or
        /// `symbol.is_some()` on multi-symbol containers.
        pub fn decode_events_with_bbo_filtered(
            self,
            src: impl Read + Seek,
            min_ts: Option<i64>,
            max_ts: Option<i64>,
            symbol: Option<&str>,
            mut consume: impl FnMut(BookEvent, BookBbo) -> Result<()>,
        ) -> Result<()> {
            self.decode_events_with_book_filtered(src, min_ts, max_ts, symbol, |mut ev, book| {
                let target_scale = ev.p_scale.max(book.bbo_min_p_scale());
                if target_scale > ev.p_scale {
                    let shift = target_scale - ev.p_scale;
                    if let Some(scaled) = i128::from(ev.price_ticks)
                        .checked_mul(i128::from(POW10_U64[usize::from(shift)]))
                        .filter(|v| v.unsigned_abs() < u128::from(MAX_TICKS))
                    {
                        ev.price_ticks = scaled as i64;
                        ev.p_scale = target_scale;
                    }
                }
                let bbo = book.bbo(ev.p_scale);
                consume(ev, bbo)
            })
        }

        /// Crash-safe prefix recovery for truncated or partially corrupted `LOBZ`
        /// v1 containers.
        ///
        /// Walks `LOBP` parts sequentially from byte 8, verifying each part's
        /// CRC32, schema consistency, and lossless decodability, writes the
        /// valid prefix and a freshly rebuilt `LOBX` footer + container CRC32
        /// to `dst`, and returns a [`SalvageReport`].
        ///
        /// Never silently drops a valid `LOBP` part due to tight `Options`
        /// (`rows` or `max_bytes` limits propagate as [`Error::LimitExceeded`]).
        /// Fails with zero bytes written to `dst` if no valid part can be recovered.
        pub fn salvage(
            self,
            mut src: impl Read + Seek,
            mut dst: impl Write,
        ) -> Result<SalvageReport> {
            enum SalvageTask {
                Part {
                    start_cursor: u64,
                    offset: u64,
                    len: u32,
                },
                BudgetExceeded,
            }

            enum SalvageOutcome {
                Valid {
                    start_cursor: u64,
                    meta: PartMeta,
                    schema: SchemaRef,
                    symbols: Vec<String>,
                    part_crc: u32,
                },
                Stop {
                    start_cursor: u64,
                },
                LimitExceeded(&'static str),
            }

            self.validate()?;
            let input_bytes = src.seek(SeekFrom::End(0))?;
            src.rewind()?;
            if input_bytes < 4 {
                return Err(Error::corrupt("truncated LOBZ container header"));
            }
            let mut magic = [0u8; 4];
            src.read_exact(&mut magic)?;
            if &magic == PART_MAGIC {
                return Err(Error::invalid_input(
                    "salvage only supports blocked LOBZ containers, not standalone LOBP files",
                ));
            }
            if &magic != CONTAINER_MAGIC {
                return Err(Error::corrupt("unrecognized LOBZ container magic"));
            }
            if input_bytes < CONTAINER_HEADER_LEN {
                return Err(Error::corrupt("truncated LOBZ container header"));
            }
            let mut rest_hdr = [0u8; 4];
            src.read_exact(&mut rest_hdr)?;
            let hdr = [
                magic[0],
                magic[1],
                magic[2],
                magic[3],
                rest_hdr[0],
                rest_hdr[1],
                rest_hdr[2],
                rest_hdr[3],
            ];
            if hdr[4] != CONTAINER_VERSION {
                return Err(Error::corrupt(format!(
                    "unsupported LOBZ version {} (expected {CONTAINER_VERSION})",
                    hdr[4]
                )));
            }
            if hdr[5] & !CONTAINER_FLAG_SEEDED != 0 || hdr[6] != 0 || hdr[7] != 0 {
                return Err(Error::corrupt("non-zero reserved flags in LOBZ header"));
            }
            let seeded = hdr[5] & CONTAINER_FLAG_SEEDED != 0;

            let stop_scan = Cell::new(false);
            let mut cursor = CONTAINER_HEADER_LEN;
            let mut scan_done = false;

            let mut out_crc = Hasher::new();
            let mut out_pos = 0u64;
            let mut first_schema: Option<SchemaRef> = None;
            let mut parts: Vec<PartMeta> = Vec::new();
            let mut part_symbols: Vec<Vec<String>> = Vec::new();
            let mut recovered_rows = 0u64;
            let mut min_ts = i64::MAX;
            let mut max_ts = i64::MIN;
            let mut stopped_at: Option<u64> = None;

            workers::ordered(
                self.workers,
                |bytes| {
                    if stop_scan.get() || scan_done {
                        return Ok(None);
                    }
                    let rem = input_bytes.saturating_sub(cursor);
                    if rem < 4 + u64::from(MIN_LOBP_LEN) {
                        scan_done = true;
                        return Ok(None);
                    }
                    let mut len_magic = [0u8; 8];
                    src.read_exact(&mut len_magic)?;
                    let part_len = u32::from_le_bytes([
                        len_magic[0],
                        len_magic[1],
                        len_magic[2],
                        len_magic[3],
                    ]);
                    if &len_magic[4..8] != PART_MAGIC
                        || part_len < MIN_LOBP_LEN
                        || u64::from(part_len) > rem - 4
                    {
                        scan_done = true;
                        return Ok(None);
                    }
                    if part_len as usize > self.max_bytes {
                        scan_done = true;
                        return Ok(Some(SalvageTask::BudgetExceeded));
                    }
                    bytes.resize(part_len as usize, 0);
                    bytes[..4].copy_from_slice(&len_magic[4..8]);
                    src.read_exact(&mut bytes[4..])?;
                    let start_cursor = cursor;
                    let offset = cursor + 4;
                    cursor += 4 + u64::from(part_len);
                    Ok(Some(SalvageTask::Part {
                        start_cursor,
                        offset,
                        len: part_len,
                    }))
                },
                |task, scratch, bytes| match task {
                    SalvageTask::BudgetExceeded => Ok(SalvageOutcome::LimitExceeded(
                        "LOBP part exceeds configured max_bytes",
                    )),
                    SalvageTask::Part {
                        start_cursor,
                        offset,
                        len,
                    } => match part::verify_part(bytes, self.rows, self.max_bytes, scratch) {
                        Ok((hdr, part_crc)) => Ok(SalvageOutcome::Valid {
                            start_cursor,
                            meta: PartMeta {
                                offset,
                                len,
                                rows: hdr.rows,
                                min_ts: hdr.min_ts,
                                max_ts: hdr.max_ts,
                            },
                            schema: hdr.schema,
                            symbols: hdr.symbols,
                            part_crc,
                        }),
                        Err(Error::LimitExceeded(msg)) => Ok(SalvageOutcome::LimitExceeded(msg)),
                        Err(Error::Io(err)) => Err(Error::Io(err)),
                        Err(
                            Error::CorruptData(_)
                            | Error::UnsupportedSchema(_)
                            | Error::InvalidInput(_)
                            | Error::InvalidOptions(_),
                        ) => Ok(SalvageOutcome::Stop { start_cursor }),
                    },
                },
                |outcome, bytes| {
                    if stop_scan.get() {
                        return Ok(());
                    }
                    match outcome {
                        SalvageOutcome::Stop { start_cursor } => {
                            stop_scan.set(true);
                            stopped_at = Some(start_cursor);
                            Ok(())
                        }
                        SalvageOutcome::LimitExceeded(msg) => Err(Error::LimitExceeded(msg)),
                        SalvageOutcome::Valid {
                            start_cursor,
                            meta,
                            schema,
                            symbols,
                            part_crc,
                        } => {
                            if let Some(ref expected_schema) = first_schema {
                                if expected_schema.as_ref() != schema.as_ref() {
                                    stop_scan.set(true);
                                    stopped_at = Some(start_cursor);
                                    return Ok(());
                                }
                            } else {
                                dst.write_all(&hdr)?;
                                out_crc.update(&hdr);
                                out_pos = CONTAINER_HEADER_LEN;
                                first_schema = Some(schema);
                            }
                            let len_bytes = meta.len.to_le_bytes();
                            dst.write_all(&len_bytes)?;
                            out_crc.update(&len_bytes);
                            dst.write_all(bytes)?;
                            combine_part_crc(&mut out_crc, part_crc, meta.len as usize);
                            out_pos += 4 + u64::from(meta.len);
                            recovered_rows = recovered_rows
                                .checked_add(u64::from(meta.rows))
                                .ok_or(Error::LimitExceeded("total row count overflow"))?;
                            min_ts = min_ts.min(meta.min_ts);
                            max_ts = max_ts.max(meta.max_ts);
                            parts.push(meta);
                            part_symbols.push(symbols);
                            Ok(())
                        }
                    }
                },
            )?;

            let Some(schema) = first_schema else {
                return Err(Error::corrupt(
                    "no recoverable LOBP parts found in LOBZ container",
                ));
            };
            let stopped_at_offset = stopped_at.unwrap_or(out_pos);
            debug_assert_eq!(stopped_at_offset, out_pos);

            let was_intact = match read_container_index(&mut src, input_bytes) {
                Ok(index)
                    if index.header == hdr
                        && index.parts == parts
                        && part_symbols
                            .iter()
                            .enumerate()
                            .all(|(i, syms)| index.verify_part_symbols(i, syms).is_ok()) =>
                {
                    let mut check_crc = out_crc.clone();
                    check_crc.update(&index.footer);
                    check_crc.update(&index.footer_len_bytes);
                    check_crc.update(FOOTER_MAGIC);
                    check_crc.finalize() == index.file_crc
                }
                _ => false,
            };
            let discarded_bytes = if was_intact {
                0
            } else {
                input_bytes.saturating_sub(stopped_at_offset)
            };

            let (footer, symbols) = build_lobx_footer(&parts, &part_symbols)?;
            let footer_len = u32::try_from(footer.len())
                .map_err(|_| Error::LimitExceeded("footer index exceeds u32 length"))?;
            let flen_bytes = footer_len.to_le_bytes();
            dst.write_all(&footer)?;
            out_crc.update(&footer);
            dst.write_all(&flen_bytes)?;
            out_crc.update(&flen_bytes);
            dst.write_all(FOOTER_MAGIC)?;
            out_crc.update(FOOTER_MAGIC);
            let file_crc = out_crc.finalize();
            dst.write_all(&file_crc.to_le_bytes())?;
            let output_bytes = out_pos + footer.len() as u64 + FOOTER_TRAILER_LEN;

            Ok(SalvageReport {
                input_bytes,
                output_bytes,
                recovered_parts: parts.len(),
                recovered_rows,
                stopped_at_offset,
                discarded_bytes,
                was_intact,
                min_ts,
                max_ts,
                schema,
                parts,
                symbols,
                seeded,
            })
        }
    }

    fn build_lobx_footer(
        parts: &[PartMeta],
        part_symbols: &[Vec<String>],
    ) -> Result<(Vec<u8>, Vec<String>)> {
        let mut footer = Vec::with_capacity(4 + parts.len() * FOOTER_ENTRY_LEN);
        let part_count = u32::try_from(parts.len())
            .map_err(|_| Error::LimitExceeded("part count exceeds u32"))?;
        footer.extend_from_slice(&part_count.to_le_bytes());
        for p in parts {
            footer.extend_from_slice(&p.offset.to_le_bytes());
            footer.extend_from_slice(&p.len.to_le_bytes());
            footer.extend_from_slice(&p.rows.to_le_bytes());
            footer.extend_from_slice(&p.min_ts.to_le_bytes());
            footer.extend_from_slice(&p.max_ts.to_le_bytes());
        }
        let mut global_syms: Vec<String> = Vec::new();
        if part_symbols.iter().any(|s| !s.is_empty()) {
            let mut sym_map: HashMap<&str, u32> = HashMap::new();
            let mut part_ids: Vec<Vec<u32>> = Vec::with_capacity(part_symbols.len());
            for syms in part_symbols {
                let mut ids = Vec::with_capacity(syms.len());
                for sym in syms {
                    let id = if let Some(&id) = sym_map.get(sym.as_str()) {
                        id
                    } else {
                        let id = u32::try_from(global_syms.len())
                            .map_err(|_| Error::LimitExceeded("symbol count exceeds u32"))?;
                        global_syms.push(sym.clone());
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
        Ok((footer, global_syms))
    }

    fn combine_part_crc(crc: &mut Hasher, part_body_crc: u32, part_len: usize) {
        debug_assert!(part_len >= 4);
        let mut part_hasher = Hasher::new_with_initial_len(part_body_crc, (part_len - 4) as u64);
        part_hasher.update(&part_body_crc.to_le_bytes());
        crc.combine(&part_hasher);
    }

    fn read_container_index(
        src: &mut (impl Read + Seek + ?Sized),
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
        if hdr[5] & !CONTAINER_FLAG_SEEDED != 0 || hdr[6] != 0 || hdr[7] != 0 {
            return Err(Error::corrupt("non-zero reserved flags in LOBZ header"));
        }
        let seeded = hdr[5] & CONTAINER_FLAG_SEEDED != 0;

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
            let max_syms = ext.len() / 4;
            if sym_count == 0 || sym_count > max_syms {
                return Err(Error::corrupt("invalid LOBX symbol count"));
            }
            if sym_count > 1
                && ext.len()
                    < sym_count
                        .saturating_mul(4)
                        .saturating_add(part_count.saturating_mul(2))
            {
                return Err(Error::corrupt("truncated LOBX symbol index"));
            }
            let init_cap = sym_count.min(1024);
            let mut symbols = Vec::with_capacity(init_cap);
            let mut seen = HashSet::with_capacity(init_cap);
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
                    if count == 0 || count > sym_count || count > ext.len() {
                        return Err(Error::corrupt("invalid LOBX part symbol count"));
                    }
                    let mut ids = Vec::with_capacity(count.min(1024));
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
            seeded,
            parts,
            symbols,
            part_symbol_ids,
            footer,
            footer_len_bytes,
            file_crc,
        })
    }

    fn verify_container_crc(src: &mut (impl Read + Seek + ?Sized), total_bytes: u64) -> Result<()> {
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
        src: &mut (impl Read + Seek + ?Sized),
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

    fn read_part(
        src: &mut (impl Read + ?Sized),
        out: &mut Vec<u8>,
        len: u64,
        limit: usize,
    ) -> Result<()> {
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

    // -----------------------------------------------------------------------
    // Exact 10^-18 fixed-point helpers & producer-thread BookTracker
    // -----------------------------------------------------------------------

    #[inline]
    fn price_to_18(price_ticks: i64, p_scale: u8) -> i128 {
        i128::from(price_ticks) * i128::from(POW10_U64[usize::from(MAX_SCALE - p_scale)])
    }

    #[inline]
    fn qty_to_18(qty_lots: u64, q_scale: u8) -> u128 {
        u128::from(qty_lots) * u128::from(POW10_U64[usize::from(MAX_SCALE - q_scale)])
    }

    #[inline]
    fn min_scale_18(abs_v18: u128) -> u8 {
        if abs_v18 == 0 {
            return 0;
        }
        let mut tz = MAX_SCALE;
        while tz > 0 && !abs_v18.is_multiple_of(u128::from(POW10_U64[usize::from(tz)])) {
            tz -= 1;
        }
        MAX_SCALE - tz
    }

    #[inline]
    fn price18_to_ticks(p18: i128, p_scale: u8) -> Option<i64> {
        if p_scale > MAX_SCALE {
            return None;
        }
        let unit = i128::from(POW10_U64[usize::from(MAX_SCALE - p_scale)]);
        if p18 % unit != 0 {
            return None;
        }
        let ticks = p18 / unit;
        if ticks.unsigned_abs() >= u128::from(MAX_TICKS) {
            return None;
        }
        Some(ticks as i64)
    }

    #[inline]
    fn qty18_to_lots(q18: u128, q_scale: u8) -> Option<u64> {
        if q_scale > MAX_SCALE {
            return None;
        }
        let unit = u128::from(POW10_U64[usize::from(MAX_SCALE - q_scale)]);
        if !q18.is_multiple_of(unit) {
            return None;
        }
        let lots = q18 / unit;
        if lots == 0 || lots >= u128::from(MAX_TICKS) {
            return None;
        }
        Some(lots as u64)
    }

    #[inline]
    fn price18_to_f64(p18: i128) -> f64 {
        let s = min_scale_18(p18.unsigned_abs());
        let ticks = (p18 / i128::from(POW10_U64[usize::from(MAX_SCALE - s)])) as i64;
        ticks as f64 / pow10_f64(s)
    }

    #[inline]
    fn qty18_to_f64(q18: u128) -> f64 {
        let s = min_scale_18(q18);
        let lots = (q18 / u128::from(POW10_U64[usize::from(MAX_SCALE - s)])) as u64;
        lots as f64 / pow10_f64(s)
    }

    fn f64_price_to_18(x: f64, hint: &mut u8) -> Result<i128> {
        let neg_zero_bits = (-0.0f64).to_bits();
        if !x.is_finite() || x.to_bits() == neg_zero_bits {
            return Err(Error::invalid_input(
                "prices must be finite (no -0.0) and fit an exact 0..=18 decimal scale with |price| < 1e18",
            ));
        }
        let h = *hint;
        if h <= 15 {
            let factor = pow10_f64(h);
            let rounded = (x * factor).round();
            if rounded.abs() < MAX_TICKS as f64 && (rounded / factor).to_bits() == x.to_bits() {
                let ticks = rounded as i64;
                if h == 0 || ticks % 10 != 0 {
                    return Ok(price_to_18(ticks, h));
                }
            }
        }
        for scale in 0..=MAX_SCALE {
            let factor = pow10_f64(scale);
            let rounded = (x * factor).round();
            if rounded.abs() < MAX_TICKS as f64 && (rounded / factor).to_bits() == x.to_bits() {
                *hint = scale;
                return Ok(price_to_18(rounded as i64, scale));
            }
        }
        Err(Error::invalid_input(
            "prices must be finite (no -0.0) and fit an exact 0..=18 decimal scale with |price| < 1e18",
        ))
    }

    fn f64_qty_to_18(x: f64, hint: &mut u8) -> Result<u128> {
        if !x.is_finite() || x.is_sign_negative() {
            return Err(Error::invalid_input(
                "quantities must be finite, non-negative (no -0.0), and fit an exact 0..=18 decimal scale below 1e18",
            ));
        }
        let h = *hint;
        if h <= 15 {
            let factor = pow10_f64(h);
            let rounded = (x * factor).round();
            if rounded < MAX_TICKS as f64 && (rounded / factor).to_bits() == x.to_bits() {
                let lots = rounded as u64;
                if h == 0 || lots % 10 != 0 {
                    return Ok(qty_to_18(lots, h));
                }
            }
        }
        for scale in 0..=MAX_SCALE {
            let factor = pow10_f64(scale);
            let rounded = (x * factor).round();
            if rounded < MAX_TICKS as f64 && (rounded / factor).to_bits() == x.to_bits() {
                *hint = scale;
                return Ok(qty_to_18(rounded as u64, scale));
            }
        }
        Err(Error::invalid_input(
            "quantities must be finite, non-negative (no -0.0), and fit an exact 0..=18 decimal scale below 1e18",
        ))
    }

    #[derive(Default)]
    struct BookTrackerState {
        bids: BTreeMap<i128, u128>,
        asks: BTreeMap<i128, u128>,
        last_snap_key: Option<(i64, i64)>,
    }

    impl BookTrackerState {
        #[inline]
        fn apply_row(&mut self, key: (i64, i64, bool), is_bid: bool, p18: i128, q18: u128) {
            if key.2 {
                let snap_key = (key.0, key.1);
                if self.last_snap_key != Some(snap_key) {
                    self.bids.clear();
                    self.asks.clear();
                }
                self.last_snap_key = Some(snap_key);
            } else {
                self.last_snap_key = None;
            }
            let side = if is_bid {
                &mut self.bids
            } else {
                &mut self.asks
            };
            if q18 == 0 {
                side.remove(&p18);
            } else {
                side.insert(p18, q18);
            }
        }

        fn snapshot_seed(
            &self,
            first_key: (i64, i64, bool),
            fixed_p_scale: Option<u8>,
            fixed_q_scale: Option<u8>,
        ) -> Result<Option<BookSeed>> {
            if self.bids.is_empty() && self.asks.is_empty() {
                return Ok(None);
            }
            let starts_new_snapshot =
                first_key.2 && self.last_snap_key != Some((first_key.0, first_key.1));
            if starts_new_snapshot {
                return Ok(None);
            }
            let total_levels = self.bids.len().saturating_add(self.asks.len());
            if total_levels > MAX_SEED_LEVELS {
                return Err(Error::LimitExceeded(
                    "resting book depth exceeds MAX_SEED_LEVELS",
                ));
            }
            let p_scale = fixed_p_scale.unwrap_or_else(|| {
                let mut s = 0u8;
                for &p18 in self.bids.keys().chain(self.asks.keys()) {
                    s = s.max(min_scale_18(p18.unsigned_abs()));
                }
                s
            });
            let q_scale = fixed_q_scale.unwrap_or_else(|| {
                let mut s = 0u8;
                for &q18 in self.bids.values().chain(self.asks.values()) {
                    s = s.max(min_scale_18(q18));
                }
                s
            });

            let mut bids = Vec::with_capacity(self.bids.len());
            for (&p18, &q18) in &self.bids {
                let price_ticks = price18_to_ticks(p18, p_scale).ok_or_else(|| {
                    Error::invalid_input(
                        "resting book seed price exceeds MAX_TICKS at common scale",
                    )
                })?;
                let qty_lots = qty18_to_lots(q18, q_scale).ok_or_else(|| {
                    Error::invalid_input("resting book seed qty exceeds MAX_TICKS at common scale")
                })?;
                bids.push(BookSeedLevel {
                    price_ticks,
                    qty_lots,
                });
            }
            let mut asks = Vec::with_capacity(self.asks.len());
            for (&p18, &q18) in &self.asks {
                let price_ticks = price18_to_ticks(p18, p_scale).ok_or_else(|| {
                    Error::invalid_input(
                        "resting book seed price exceeds MAX_TICKS at common scale",
                    )
                })?;
                let qty_lots = qty18_to_lots(q18, q_scale).ok_or_else(|| {
                    Error::invalid_input("resting book seed qty exceeds MAX_TICKS at common scale")
                })?;
                asks.push(BookSeedLevel {
                    price_ticks,
                    qty_lots,
                });
            }
            Ok(Some(BookSeed {
                p_scale,
                q_scale,
                continues_snapshot: first_key.2,
                bids,
                asks,
            }))
        }
    }

    #[derive(Default)]
    struct BookTracker {
        books: HashMap<Vec<String>, BookTrackerState>,
    }

    impl BookTracker {
        fn process_part(&mut self, batch: &RecordBatch) -> Result<PartSeedInput> {
            let rows = batch.num_rows();
            let schema = batch.schema_ref();
            let layout = Layout::parse(schema)?;

            if batch.column(layout.ts).null_count() != 0
                || batch.column(layout.side).null_count() != 0
                || batch.column(layout.price).null_count() != 0
                || batch.column(layout.qty).null_count() != 0
                || layout
                    .strings
                    .iter()
                    .any(|&i| batch.column(i).null_count() != 0)
            {
                return Err(Error::invalid_input(
                    "required core and book-key columns must have zero nulls",
                ));
            }

            let ts = integer_values(batch.column(layout.ts))?;
            let u_col = layout.u.map(|i| batch.column(i));
            let u_vals = u_col.map(integer_values).transpose()?;
            let snap_arr = layout
                .snap
                .map(|i| array::<BooleanArray>(batch.column(i)))
                .transpose()?;

            let frame_key_at = |r: usize| -> (i64, i64, bool) {
                let t = ts[r];
                let uv = match (u_col, u_vals) {
                    (Some(col), Some(vals)) if col.is_valid(r) => vals[r],
                    _ => 0,
                };
                let sn = snap_arr.is_some_and(|a| a.is_valid(r) && a.value(r));
                (t, uv, sn)
            };

            let side_bool_ref: Option<&BooleanArray>;
            let side_flags: Vec<bool>;
            if batch.column(layout.side).data_type() == &DataType::Boolean {
                side_bool_ref = Some(array::<BooleanArray>(batch.column(layout.side))?);
                side_flags = Vec::new();
            } else {
                side_bool_ref = None;
                side_flags = parse_side_str(batch.column(layout.side))?;
            }
            let is_bid_at = |r: usize| match side_bool_ref {
                Some(arr) => arr.value(r),
                None => side_flags[r],
            };

            let extracted_p = extract_price_column(batch.column(layout.price))?;
            let extracted_q = extract_qty_column(batch.column(layout.qty))?;
            let price_in = extracted_p.as_input();
            let qty_in = extracted_q.as_input();
            let fixed_p_scale = fixed_scale_for_type(schema.field(layout.price).data_type());
            let fixed_q_scale = fixed_scale_for_type(schema.field(layout.qty).data_type());

            let mut string_arrays: Vec<StrCol<'_>> = Vec::with_capacity(layout.strings.len());
            let mut all_constant = true;
            for &i in &layout.strings {
                let text = StrCol::from_array(batch.column(i))?;
                if all_constant && !text.is_constant() {
                    all_constant = false;
                }
                string_arrays.push(text);
            }

            let mut seeds = PartSeedInput::new();
            let mut p_hint = 0u8;
            let mut q_hint = 0u8;

            if all_constant {
                let key: Vec<String> = string_arrays
                    .iter()
                    .map(|t| t.value(0).to_string())
                    .collect();
                let state = self.books.entry(key.clone()).or_default();
                if let Some(seed) =
                    state.snapshot_seed(frame_key_at(0), fixed_p_scale, fixed_q_scale)?
                {
                    seeds.insert(key, seed);
                }
                for r in 0..rows {
                    let p18 = match price_in {
                        PriceInput::Float64(ps) => f64_price_to_18(ps[r], &mut p_hint)?,
                        PriceInput::Ticks { scale, values } => price_to_18(values[r], scale),
                    };
                    let q18 = match qty_in {
                        QtyInput::Float64(qs) => f64_qty_to_18(qs[r], &mut q_hint)?,
                        QtyInput::Ticks { scale, values } => qty_to_18(values[r], scale),
                    };
                    state.apply_row(frame_key_at(r), is_bid_at(r), p18, q18);
                }
                return Ok(seeds);
            }

            // Multi-book part: map rows to local book IDs, snapshot pre-part seeds,
            // then update all books in one linear pass.
            let mut local_map: HashMap<Vec<&str>, usize> = HashMap::new();
            let mut local_keys: Vec<Vec<String>> = Vec::new();
            let mut first_rows: Vec<usize> = Vec::new();
            let mut row_local_ids = Vec::with_capacity(rows);
            let mut scratch_key: Vec<&str> = Vec::with_capacity(string_arrays.len());
            for r in 0..rows {
                scratch_key.clear();
                for text in &string_arrays {
                    scratch_key.push(text.value(r));
                }
                let id = if let Some(&id) = local_map.get(&scratch_key) {
                    id
                } else {
                    let id = local_keys.len();
                    local_keys.push(scratch_key.iter().map(|&s| s.to_string()).collect());
                    first_rows.push(r);
                    local_map.insert(scratch_key.clone(), id);
                    id
                };
                row_local_ids.push(id);
            }

            let num_local = local_keys.len();
            let mut local_states: Vec<BookTrackerState> = Vec::with_capacity(num_local);
            let mut p_hints = vec![0u8; num_local];
            let mut q_hints = vec![0u8; num_local];
            for (b, key) in local_keys.iter().enumerate() {
                let state = self.books.remove(key).unwrap_or_default();
                if let Some(seed) = state.snapshot_seed(
                    frame_key_at(first_rows[b]),
                    fixed_p_scale,
                    fixed_q_scale,
                )? {
                    seeds.insert(key.clone(), seed);
                }
                local_states.push(state);
            }

            for (r, &b) in row_local_ids.iter().enumerate() {
                let p18 = match price_in {
                    PriceInput::Float64(ps) => f64_price_to_18(ps[r], &mut p_hints[b])?,
                    PriceInput::Ticks { scale, values } => price_to_18(values[r], scale),
                };
                let q18 = match qty_in {
                    QtyInput::Float64(qs) => f64_qty_to_18(qs[r], &mut q_hints[b])?,
                    QtyInput::Ticks { scale, values } => qty_to_18(values[r], scale),
                };
                local_states[b].apply_row(frame_key_at(r), is_bid_at(r), p18, q18);
            }

            for (key, state) in local_keys.into_iter().zip(local_states) {
                self.books.insert(key, state);
            }
            Ok(seeds)
        }
    }

    struct Batches<I> {
        source: I,
        pending: Option<RecordBatch>,
        schema: Option<SchemaRef>,
        tracker: Option<BookTracker>,
    }

    impl<I: Iterator<Item = Result<RecordBatch>>> Batches<I> {
        fn next_part(
            &mut self,
            options: Options,
        ) -> Result<Option<(RecordBatch, Option<PartSeedInput>)>> {
            let mut chunks = Vec::new();
            let mut left = options.rows;
            let mut accum_rows = 0usize;
            let mut accum_bytes = 0usize;
            let mut col_has_nulls: Vec<bool> = Vec::new();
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
                    batch.slice(0, left)
                } else {
                    batch.clone()
                };
                let chunk_rows = chunk.num_rows();
                let chunk_size = match part::check_size(&chunk, options.max_bytes) {
                    Ok(size) => size,
                    Err(Error::LimitExceeded(_)) if !chunks.is_empty() => {
                        self.pending = Some(batch);
                        break;
                    }
                    Err(err) => return Err(err),
                };
                if col_has_nulls.is_empty() {
                    col_has_nulls.resize(chunk.num_columns(), false);
                }
                let new_rows = accum_rows + chunk_rows;
                let mut prev_bm_total = 0usize;
                let mut chunk_bm_total = 0usize;
                let mut combined_bm_total = 0usize;
                let mut offset_dedup = 0usize;
                for (col, &prev_nulls) in chunk.columns().iter().zip(&col_has_nulls) {
                    let chunk_nulls = col.null_count() > 0;
                    if prev_nulls {
                        prev_bm_total += accum_rows.div_ceil(8);
                    }
                    if chunk_nulls {
                        chunk_bm_total += chunk_rows.div_ceil(8);
                    }
                    if prev_nulls || chunk_nulls {
                        combined_bm_total += new_rows.div_ceil(8);
                    }
                    if !chunks.is_empty() {
                        offset_dedup += match col.data_type() {
                            DataType::Utf8 | DataType::Binary => 4,
                            DataType::LargeUtf8 => 8,
                            _ => 0,
                        };
                    }
                }
                let accum_raw = accum_bytes - prev_bm_total;
                let chunk_raw = chunk_size - chunk_bm_total;
                let Some(new_total_bytes) = accum_raw
                    .checked_add(chunk_raw - offset_dedup)
                    .and_then(|v| v.checked_add(combined_bm_total))
                    .filter(|&total| total <= options.max_bytes)
                else {
                    if !chunks.is_empty() {
                        self.pending = Some(batch);
                        break;
                    }
                    return Err(Error::LimitExceeded("part exceeds logical byte limit"));
                };
                if batch.num_rows() > left {
                    self.pending = Some(batch.slice(left, batch.num_rows() - left));
                }
                for (col, has_nulls) in chunk.columns().iter().zip(&mut col_has_nulls) {
                    *has_nulls |= col.null_count() > 0;
                }
                accum_rows = new_rows;
                accum_bytes = new_total_bytes;
                left -= chunk_rows;
                chunks.push(chunk);
            }
            let batch = if chunks.len() <= 1 {
                chunks.pop()
            } else {
                let combined = concat_batches(chunks[0].schema_ref(), &chunks)?;
                let verified_bytes = part::check_size(&combined, options.max_bytes)?;
                debug_assert_eq!(verified_bytes, accum_bytes);
                Some(combined)
            };
            let Some(batch) = batch else {
                return Ok(None);
            };
            let seed_input = if let Some(tracker) = self.tracker.as_mut() {
                Some(tracker.process_part(&batch)?)
            } else {
                None
            };
            Ok(Some((batch, seed_input)))
        }
    }
}

#[cfg(feature = "arrow")]
pub use container::{
    BookSeedEntry, BookState, CONTAINER_FLAG_SEEDED, CONTAINER_MAGIC, CONTAINER_VERSION,
    FOOTER_MAGIC, FileInfo, Format, Options, PartBookSeed, PartFrames, PartMeta, SalvageReport,
};
