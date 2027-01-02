//! Command-line tool for packing, unpacking, slicing, inspecting, and verifying
//! LOBP/LOBZ order-book archives.

#![forbid(unsafe_code)]

use arrow_array::{BooleanArray, Float64Array, Int64Array, RecordBatch, UInt32Array};
use arrow_ipc::{reader::FileReader, writer::FileWriter};
use arrow_schema::{DataType, Field, Schema};
use clap::{Parser, Subcommand};
use lobz::{EncodeMode, Error, Format, Options, PartFrames, Result};
use std::{
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    sync::Arc,
};
use tempfile::NamedTempFile;

/// Lossless codec and seekable archive tool for Level-2 (L2) order-book Arrow IPC tables.
#[derive(Parser)]
#[command(name = "lobz", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Compress an Arrow IPC file into a LOBZ (or standalone lobz) archive.
    Pack {
        /// Input Arrow IPC file path.
        input: PathBuf,
        /// Output LOBZ/LOBP path (must not already exist).
        output: PathBuf,
        /// Concurrent parts encoded in parallel.
        #[arg(long, default_value_t = Options::default().workers)]
        workers: usize,
        /// Target rows per part.
        #[arg(long, default_value_t = Options::default().rows)]
        rows: usize,
        /// Maximum logical column bytes and encoded bytes per part.
        #[arg(long, default_value_t = Options::default().max_bytes)]
        max_bytes: usize,
        /// Write a single standalone LOBP part instead of a LOBZ container.
        #[arg(long)]
        single: bool,
        /// Use fast single-pass encoding (higher write throughput, wire-compatible v1 output).
        #[arg(long)]
        fast: bool,
        /// Embed starting resting book seeds into each LOBZ part for O(1) mid-file BBO seeking.
        #[arg(long)]
        seed: bool,
    },
    /// Restore a LOBZ or LOBP archive (or an inclusive timestamp range) to Arrow IPC.
    Unpack {
        /// Input LOBZ or LOBP file path.
        input: PathBuf,
        /// Output Arrow IPC path (must not already exist).
        output: PathBuf,
        /// Concurrent parts decoded in parallel.
        #[arg(long, default_value_t = Options::default().workers)]
        workers: usize,
        /// Maximum rows permitted per part.
        #[arg(long, default_value_t = Options::default().rows)]
        rows: usize,
        /// Maximum logical column bytes and encoded bytes per part.
        #[arg(long, default_value_t = Options::default().max_bytes)]
        max_bytes: usize,
        /// Inclusive lower bound on the primary timestamp column (integer source units).
        #[arg(long, allow_hyphen_values = true)]
        from_ts: Option<i64>,
        /// Inclusive upper bound on the primary timestamp column (integer source units).
        #[arg(long, allow_hyphen_values = true)]
        to_ts: Option<i64>,
        /// Filter rows to a single symbol (requires a `symbol` column; uses LOBX symbol index in O(1)).
        #[arg(long)]
        symbol: Option<String>,
    },
    /// Print file metadata, schema, timestamp bounds, and part index in O(1).
    Info {
        /// Input LOBZ or LOBP file path.
        input: PathBuf,
        /// Maximum bytes permitted when inspecting the first part header.
        #[arg(long, default_value_t = Options::default().max_bytes)]
        max_bytes: usize,
    },
    /// Decode frame metadata (timestamps, counters, snapshots, side counts) without decoding rANS payloads.
    Meta {
        /// Input LOBZ or LOBP file path.
        input: PathBuf,
        /// Optional output Arrow IPC path for per-frame metadata (must not already exist).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Concurrent parts decoded in parallel.
        #[arg(long, default_value_t = Options::default().workers)]
        workers: usize,
        /// Maximum rows permitted per part.
        #[arg(long, default_value_t = Options::default().rows)]
        rows: usize,
        /// Maximum encoded bytes permitted per part.
        #[arg(long, default_value_t = Options::default().max_bytes)]
        max_bytes: usize,
        /// Inclusive lower bound on the primary timestamp column (integer source units).
        #[arg(long, allow_hyphen_values = true)]
        from_ts: Option<i64>,
        /// Inclusive upper bound on the primary timestamp column (integer source units).
        #[arg(long, allow_hyphen_values = true)]
        to_ts: Option<i64>,
        /// Filter frames to a single symbol (requires a `symbol` column; uses LOBX symbol index in O(1)).
        #[arg(long)]
        symbol: Option<String>,
    },
    /// Verify container CRC32, footer index, per-part CRC32, and full lossless decoding.
    Verify {
        /// Input LOBZ or LOBP file path.
        input: PathBuf,
        /// Concurrent parts verified in parallel.
        #[arg(long, default_value_t = Options::default().workers)]
        workers: usize,
        /// Maximum rows permitted per part.
        #[arg(long, default_value_t = Options::default().rows)]
        rows: usize,
        /// Maximum logical column bytes and encoded bytes per part.
        #[arg(long, default_value_t = Options::default().max_bytes)]
        max_bytes: usize,
    },
    /// Crash-safe prefix recovery for truncated or partially corrupted LOBZ containers.
    Salvage {
        /// Input LOBZ file path.
        input: PathBuf,
        /// Output recovered LOBZ path (must not already exist).
        output: PathBuf,
        /// Concurrent parts verified in parallel.
        #[arg(long, default_value_t = Options::default().workers)]
        workers: usize,
        /// Maximum rows permitted per part.
        #[arg(long, default_value_t = Options::default().rows)]
        rows: usize,
        /// Maximum logical column bytes and encoded bytes per part.
        #[arg(long, default_value_t = Options::default().max_bytes)]
        max_bytes: usize,
    },
    /// Print the O(1)-sought embedded resting book seed for the first matching part.
    Seed {
        /// Input LOBZ or LOBP file path.
        input: PathBuf,
        /// Inclusive lower bound on the primary timestamp column (integer source units).
        #[arg(long, allow_hyphen_values = true)]
        from_ts: Option<i64>,
        /// Filter seed entries to a single symbol (requires a `symbol` column).
        #[arg(long)]
        symbol: Option<String>,
        /// Maximum rows permitted per part.
        #[arg(long, default_value_t = Options::default().rows)]
        rows: usize,
        /// Maximum encoded bytes permitted per part.
        #[arg(long, default_value_t = Options::default().max_bytes)]
        max_bytes: usize,
    },
    /// Replay L2 updates with live top-of-book BBO (using embedded seeds when present).
    Bbo {
        /// Input LOBZ or LOBP file path.
        input: PathBuf,
        /// Optional output Arrow IPC path for per-event BBO table (must not already exist).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Inclusive lower bound on the primary timestamp column (integer source units).
        #[arg(long, allow_hyphen_values = true)]
        from_ts: Option<i64>,
        /// Inclusive upper bound on the primary timestamp column (integer source units).
        #[arg(long, allow_hyphen_values = true)]
        to_ts: Option<i64>,
        /// Filter to a single symbol (required for multi-book archives).
        #[arg(long)]
        symbol: Option<String>,
        /// Concurrent parts decoded in parallel.
        #[arg(long, default_value_t = Options::default().workers)]
        workers: usize,
        /// Maximum rows permitted per part.
        #[arg(long, default_value_t = Options::default().rows)]
        rows: usize,
        /// Maximum encoded bytes permitted per part.
        #[arg(long, default_value_t = Options::default().max_bytes)]
        max_bytes: usize,
    },
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Pack {
            input,
            output,
            workers,
            rows,
            max_bytes,
            single,
            fast,
            seed,
        } => {
            let options = Options {
                workers,
                rows,
                max_bytes,
                seed,
            };
            let src = File::open(&input)?;
            let dir = output
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let tmp = NamedTempFile::new_in(dir)?;
            {
                let mut dst = BufWriter::new(tmp.as_file());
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
                let batches = FileReader::try_new(src, None)?.map(|b| Ok(b?));
                options.encode_with_mode(batches, &mut dst, format, mode)?;
                dst.flush()?;
            }
            tmp.persist_noclobber(&output).map_err(|e| e.error)?;
        }
        Command::Unpack {
            input,
            output,
            workers,
            rows,
            max_bytes,
            from_ts,
            to_ts,
            symbol,
        } => {
            let options = Options {
                workers,
                rows,
                max_bytes,
                ..Options::default()
            };
            let src = File::open(&input)?;
            let mut reader = BufReader::new(src);
            let info = options.inspect(&mut reader)?;
            let dir = output
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let tmp = NamedTempFile::new_in(dir)?;
            {
                let mut writer = FileWriter::try_new_buffered(tmp.as_file(), &info.schema)?;
                let write = |batch: RecordBatch| -> Result<()> {
                    writer.write(&batch)?;
                    Ok(())
                };
                if from_ts.is_some() || to_ts.is_some() || symbol.is_some() {
                    options.decode_filtered(reader, from_ts, to_ts, symbol.as_deref(), write)?;
                } else {
                    options.decode(reader, write)?;
                }
                writer.finish()?;
            }
            tmp.persist_noclobber(&output).map_err(|e| e.error)?;
        }
        Command::Info { input, max_bytes } => {
            let options = Options {
                max_bytes,
                ..Options::default()
            };
            let info = options.inspect(BufReader::new(File::open(&input)?))?;
            let fmt_name = match info.format {
                Format::Single => "LOBP",
                Format::Blocked => "LOBZ",
            };
            println!("format:     {fmt_name} v{}", info.version);
            println!("bytes:      {}", info.total_bytes);
            println!("rows:       {}", info.total_rows);
            println!(
                "bytes/row:  {:.3}",
                info.total_bytes as f64 / info.total_rows as f64
            );
            println!("parts:      {}", info.parts.len());
            println!("seeded:     {}", if info.seeded { "yes" } else { "no" });
            println!("ts_range:   {}..={}", info.min_ts, info.max_ts);
            if !info.symbols.is_empty() {
                if info.symbols.len() <= 8 {
                    println!(
                        "symbols:    {} ({})",
                        info.symbols.len(),
                        info.symbols.join(", ")
                    );
                } else {
                    println!(
                        "symbols:    {} ({}, ...)",
                        info.symbols.len(),
                        info.symbols[..8].join(", ")
                    );
                }
            }
            println!("columns:");
            for field in info.schema.fields() {
                println!("  - {}: {:?}", field.name(), field.data_type());
            }
        }
        Command::Meta {
            input,
            output,
            workers,
            rows,
            max_bytes,
            from_ts,
            to_ts,
            symbol,
        } => {
            let options = Options {
                workers,
                rows,
                max_bytes,
                ..Options::default()
            };
            let reader = BufReader::new(File::open(&input)?);
            if let Some(output) = output {
                let schema = Arc::new(Schema::new(vec![
                    Field::new("ts", DataType::Int64, false),
                    Field::new("cts", DataType::Int64, false),
                    Field::new("u", DataType::Int64, false),
                    Field::new("seq", DataType::Int64, false),
                    Field::new("is_snapshot", DataType::Boolean, false),
                    Field::new("bids", DataType::UInt32, false),
                    Field::new("asks", DataType::UInt32, false),
                ]));
                let dir = output
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new("."));
                let tmp = NamedTempFile::new_in(dir)?;
                {
                    let mut writer = FileWriter::try_new_buffered(tmp.as_file(), &schema)?;
                    let mut write_part = |part: PartFrames| -> Result<()> {
                        let n = part.frames.len();
                        let mut ts = Vec::with_capacity(n);
                        let mut cts = Vec::with_capacity(n);
                        let mut u = Vec::with_capacity(n);
                        let mut seq = Vec::with_capacity(n);
                        let mut snap = Vec::with_capacity(n);
                        let mut bids = Vec::with_capacity(n);
                        let mut asks = Vec::with_capacity(n);
                        for f in part.frames {
                            ts.push(f.ts as i64);
                            cts.push(f.cts as i64);
                            u.push(f.u as i64);
                            seq.push(f.seq as i64);
                            snap.push(f.snap != 0);
                            bids.push(f.bids);
                            asks.push(f.asks);
                        }
                        let batch = RecordBatch::try_new(
                            schema.clone(),
                            vec![
                                Arc::new(Int64Array::from(ts)),
                                Arc::new(Int64Array::from(cts)),
                                Arc::new(Int64Array::from(u)),
                                Arc::new(Int64Array::from(seq)),
                                Arc::new(BooleanArray::from(snap)),
                                Arc::new(UInt32Array::from(bids)),
                                Arc::new(UInt32Array::from(asks)),
                            ],
                        )?;
                        writer.write(&batch)?;
                        Ok(())
                    };
                    if from_ts.is_some() || to_ts.is_some() || symbol.is_some() {
                        options.decode_meta_filtered(
                            reader,
                            from_ts,
                            to_ts,
                            symbol.as_deref(),
                            &mut write_part,
                        )?;
                    } else {
                        options.decode_meta(reader, &mut write_part)?;
                    }
                    writer.finish()?;
                }
                tmp.persist_noclobber(&output).map_err(|e| e.error)?;
            } else {
                let mut parts = 0usize;
                let mut frames = 0u64;
                let mut snapshots = 0u64;
                let mut total_rows = 0u64;
                let mut bids = 0u64;
                let mut asks = 0u64;
                let mut min_ts = i64::MAX;
                let mut max_ts = i64::MIN;
                let mut min_cts = i64::MAX;
                let mut max_cts = i64::MIN;
                let mut tally = |part: PartFrames| -> Result<()> {
                    parts += 1;
                    frames += part.frames.len() as u64;
                    for f in &part.frames {
                        if f.snap != 0 {
                            snapshots += 1;
                        }
                        let b = u64::from(f.bids);
                        let a = u64::from(f.asks);
                        bids += b;
                        asks += a;
                        total_rows += b + a;
                        min_ts = min_ts.min(f.ts as i64);
                        max_ts = max_ts.max(f.ts as i64);
                        min_cts = min_cts.min(f.cts as i64);
                        max_cts = max_cts.max(f.cts as i64);
                    }
                    Ok(())
                };
                if from_ts.is_some() || to_ts.is_some() || symbol.is_some() {
                    options.decode_meta_filtered(
                        reader,
                        from_ts,
                        to_ts,
                        symbol.as_deref(),
                        &mut tally,
                    )?;
                } else {
                    options.decode_meta(reader, &mut tally)?;
                }
                println!("parts:      {parts}");
                println!("frames:     {frames}");
                println!("snapshots:  {snapshots}");
                println!("rows:       {total_rows}");
                println!("bids:       {bids}");
                println!("asks:       {asks}");
                if frames == 0 {
                    println!("ts_range:   none");
                    println!("cts_range:  none");
                } else {
                    println!("ts_range:   {min_ts}..={max_ts}");
                    println!("cts_range:  {min_cts}..={max_cts}");
                }
            }
        }
        Command::Verify {
            input,
            workers,
            rows,
            max_bytes,
        } => {
            let options = Options {
                workers,
                rows,
                max_bytes,
                ..Options::default()
            };
            let info = options.verify(BufReader::new(File::open(&input)?))?;
            println!(
                "OK: {} rows across {} part(s), {} bytes (ts {}..={})",
                info.total_rows,
                info.parts.len(),
                info.total_bytes,
                info.min_ts,
                info.max_ts
            );
        }
        Command::Salvage {
            input,
            output,
            workers,
            rows,
            max_bytes,
        } => {
            let options = Options {
                workers,
                rows,
                max_bytes,
                ..Options::default()
            };
            let reader = BufReader::new(File::open(&input)?);
            let dir = output
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let tmp = NamedTempFile::new_in(dir)?;
            let report = {
                let mut dst = BufWriter::new(tmp.as_file());
                let report = options.salvage(reader, &mut dst)?;
                dst.flush()?;
                report
            };
            tmp.persist_noclobber(&output).map_err(|e| e.error)?;
            println!("recovered_parts: {}", report.recovered_parts);
            println!("recovered_rows:  {}", report.recovered_rows);
            println!("input_bytes:     {}", report.input_bytes);
            println!("output_bytes:    {}", report.output_bytes);
            println!("stopped_at:      {}", report.stopped_at_offset);
            println!("discarded_bytes: {}", report.discarded_bytes);
            println!(
                "was_intact:      {}",
                if report.was_intact { "yes" } else { "no" }
            );
        }
        Command::Seed {
            input,
            from_ts,
            symbol,
            rows,
            max_bytes,
        } => {
            let options = Options {
                rows,
                max_bytes,
                ..Options::default()
            };
            let reader = BufReader::new(File::open(&input)?);
            match options.decode_seed_filtered(reader, from_ts, symbol.as_deref())? {
                None => {
                    println!("seed:       none");
                }
                Some(part_seed) => {
                    println!("part_offset: {}", part_seed.part.offset);
                    println!("part_rows:   {}", part_seed.part.rows);
                    println!(
                        "ts_range:    {}..={}",
                        part_seed.part.min_ts, part_seed.part.max_ts
                    );
                    println!("books:       {}", part_seed.seeds.len());
                    for entry in &part_seed.seeds {
                        let label = if let Some(ref sym) = entry.symbol {
                            sym.clone()
                        } else if !entry.book_key.is_empty() {
                            entry.book_key.join("/")
                        } else {
                            "(default)".to_string()
                        };
                        let bbo = entry.seed.best_bbo();
                        let best_bid = bbo
                            .best_bid_f64(entry.seed.p_scale)
                            .map_or_else(|| "none".to_string(), |v| format!("{v}"));
                        let best_ask = bbo
                            .best_ask_f64(entry.seed.p_scale)
                            .map_or_else(|| "none".to_string(), |v| format!("{v}"));
                        println!(
                            "  - {label}: bids={}, asks={}, best_bid={best_bid}, best_ask={best_ask}, continues_snapshot={}",
                            entry.seed.bids.len(),
                            entry.seed.asks.len(),
                            entry.seed.continues_snapshot
                        );
                    }
                }
            }
        }
        Command::Bbo {
            input,
            output,
            from_ts,
            to_ts,
            symbol,
            workers,
            rows,
            max_bytes,
        } => {
            let options = Options {
                workers,
                rows,
                max_bytes,
                ..Options::default()
            };
            let reader = BufReader::new(File::open(&input)?);
            if let Some(output) = output {
                const CHUNK_ROWS: usize = 65_536;
                let schema = Arc::new(Schema::new(vec![
                    Field::new("ts", DataType::Int64, false),
                    Field::new("is_bid", DataType::Boolean, false),
                    Field::new("price", DataType::Float64, false),
                    Field::new("qty", DataType::Float64, false),
                    Field::new("best_bid", DataType::Float64, true),
                    Field::new("best_bid_qty", DataType::Float64, true),
                    Field::new("best_ask", DataType::Float64, true),
                    Field::new("best_ask_qty", DataType::Float64, true),
                ]));
                let dir = output
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new("."));
                let tmp = NamedTempFile::new_in(dir)?;
                {
                    let mut writer = FileWriter::try_new_buffered(tmp.as_file(), &schema)?;
                    let mut ts = Vec::with_capacity(CHUNK_ROWS);
                    let mut is_bid = Vec::with_capacity(CHUNK_ROWS);
                    let mut price = Vec::with_capacity(CHUNK_ROWS);
                    let mut qty = Vec::with_capacity(CHUNK_ROWS);
                    let mut best_bid: Vec<Option<f64>> = Vec::with_capacity(CHUNK_ROWS);
                    let mut best_bid_qty: Vec<Option<f64>> = Vec::with_capacity(CHUNK_ROWS);
                    let mut best_ask: Vec<Option<f64>> = Vec::with_capacity(CHUNK_ROWS);
                    let mut best_ask_qty: Vec<Option<f64>> = Vec::with_capacity(CHUNK_ROWS);

                    let flush_chunk = |writer: &mut FileWriter<BufWriter<&File>>,
                                       ts: &mut Vec<i64>,
                                       is_bid: &mut Vec<bool>,
                                       price: &mut Vec<f64>,
                                       qty: &mut Vec<f64>,
                                       best_bid: &mut Vec<Option<f64>>,
                                       best_bid_qty: &mut Vec<Option<f64>>,
                                       best_ask: &mut Vec<Option<f64>>,
                                       best_ask_qty: &mut Vec<Option<f64>>|
                     -> Result<()> {
                        if ts.is_empty() {
                            return Ok(());
                        }
                        let batch = RecordBatch::try_new(
                            schema.clone(),
                            vec![
                                Arc::new(Int64Array::from(std::mem::take(ts))),
                                Arc::new(BooleanArray::from(std::mem::take(is_bid))),
                                Arc::new(Float64Array::from(std::mem::take(price))),
                                Arc::new(Float64Array::from(std::mem::take(qty))),
                                Arc::new(Float64Array::from(std::mem::take(best_bid))),
                                Arc::new(Float64Array::from(std::mem::take(best_bid_qty))),
                                Arc::new(Float64Array::from(std::mem::take(best_ask))),
                                Arc::new(Float64Array::from(std::mem::take(best_ask_qty))),
                            ],
                        )?;
                        writer.write(&batch)?;
                        Ok(())
                    };

                    options.decode_events_with_book_filtered(
                        reader,
                        from_ts,
                        to_ts,
                        symbol.as_deref(),
                        |ev, book| {
                            ts.push(ev.ts);
                            is_bid.push(ev.is_bid);
                            price.push(ev.price_f64());
                            qty.push(ev.qty_f64());
                            let (bb, bbq) = match book.best_bid() {
                                Some((p, q)) => (Some(p), Some(q)),
                                None => (None, None),
                            };
                            let (ba, baq) = match book.best_ask() {
                                Some((p, q)) => (Some(p), Some(q)),
                                None => (None, None),
                            };
                            best_bid.push(bb);
                            best_bid_qty.push(bbq);
                            best_ask.push(ba);
                            best_ask_qty.push(baq);
                            if ts.len() >= CHUNK_ROWS {
                                flush_chunk(
                                    &mut writer,
                                    &mut ts,
                                    &mut is_bid,
                                    &mut price,
                                    &mut qty,
                                    &mut best_bid,
                                    &mut best_bid_qty,
                                    &mut best_ask,
                                    &mut best_ask_qty,
                                )?;
                            }
                            Ok(())
                        },
                    )?;
                    flush_chunk(
                        &mut writer,
                        &mut ts,
                        &mut is_bid,
                        &mut price,
                        &mut qty,
                        &mut best_bid,
                        &mut best_bid_qty,
                        &mut best_ask,
                        &mut best_ask_qty,
                    )?;
                    writer.finish()?;
                }
                tmp.persist_noclobber(&output).map_err(|e| e.error)?;
            } else {
                let mut events = 0u64;
                let mut min_ts = i64::MAX;
                let mut max_ts = i64::MIN;
                let mut last_bid: Option<(f64, f64)> = None;
                let mut last_ask: Option<(f64, f64)> = None;
                let mut final_bids = 0usize;
                let mut final_asks = 0usize;
                options.decode_events_with_book_filtered(
                    reader,
                    from_ts,
                    to_ts,
                    symbol.as_deref(),
                    |ev, book| {
                        events += 1;
                        min_ts = min_ts.min(ev.ts);
                        max_ts = max_ts.max(ev.ts);
                        last_bid = book.best_bid();
                        last_ask = book.best_ask();
                        final_bids = book.bids_len();
                        final_asks = book.asks_len();
                        Ok(())
                    },
                )?;
                println!("events:     {events}");
                if events == 0 {
                    println!("ts_range:   none");
                } else {
                    println!("ts_range:   {min_ts}..={max_ts}");
                }
                match last_bid {
                    Some((p, q)) => println!("best_bid:   {p} (qty {q})"),
                    None => println!("best_bid:   none"),
                }
                match last_ask {
                    Some((p, q)) => println!("best_ask:   {p} (qty {q})"),
                    None => println!("best_ask:   none"),
                }
                println!("depth:      {final_bids} bids / {final_asks} asks");
            }
        }
    }
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        let mut src = std::error::Error::source(&err);
        while let Some(cause) = src {
            eprintln!("  caused by: {cause}");
            src = cause.source();
        }
        std::process::exit(1);
    }
}

const _: () = {
    const fn assert_ss<T: Send + Sync>() {}
    assert_ss::<Error>();
};
