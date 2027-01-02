//! Command-line tool for packing, unpacking, slicing, inspecting, and verifying
//! LOBP/LOBZ order-book archives.

#![forbid(unsafe_code)]

use arrow_array::{BooleanArray, Int64Array, RecordBatch, UInt32Array};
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
        } => {
            let options = Options {
                workers,
                rows,
                max_bytes,
            };
            let src = File::open(&input)?;
            let dir = output
                .parent()
                .filter(|p| !p.is_empty())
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
            };
            let src = File::open(&input)?;
            let mut reader = BufReader::new(src);
            let info = options.inspect(&mut reader)?;
            let dir = output
                .parent()
                .filter(|p| !p.is_empty())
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
