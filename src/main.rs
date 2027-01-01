//! Command-line tool for packing, unpacking, slicing, inspecting, and verifying
//! LOBP/LOBZ order-book archives.

#![forbid(unsafe_code)]

use arrow_array::RecordBatch;
use arrow_ipc::{reader::FileReader, writer::FileWriter};
use clap::{Parser, Subcommand};
use lobz::{Error, Format, Options, Result};
use std::{
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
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
    },
    /// Print file metadata, schema, timestamp bounds, and part index in O(1).
    Info {
        /// Input LOBZ or LOBP file path.
        input: PathBuf,
        /// Maximum bytes permitted when inspecting the first part header.
        #[arg(long, default_value_t = Options::default().max_bytes)]
        max_bytes: usize,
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
        } => {
            let options = Options {
                workers,
                rows,
                max_bytes,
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
                let batches = FileReader::try_new(src, None)?.map(|b| Ok(b?));
                options.encode(batches, &mut dst, format)?;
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
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let tmp = NamedTempFile::new_in(dir)?;
            {
                let mut writer = FileWriter::try_new_buffered(tmp.as_file(), &info.schema)?;
                let write = |batch: RecordBatch| -> Result<()> {
                    writer.write(&batch)?;
                    Ok(())
                };
                if from_ts.is_some() || to_ts.is_some() {
                    options.decode_range(reader, from_ts, to_ts, write)?;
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
            println!("columns:");
            for field in info.schema.fields() {
                println!("  - {}: {:?}", field.name(), field.data_type());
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

#[allow(dead_code)]
fn _assert_error_is_send_sync() {
    fn assert_ss<T: Send + Sync>() {}
    assert_ss::<Error>();
}
