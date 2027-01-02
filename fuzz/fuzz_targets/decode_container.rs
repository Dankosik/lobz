#![no_main]

use libfuzzer_sys::fuzz_target;
use lobz::Options;
use std::io::{self, Cursor};

fuzz_target!(|data: &[u8]| {
    let opts = Options {
        workers: 1,
        rows: 65_536,
        max_bytes: 4 << 20,
        seed: false,
    };
    let _ = opts.inspect(Cursor::new(data));
    let _ = opts.verify(Cursor::new(data));
    let _ = opts.decode(Cursor::new(data), |_| Ok(()));
    let _ = opts.decode_range(Cursor::new(data), Some(0), Some(1_000_000), |_| Ok(()));
    let _ = opts.decode_filtered(
        Cursor::new(data),
        Some(0),
        Some(1_000_000),
        Some("BTCUSDT"),
        |_| Ok(()),
    );
    let _ = opts.decode_events_filtered(
        Cursor::new(data),
        Some(0),
        Some(1_000_000),
        Some("BTCUSDT"),
        |_| Ok(()),
    );
    let _ = opts.decode_events_with_bbo_filtered(
        Cursor::new(data),
        Some(0),
        Some(1_000_000),
        Some("BTCUSDT"),
        |_, _| Ok(()),
    );
    let _ = opts.decode_events_with_bbo_filtered(
        Cursor::new(data),
        Some(0),
        Some(1_000_000),
        None,
        |_, _| Ok(()),
    );
    let _ = opts.decode_seed_filtered(Cursor::new(data), Some(0), Some("BTCUSDT"));
    let _ = opts.decode_seed_filtered(Cursor::new(data), Some(0), None);
    let _ = opts.decode_meta_filtered(
        Cursor::new(data),
        Some(0),
        Some(1_000_000),
        Some("BTCUSDT"),
        |_| Ok(()),
    );
    let _ = opts.salvage(Cursor::new(data), io::sink());
});
