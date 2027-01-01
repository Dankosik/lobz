#![no_main]

use lobz::Options;
use libfuzzer_sys::fuzz_target;
use std::io::Cursor;

fuzz_target!(|data: &[u8]| {
    let opts = Options {
        workers: 1,
        rows: 65_536,
        max_bytes: 4 << 20,
    };
    let _ = opts.inspect(Cursor::new(data));
    let _ = opts.decode(Cursor::new(data), |_| Ok(()));
    let _ = opts.decode_range(Cursor::new(data), Some(0), Some(1_000_000), |_| Ok(()));
});
