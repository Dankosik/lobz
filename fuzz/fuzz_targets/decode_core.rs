#![no_main]

use libfuzzer_sys::fuzz_target;
use lobz::core::{
    MAX_SEED_LEVELS, Scratch, decode_book, decode_book_seed, decode_events_with_bbo,
    decode_events_with_seed, decode_meta, decode_ticks,
};

fuzz_target!(|data: &[u8]| {
    // Must never panic or exceed configured row/seed budgets on arbitrary bytes.
    const MAX_ROWS: usize = 65_536;
    let mut scratch = Scratch::default();
    let _ = decode_book(data, MAX_ROWS);
    let _ = decode_ticks(data, MAX_ROWS);
    let _ = decode_events_with_bbo(data, MAX_ROWS, &mut scratch, |_, _| Ok(()));
    let _ = decode_events_with_seed(data, MAX_ROWS, &mut scratch, |_| Ok(()), |_, _| Ok(()));
    let _ = decode_book_seed(data, MAX_ROWS, MAX_SEED_LEVELS);
    let _ = decode_meta(data, MAX_ROWS);
});
