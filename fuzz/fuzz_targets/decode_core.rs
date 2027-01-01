#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // Must never panic or exceed the configured row budget on arbitrary bytes.
    let _ = lobz::core::decode_book(data, 65_536);
});
