# Contributing to lobz

Contributions, bug reports, benchmarks on additional venues/asset classes, and
fuzzing findings are welcome.

## Development setup

`lobz` targets Rust Edition 2024 (`rust-version = "1.101"`).

```sh
# Run the full test suite (core + Arrow + CLI + doctests)
cargo test --all-features
cargo test --no-default-features
cargo test --doc

# Lint and formatting checks
cargo fmt --check
CARGO_BUILD_WARNINGS=deny cargo clippy --all-targets --all-features
CARGO_BUILD_WARNINGS=deny cargo clippy --all-targets --no-default-features
```

## Guidelines

- **Zero `unsafe` code:** The crate enforces `#![forbid(unsafe_code)]`.
- **Fail closed on untrusted input:** Every decoder path must bound memory
  allocations from caller-supplied limits before allocating and must return
  `Err(Error::CorruptData(_))` or `Err(Error::LimitExceeded(_))` rather than
  panicking on malformed bytes.
- **Wire format discipline:** Any change to the binary wire format must update
  `SPEC.md`, increment the corresponding version byte when breaking, and update
  or preserve the conformance vectors in `tests/fixtures/`.
- **Licensing:** Contributions are dual-licensed under `MIT OR Apache-2.0`,
  matching the rest of the repository.
