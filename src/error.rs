//! Structured error types for lobz encoding, decoding, and container inspection.

use std::{fmt, io};

/// Convenience result alias returned by all fallible lobz operations.
pub type Result<T> = std::result::Result<T, Error>;

/// Errors returned by lobz encoding, decoding, and inspection APIs.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// Caller-supplied configuration or limits are invalid.
    InvalidOptions(&'static str),
    /// Input data violates a lobz precondition (empty table, nulls, unsupported
    /// float values such as NaN/-0.0, excessive price span, or non-constant labels).
    InvalidInput(String),
    /// Arrow table schema does not match any supported L2 column layout.
    UnsupportedSchema(String),
    /// Compressed bytes are malformed, truncated, failed CRC32 verification,
    /// or have an unsupported format version.
    CorruptData(String),
    /// Input or decoded part exceeds the configured row or byte budget.
    LimitExceeded(&'static str),
    /// Underlying I/O error while reading or writing a stream.
    Io(io::Error),
}

impl Error {
    pub(crate) fn invalid_input(msg: impl Into<String>) -> Self {
        Self::InvalidInput(msg.into())
    }

    #[cfg(feature = "arrow")]
    pub(crate) fn unsupported_schema(msg: impl Into<String>) -> Self {
        Self::UnsupportedSchema(msg.into())
    }

    pub(crate) fn corrupt(msg: impl Into<String>) -> Self {
        Self::CorruptData(msg.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidOptions(msg) => write!(f, "invalid lobz options: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid lobz input: {msg}"),
            Self::UnsupportedSchema(msg) => write!(f, "unsupported lobz schema: {msg}"),
            Self::CorruptData(msg) => write!(f, "corrupt lobz data: {msg}"),
            Self::LimitExceeded(msg) => write!(f, "lobz limit exceeded: {msg}"),
            Self::Io(_) => f.write_str("lobz I/O error"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::InvalidOptions(_)
            | Self::InvalidInput(_)
            | Self::UnsupportedSchema(_)
            | Self::CorruptData(_)
            | Self::LimitExceeded(_) => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<pco::errors::PcoError> for Error {
    fn from(err: pco::errors::PcoError) -> Self {
        Self::CorruptData(format!("Pcodec error: {err}"))
    }
}

#[cfg(feature = "arrow")]
impl From<arrow_schema::ArrowError> for Error {
    fn from(err: arrow_schema::ArrowError) -> Self {
        Self::CorruptData(format!("Arrow error: {err}"))
    }
}
