//! Zero-sized radix conversion dispatch contract and status outcome.
//!
//! Empirical decimal formatting and parsing recursion crossovers live outside
//! `mp_anafis_kernels` and are supplied through a zero-sized implementation of
//! [`ConvertDispatch`].

use crate::modular::ModularDispatch;

/// Namespace for slice-based radix formatting and parsing kernels (`2..=36`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Convert;

/// Outcome of parsing a caller-validated significant ASCII digit slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RadixParseStatus {
    /// All digits were valid and the normalized magnitude was written to the sink.
    Parsed,
    /// Input contained a byte that is not a valid ASCII digit for the radix.
    InvalidDigit,
    /// The parsed bit width overflowed `usize` on the target pointer width.
    BitWidthOverflow,
}

/// Zero-sized dispatch policy supplied by callers for radix formatting and
/// parsing recursion crossovers.
pub trait ConvertDispatch: ModularDispatch {
    /// Limb width at or above which base-10 formatting uses recursive Barrett
    /// divide-and-conquer rather than schoolbook chunk division.
    const RADIX_FORMAT_DECIMAL_RECURSIVE_THRESHOLD: usize;

    /// Chunk count at or above which base-10 parsing uses divide-and-conquer
    /// reconstruction rather than schoolbook chunk accumulation.
    const RADIX_PARSE_DECIMAL_RECURSIVE_THRESHOLD: usize;

    /// Limb width at or above which small non-power-of-two radices (`3..=9`)
    /// switch to recursive formatting.
    const RADIX_FORMAT_SMALL_RECURSIVE_THRESHOLD: usize = 5;

    /// Limb width at or above which large non-power-of-two radices (`11..=36`)
    /// switch to recursive formatting.
    const RADIX_FORMAT_LARGE_RECURSIVE_THRESHOLD: usize = 7;

    /// Chunk count at or above which small non-power-of-two radices (`3..=9`)
    /// switch to recursive parsing.
    const RADIX_PARSE_SMALL_RECURSIVE_THRESHOLD: usize = 320;

    /// Chunk count at or above which large non-power-of-two radices (`11..=36`)
    /// switch to recursive parsing.
    const RADIX_PARSE_LARGE_RECURSIVE_THRESHOLD: usize = 384;

    /// Base-case chunk count for recursive radix parsing leaves (`>= 1`).
    const RADIX_PARSE_LEAF_CHUNKS: usize = 32;
}
