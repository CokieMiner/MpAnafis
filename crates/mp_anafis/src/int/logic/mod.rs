//! Signed and unsigned arithmetic with ambient precision resolution.

#[cfg(any(feature = "std", target_has_atomic = "ptr"))]
use super::BoundedPrecision;
use super::{AmbientPrecision, INLINE_LIMBS};

mod precision;
mod signed;
mod unsigned;

pub use precision::InternalPrecisionContext;
pub use signed::InternalMpInt;
pub use unsigned::{InternalMpUint, RadixParseError, UintRepr};
