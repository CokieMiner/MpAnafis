//! Multi-precision integer subsystem facade and structural module registry.

mod api;
mod logic;
mod types;

pub use api::{
    AmbientPrecision, BoundedPrecision, DebugVerbose, MpInt, MpUint, Precision, PrecisionContext,
};
pub use logic::{InternalMpInt, InternalMpUint, InternalPrecisionContext, RadixParseError};
pub use types::INLINE_LIMBS;

#[cfg(test)]
mod tests;
