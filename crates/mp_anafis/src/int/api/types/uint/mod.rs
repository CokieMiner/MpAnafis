//! Inherent `MpUint` API implementations by category.

use super::{
    BoundedPrecision, DebugVerbose, InternalMpUint, MpUint, Precision, PrecisionContext,
    RadixParseError,
};

mod bitwise;
mod capacity;
mod constructors;
mod convert;
mod math;
mod properties;
mod shift;
mod theory;
