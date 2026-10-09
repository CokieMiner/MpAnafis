//! Unsigned integer implementation: storage representation, arithmetic, bitwise logic, and memory primitives.

use super::INLINE_LIMBS;

mod bitwise;
mod cmp;
mod convert;
mod math;
mod memory;
mod properties;
mod storage;

pub use convert::RadixParseError;
pub use math::MpDispatch;
pub use storage::{InternalMpUint, UintRepr};

#[cfg(test)]
mod tests;
