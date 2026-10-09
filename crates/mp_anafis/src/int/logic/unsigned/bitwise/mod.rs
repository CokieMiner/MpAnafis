//! Finite-width bitwise operations, bit access, scans, and shifts.

use super::{INLINE_LIMBS, InternalMpUint, UintRepr};

mod access;
mod binary;
mod scan;
mod shift;

#[cfg(test)]
mod tests;
