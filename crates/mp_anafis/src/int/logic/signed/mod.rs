//! Sign-magnitude arithmetic and two's-complement operations.

use super::{INLINE_LIMBS, InternalMpUint, UintRepr};

mod arithmetic;
mod assignment;
mod bitwise;
mod cmp;
mod division;
mod mpint;
mod theory;
mod wrapping;

pub use mpint::InternalMpInt;
