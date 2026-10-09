//! Number-theoretic operations for [`InternalMpUint`].

use super::{INLINE_LIMBS, InternalMpUint, MpDispatch, ODD_COMPOSITE, Primality, Roots};

mod factorial;
mod totient;
mod trial;

pub use trial::{PRIMALITY_PREFIX, PRIME_COUNT, TRIAL_BOUND, Totient};

#[cfg(test)]
mod tests;
