//! Fermat coefficient ring `Z/(2^n + 1)` arithmetic and cyclic power-of-two shifts.

use super::SsaCarry;

mod arith;
mod scale;
mod shift;
mod shift_from;

pub use arith::{Residue, SsaRing};

#[cfg(test)]
mod tests;
