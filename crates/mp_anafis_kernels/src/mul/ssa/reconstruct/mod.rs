//! Operand-to-coefficient splitting and coefficient-to-product reconstruction.

use super::{LimbOutput, RingPeriods, SharedEval, SsaCarry, SsaRing, SsaTransform};

mod accumulate;
mod blocks;
mod limbs;
mod split;

pub use accumulate::InverseTwist;
pub use blocks::ReconstructionBlocks;
pub use split::SsaCoefficients;

#[cfg(test)]
mod tests;
