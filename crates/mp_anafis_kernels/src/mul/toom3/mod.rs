//! Toom-Cook 3-way multiplication and squaring tier.
//!
//! - [`cook`]: the driver, which splits, evaluates, recurses, and interpolates.
//! - [`evaluate`]: the five-point tables and operand evaluation helpers.

use super::{AddMulKernel, LimbOutput, MulDispatch, Recursive, SharedEval, TierCeiling};

mod cook;
mod evaluate;

pub use cook::Toom3;
pub use evaluate::{MiddleValues, Toom3Eval};

#[cfg(test)]
mod tests;
