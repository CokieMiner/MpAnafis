//! Balanced Toom-Cook 8 and adjacent unbalanced Toom-Cook 8.5 multiplication.
//!
//! - [`cook`]: the two drivers and the tier's split geometry constants.
//! - [`evaluate`] / [`couple`]: the fifteen-point tables and their pairing.
//! - [`interpolate`] / [`linear`]: the inverse system and its linear algebra.
//! - [`layout`]: scratch partition, destination placement, and endpoints.
//! - [`demand`]: workspace sizing for the fixed-width evaluation children.

use super::{
    AddMulKernel, LimbOutput, MulDispatch, MulShape, Recursive, SharedEval, TierCeiling, Widths,
};

mod cook;
mod couple;
mod demand;
mod evaluate;
mod interpolate;
mod layout;
mod linear;

pub use cook::{
    EVALUATION_GUARD_BITS, FULL_GUARD_PRODUCT_MIN_SPLIT_LIMBS, INTERPOLATION_GUARD_LIMBS,
    ProductPair, Toom8,
};
pub use couple::{MulEvaluationBuffers, SqrEvaluationBuffers};
pub use demand::ChildDemand;
pub use evaluate::{EvaluationDirection, EvaluationPoint, PointShift};
pub use interpolate::{CouplingContext, Values};
pub use layout::{BasePoints, Layout};
pub use linear::Linear;

#[cfg(test)]
mod tests;
