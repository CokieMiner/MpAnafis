//! Balanced Toom-Cook 4-way multiplication and squaring.

use super::{AddMulKernel, LimbOutput, MulDispatch, Recursive, SharedEval, TierCeiling, Widths};

mod cook;
mod evaluate;
mod interpolate;
mod paired;

pub use cook::Toom4;
pub use evaluate::Eval;
pub use interpolate::MiddleValues;
pub use paired::{
    EvaluationBuffers, EvaluationKernels, MiddleProducts, OperandParts, PointDimensions,
};

#[cfg(test)]
mod tests;
