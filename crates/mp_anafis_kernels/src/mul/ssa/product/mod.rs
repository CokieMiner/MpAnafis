//! Pointwise multiplication, squaring, and basecase product reduction for SSA.

use super::{
    DenseWorkspace, FftPlan, LimbOutput, MulDispatch, NegacyclicPlan, Residue, SsaCarry, SsaPlan,
    SsaRing, SsaTransform, TierCeiling,
};

mod basecase;
mod mul;
mod pair;
mod plan;
mod square;

use plan::resolve_pointwise_leaves;

pub use basecase::SsaPointwise;
pub use plan::{
    PointwiseMulPlan, PointwiseMulStrategy, PointwiseSquarePlan, PointwiseSquareStrategy,
};

#[cfg(test)]
mod tests;
