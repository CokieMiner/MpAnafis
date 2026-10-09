//! SSA geometry selection, cost model, workspace dimensions, and bounded TLS cache.

use super::{
    InverseTwist, MulDispatch, NegacyclicPlan, PointwiseMulPlan, PointwiseSquarePlan,
    ReconstructionBlocks, SsaPointwise, SsaRing,
};

mod cache;
mod cost;
mod geometry;
mod planner;

pub use cache::CostMemo;
pub use cost::{SsaOperation, SsaPlan};
pub use geometry::Geometry;
pub use planner::{FftPlan, MAX_COST_RECURSION_DEPTH, RingPeriods};

#[cfg(test)]
mod tests;
