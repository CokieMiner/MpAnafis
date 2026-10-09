//! Transform prefix kernels, strided matrix decomposition, and fused products.

use super::{
    CoefficientView, FftPlan, PointwiseMulPlan, PointwiseSquarePlan, SsaCoefficients, SsaPointwise,
    SsaRing, SsaTransform, TransformContext, TruncatedTransform,
};

mod columns;
mod fused;
mod fused_square;
mod inverse_prefix;
mod matrix;
mod roundtrip;
mod staging;
mod truncated;

use fused::WorkerBudget;
use matrix::CountingExecutor;
