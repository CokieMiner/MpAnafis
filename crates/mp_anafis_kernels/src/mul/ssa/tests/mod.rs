//! Products, transforms, ring arithmetic, and workspace contracts for SSA.

use core::{
    num::NonZeroUsize,
    sync::atomic::{AtomicUsize, Ordering},
};

use alloc::{vec, vec::Vec};

use core_anafis::{Executor, LIMB_BITS, Limb, Sequential};
use proptest::prelude::*;

use crate::{
    add::Addition,
    mul::{MulDispatch, MulScratch, Schoolbook, tests::TestMulDispatch},
    scratch::ScratchBuffer,
};

use super::{
    DenseWorkspace, FftPlan, LimbOutput, NegacyclicPlan, PointwiseMulPlan, PointwiseSquarePlan,
    ReconstructionBlocks, Ssa, SsaCarry, SsaCoefficients, SsaCrt, SsaMultiplicationPlan,
    SsaOperation, SsaPlan, SsaPointwise, SsaRing, SsaSquaringPlan, SsaTransform, TransformChoice,
    product, ring, transform,
};

mod boundaries;
mod coefficients;
mod convolution;
mod direct;
mod executors;
mod fermat;
mod mersenne;
mod nested;
mod oracle;
mod parallel_policy;
mod products;
mod reconstruction;
mod scratch;
mod strategies;
mod truncated_products;
mod two_by_one;

pub use executors::{CountingExecutor, OneSlotCountingExecutor};
pub use strategies::{operands, transform_operands};
