//! Ring-bound `Copy` pointwise strategies and parallel leaf budgeting.

#![expect(
    unsafe_code,
    reason = "Positive aligned rings reserve nonzero coefficient workspaces and floor-power leaf counts"
)]

use core::num::NonZeroUsize;

use super::{FftPlan, MulDispatch, NegacyclicPlan, SsaRing, SsaTransform, TierCeiling};

/// Ring-bound `Copy` strategy accepted by pointwise multiplication drivers.
#[derive(Clone, Copy, Debug)]
pub struct PointwiseMulPlan {
    pub bits: usize,
    pub strategy: PointwiseMulStrategy,
    pub scratch_len: NonZeroUsize,
}

/// Mutually exclusive coefficient multiplication strategies.
#[derive(Clone, Copy, Debug)]
pub enum PointwiseMulStrategy {
    Basecase,
    Negacyclic(NegacyclicPlan),
    Transform(FftPlan),
}

/// Ring-bound `Copy` strategy accepted by pointwise squaring drivers.
#[derive(Clone, Copy, Debug)]
pub struct PointwiseSquarePlan {
    pub bits: usize,
    pub strategy: PointwiseSquareStrategy,
    pub scratch_len: NonZeroUsize,
}

/// Mutually exclusive coefficient squaring strategies.
#[derive(Clone, Copy, Debug)]
pub enum PointwiseSquareStrategy {
    Basecase,
    Transform(FftPlan),
}

impl PointwiseMulPlan {
    /// Selects and sizes the multiplication strategy for a limb-aligned Fermat ring,
    /// returning `None` if workspace sizing overflows `usize`.
    pub fn try_new<D: MulDispatch>(bits: usize) -> Option<Self> {
        let (strategy, workspace_len) = if bits > D::SSA_BASE_MODULUS_BITS {
            let plan = FftPlan::new::<D>(bits)?;
            let scratch = plan.transform_mul_scratch::<D>(1)?;
            (PointwiseMulStrategy::Transform(plan), scratch)
        } else {
            let limbs = SsaRing::mod_limbs(bits);
            if let Some(plan) = NegacyclicPlan::select_factor::<D>(limbs)
                .and_then(|factor| NegacyclicPlan::for_factor::<D>(limbs, factor))
            {
                let scratch = SsaRing::coeff_limbs(bits)
                    .get()
                    .checked_add(plan.scratch_len)?;
                (PointwiseMulStrategy::Negacyclic(plan), scratch)
            } else {
                let tower = D::mul_scratch_len(limbs, limbs, TierCeiling::Full, 1)?;
                let scratch = limbs.checked_mul(2)?.checked_add(tower)?;
                (PointwiseMulStrategy::Basecase, scratch)
            }
        };
        let scratch_len = NonZeroUsize::new(workspace_len)?;
        Some(Self {
            bits,
            strategy,
            scratch_len,
        })
    }
}

impl PointwiseSquarePlan {
    /// Selects and sizes the squaring strategy for a limb-aligned Fermat ring,
    /// returning `None` if workspace sizing overflows `usize`.
    pub fn try_new<D: MulDispatch>(bits: usize) -> Option<Self> {
        let (strategy, workspace_len) = if bits > D::SSA_BASE_MODULUS_BITS {
            let plan = FftPlan::new_for_square::<D>(bits)?;
            let scratch = plan.transform_sqr_scratch::<D>(1)?;
            (PointwiseSquareStrategy::Transform(plan), scratch)
        } else {
            let limbs = SsaRing::mod_limbs(bits);
            let tower = D::sqr_scratch_len(limbs, TierCeiling::Full, 1)?;
            let scratch = limbs.checked_mul(2)?.checked_add(tower)?;
            (PointwiseSquareStrategy::Basecase, scratch)
        };
        let scratch_len = NonZeroUsize::new(workspace_len)?;
        Some(Self {
            bits,
            strategy,
            scratch_len,
        })
    }
}

/// Resolves the active power-of-two leaf count (`>= 1`) for pointwise execution.
///
/// Returns `1` when sequential execution is cheaper or required; otherwise
/// clamps `leaf_budget` to the largest power of two not exceeding `transform_len`.
pub fn resolve_pointwise_leaves<const ADMITTED_DENSE_LEAF: bool>(
    transform_len: usize,
    leaf_budget: NonZeroUsize,
    unit_cost: usize,
    workers: usize,
) -> usize {
    if leaf_budget.get() <= 1
        || (!ADMITTED_DENSE_LEAF
            && (transform_len < 2
                || !SsaTransform::has_parallel_work(transform_len, unit_cost, workers)))
    {
        return 1;
    }
    let active_leaves = if ADMITTED_DENSE_LEAF {
        transform_len
    } else {
        // SAFETY: transform_len >= 2 bounds the floor-power exponent strictly
        // below usize::BITS, so its power of two is representable.
        unsafe {
            let log = usize::BITS
                .unchecked_sub(1)
                .unchecked_sub(transform_len.leading_zeros());
            1_usize.unchecked_shl(log)
        }
    };
    leaf_budget.get().min(active_leaves)
}
