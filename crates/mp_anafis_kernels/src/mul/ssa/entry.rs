//! SSA product and square boundaries, strategy selection, and workspace sizing.
//!
//! Capability and scratch sizing use declared widths. CRT computes residues
//! modulo `B^n + 1` and `B^n - 1` before exact reconstruction. The direct
//! strategy uses one full-width Fermat ring under its worker-budget policy.
//!
//! Tuning entry points can force either strategy and request transforms below
//! the planner's crossover through [`TransformChoice`].
//!
#![expect(
    unsafe_code,
    reason = "Validated operand and arena widths bound complete staging writes and operand-bound plan execution"
)]

use core_anafis::{Budgeted, Executor, LIMB_BITS, Limb};

use crate::scratch::ScratchBuffer;

use super::{
    CostMemo, FftPlan, LimbOutput, MulDispatch, MulScratch, SsaCrt, SsaMultiplicationPlan,
    SsaOperation, SsaPlan, SsaSquaringPlan,
};

/// Minimum worker budget required before switching to direct full-width Fermat rings.
const DIRECT_FERMAT_PARALLEL_MIN_WORKERS: usize = 8;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum SsaProductStrategyChoice {
    #[default]
    Planned,
    CrtTwoModuli,
    DirectFermat,
}

/// Namespace for recursive Schönhage-Strassen multiplication.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct Ssa;

/// How a top-level SSA product or square picks its transform geometry.
///
/// Production uses [`Self::PLANNED`]. Tuning and tests can force the same
/// transform kernels below their crossover or select a specific product strategy.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TransformChoice {
    /// Transform even where the ring is narrow enough for the basecase.
    force: bool,
    strategy: SsaProductStrategyChoice,
}

impl TransformChoice {
    /// Let the planner decide both the geometry and whether to transform at all.
    pub const PLANNED: Self = Self {
        force: false,
        strategy: SsaProductStrategyChoice::Planned,
    };

    /// Force the transform while leaving its geometry to the planner.
    pub const FORCED: Self = Self {
        force: true,
        strategy: SsaProductStrategyChoice::Planned,
    };

    /// Force the two-modulus CRT product strategy for paired tuning.
    pub const FORCED_CRT: Self = Self {
        force: true,
        strategy: SsaProductStrategyChoice::CrtTwoModuli,
    };

    /// Force the single full-width Fermat product strategy for paired tuning.
    pub const FORCED_DIRECT_FERMAT: Self = Self {
        force: true,
        strategy: SsaProductStrategyChoice::DirectFermat,
    };

    /// Whether the selected geometry must use a transform below the normal
    /// transform crossover.
    #[must_use]
    pub const fn forces_transform(self) -> bool {
        self.force
    }

    /// Compares direct squares against the complete square CRT objective.
    #[must_use]
    pub fn use_direct_square<D: MulDispatch>(self, half_width: usize) -> bool {
        match self.strategy {
            SsaProductStrategyChoice::Planned => {
                SsaPlan::direct_fermat_is_cheaper::<D>(half_width, SsaOperation::Square)
            }
            SsaProductStrategyChoice::CrtTwoModuli => false,
            SsaProductStrategyChoice::DirectFermat => true,
        }
    }

    /// Resolve the product strategy once the planner has found the CRT
    /// half-width and the executor-specific crossover.
    ///
    /// The measured direct-Fermat policy covers power-of-two half-widths.
    /// Irregular widths also admit whole-bit twists by widening their inner
    /// ring; their relative cost requires comparing the resulting geometries.
    #[must_use]
    pub const fn use_direct_fermat(self, half_width: usize, threshold: Option<usize>) -> bool {
        match self.strategy {
            SsaProductStrategyChoice::Planned => match threshold {
                Some(minimum) => half_width >= minimum && half_width.is_power_of_two(),
                None => false,
            },
            SsaProductStrategyChoice::CrtTwoModuli => false,
            SsaProductStrategyChoice::DirectFermat => true,
        }
    }
}

impl Ssa {
    /// Structural cost estimate for one complete exact SSA product.
    #[must_use]
    pub fn product_work<D: MulDispatch>(len_a: usize, len_b: usize) -> Option<usize> {
        let half_width =
            SsaPlan::best_crt_half_width_for_operands::<D>(len_a, len_b, SsaOperation::Multiply)?;
        Some(
            SsaPlan::crt_work_for_width::<D>(
                half_width,
                SsaOperation::Multiply,
                &mut CostMemo::new(),
            )
            .saturating_add(len_a)
            .saturating_add(len_b),
        )
    }

    /// Structural cost estimate for one complete exact SSA square.
    #[must_use]
    pub fn square_work<D: MulDispatch>(len: usize) -> Option<usize> {
        let required = len.checked_mul(LIMB_BITS)?.checked_mul(2)?;
        let width = SsaPlan::best_crt_half_width::<D>(required, SsaOperation::Square)?;
        Some(
            SsaPlan::crt_work_for_width::<D>(width, SsaOperation::Square, &mut CostMemo::new())
                .saturating_add(len),
        )
    }

    /// Computes a transform product modulo `B^w - 1`, with `w >= minimum`.
    ///
    /// Returns `false` without changing `dst` when an operand exceeds `minimum`
    /// limbs, the cyclic-product crossover rejects it, or no shorter representable
    /// Mersenne geometry exists. On success `dst` holds the complete residue;
    /// zero may be represented by all-zero or all-`Limb::MAX` limbs.
    pub fn try_mul_mod_bnm1<
        D: MulDispatch,
        const FORCED: bool,
        const RESERVE_FULL_PRODUCT: bool,
    >(
        a: &[Limb],
        b: &[Limb],
        minimum: usize,
        dst: &mut ScratchBuffer,
        scratch: &mut MulScratch,
    ) -> bool {
        if (!FORCED && (D::MUL_MOD_BNM1_THRESHOLD == 0 || minimum < D::MUL_MOD_BNM1_THRESHOLD))
            || a.len() > minimum
            || b.len() > minimum
        {
            return false;
        }
        let Some(required_bits) = minimum.checked_mul(LIMB_BITS) else {
            return false;
        };
        let Some(width) = SsaPlan::best_crt_half_width::<D>(required_bits, SsaOperation::Multiply)
            .and_then(|half| half.checked_mul(2))
        else {
            return false;
        };
        // SAFETY: materialized limb slices have at least two bytes per limb, so
        // their summed limb counts fit usize on every supported target.
        let full_len = unsafe { a.len().unchecked_add(b.len()) };
        if width >= full_len {
            return false;
        }
        Budgeted::resolve(|executor| {
            let parallelism = executor.budget().get();
            let Some(work) =
                SsaCrt::mul_mod_bnm1_scratch_len_for_parallelism::<D>(width, parallelism)
            else {
                return false;
            };
            let Some(total) = width
                .checked_mul(2)
                .and_then(|staging| staging.checked_add(work))
            else {
                return false;
            };
            let arena = scratch.prepare(total);
            // SAFETY: arena.len() >= total = 2 * width + work, and a.len(), b.len() <= minimum <= width.
            let (left, right, inner) = unsafe {
                let (left, after_left) = arena.split_at_mut_unchecked(width);
                let (right, inner) = after_left.split_at_mut_unchecked(width);
                left.get_unchecked_mut(..a.len()).copy_from_slice(a);
                left.get_unchecked_mut(a.len()..).fill(0);
                right.get_unchecked_mut(..b.len()).copy_from_slice(b);
                right.get_unchecked_mut(b.len()..).fill(0);
                (left, right, inner)
            };
            let output_capacity = if RESERVE_FULL_PRODUCT {
                full_len
            } else {
                width
            };
            dst.reset_with_capacity(output_capacity);
            // SAFETY: reset_with_capacity reserves width writable elements;
            // mul_mod_bnm1 initializes all width limbs before set_len commits them.
            unsafe {
                let output = dst.spare_capacity_mut().get_unchecked_mut(..width);
                SsaCrt::mul_mod_bnm1::<D, _>(output, left, right, inner, executor);
                dst.set_len(width);
            }
            true
        })
    }

    /// Resolves the direct-Fermat crossover for one executor width.
    ///
    /// Returns `None` below the minimum worker count or when disabled (`0`).
    #[must_use]
    pub const fn direct_fermat_threshold<D: MulDispatch>(parallelism: usize) -> Option<usize> {
        if parallelism < DIRECT_FERMAT_PARALLEL_MIN_WORKERS
            || D::SSA_DIRECT_FERMAT_PARALLEL_THRESHOLD == 0
        {
            None
        } else {
            Some(D::SSA_DIRECT_FERMAT_PARALLEL_THRESHOLD)
        }
    }

    /// Multiplies two limb slices with recursive Fermat-ring FFT multiplication.
    ///
    /// Returns `false` when these widths have no representable CRT half-width,
    /// workspace sizing overflows, or `dst`/`scratch` are undersized.
    pub fn try_mul_with_executor<D: MulDispatch, E: Executor>(
        dst: &mut [impl LimbOutput],
        a_limbs: &[Limb],
        b_limbs: &[Limb],
        choice: TransformChoice,
        scratch: &mut [Limb],
        executor: &E,
    ) -> bool {
        let Some(plan) =
            SsaMultiplicationPlan::try_new::<D>(a_limbs, b_limbs, choice, executor.budget())
        else {
            return false;
        };
        if dst.len() < plan.result_len() || scratch.len() < plan.scratch_len() {
            return false;
        }
        // SAFETY: this boundary validates destination, scratch, and executor
        // width against the exact operand-bound plan.
        unsafe {
            plan.run_with_scratch::<D, _>(dst, scratch, executor);
        }
        true
    }

    /// Whether [`Self::try_mul_with_executor`] can compute a product of these operand widths.
    #[must_use]
    pub fn admits_mul<D: MulDispatch>(len_a: usize, len_b: usize) -> bool {
        let Some(product_width) = len_a.checked_add(len_b) else {
            return false;
        };
        admits_product_width::<D>(product_width)
    }

    /// The squaring counterpart of [`Self::admits_mul`].
    #[must_use]
    pub fn admits_sqr<D: MulDispatch>(len: usize) -> bool {
        let Some(product_width) = len.checked_mul(2) else {
            return false;
        };
        admits_product_width::<D>(product_width)
    }

    /// Scratch required by [`Self::try_mul_with_executor`] for an executor
    /// advertising `parallelism` scheduling lanes, or `None` on overflow.
    #[must_use]
    pub fn mul_scratch_len_for_parallelism<D: MulDispatch>(
        len_a: usize,
        len_b: usize,
        parallelism: usize,
    ) -> Option<usize> {
        let half_width =
            SsaPlan::best_crt_half_width_for_operands::<D>(len_a, len_b, SsaOperation::Multiply)?;
        let ring_bits = half_width.checked_mul(LIMB_BITS)?;
        if TransformChoice::PLANNED
            .use_direct_fermat(half_width, Self::direct_fermat_threshold::<D>(parallelism))
        {
            let direct_bits = ring_bits.checked_mul(2)?;
            return FftPlan::new::<D>(direct_bits)?.transform_mul_scratch::<D>(parallelism);
        }
        let ring_plan = FftPlan::new::<D>(ring_bits)?;
        let transformed = ring_plan.transform_mul_scratch::<D>(parallelism)?;
        let ring_scratch = if ring_bits <= D::SSA_BASE_MODULUS_BITS {
            transformed.max(ring_plan.required_mul_scratch::<D>()?)
        } else {
            transformed
        };
        let coefficient_len = half_width.checked_add(1)?;
        let fermat_input_len =
            if len_a <= half_width && len_b <= half_width && ring_bits > D::SSA_BASE_MODULUS_BITS {
                0
            } else {
                coefficient_len
            };
        let mersenne_input_len = [len_a, len_b].into_iter().try_fold(0_usize, |total, len| {
            total.checked_add(if len == half_width { 0 } else { half_width })
        })?;
        let crt_scratch = if parallelism > 1 {
            SsaCrt::layout_len_concurrent::<D>(
                half_width,
                ring_scratch,
                parallelism,
                fermat_input_len,
                mersenne_input_len,
            )?
        } else {
            SsaCrt::layout_len::<D>(
                half_width,
                ring_scratch,
                parallelism,
                fermat_input_len,
                mersenne_input_len,
            )?
        };
        let result_len = len_a.checked_add(len_b)?;
        let fallback = if result_len < coefficient_len {
            coefficient_len
        } else {
            0
        };
        crt_scratch.checked_add(fallback)
    }

    /// Scratch required by [`Self::try_sqr_with_executor`] for an executor
    /// advertising `parallelism` scheduling lanes, or `None` on overflow.
    #[must_use]
    pub fn sqr_scratch_len_for_parallelism<D: MulDispatch>(
        len: usize,
        parallelism: usize,
    ) -> Option<usize> {
        let required_bits = len.checked_mul(2)?.checked_mul(LIMB_BITS)?;
        let half_width = SsaPlan::best_crt_half_width::<D>(required_bits, SsaOperation::Square)?;
        let ring_bits = half_width.checked_mul(LIMB_BITS)?;
        if TransformChoice::PLANNED.use_direct_square::<D>(half_width) {
            let direct_bits = ring_bits.checked_mul(2)?;
            return FftPlan::new_for_square::<D>(direct_bits)?
                .transform_sqr_scratch::<D>(parallelism);
        }
        let ring_plan = FftPlan::new_for_square::<D>(ring_bits)?;
        let transformed = ring_plan.transform_sqr_scratch::<D>(parallelism)?;
        let ring_scratch = if ring_bits <= D::SSA_BASE_MODULUS_BITS {
            transformed.max(ring_plan.required_sqr_scratch::<D>()?)
        } else {
            transformed
        };
        let coefficient_len = half_width.checked_add(1)?;
        let fermat_input_len = if ring_bits > D::SSA_BASE_MODULUS_BITS {
            0
        } else {
            coefficient_len
        };
        let result_len = len.checked_mul(2)?;
        let fallback = if result_len < coefficient_len {
            coefficient_len
        } else {
            0
        };
        SsaCrt::sqr_layout_len::<D>(
            half_width,
            ring_scratch,
            parallelism,
            fermat_input_len,
            if len == half_width { 0 } else { half_width },
        )?
        .checked_add(fallback)
    }

    /// Squares a limb slice with recursive Fermat-ring FFT squaring.
    pub fn try_sqr_with_executor<D: MulDispatch, E: Executor>(
        dst: &mut [Limb],
        a_limbs: &[Limb],
        choice: TransformChoice,
        scratch: &mut [Limb],
        executor: &E,
    ) -> bool {
        if a_limbs.is_empty() {
            dst.fill(0);
            return true;
        }
        let Some(plan) = SsaSquaringPlan::try_new::<D>(a_limbs, choice, executor.budget().get())
        else {
            return false;
        };
        if dst.len() < plan.result_len() || scratch.len() < plan.scratch_len() {
            return false;
        }
        // SAFETY: the boundary validates destination and caller-owned scratch
        // before entering the infallible prepared executor.
        unsafe {
            plan.run_with_scratch::<D, _>(dst, scratch, executor);
        }
        true
    }
}

/// Whether a product this many limbs wide has a representable CRT half-width.
fn admits_product_width<D: MulDispatch>(product_width: usize) -> bool {
    let Some(required_bits) = product_width.checked_mul(LIMB_BITS) else {
        return false;
    };
    let Some(half_width) = SsaPlan::crt_half_width::<D>(required_bits) else {
        return false;
    };
    half_width.checked_mul(LIMB_BITS).is_some()
}
