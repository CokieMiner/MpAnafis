//! Tier selection and kernel dispatch trait implementations on [`MpDispatch`].

#![expect(
    unsafe_code,
    reason = "Ordered nonempty operand widths prove positive lopsided splits and valid slice byte bounds bound 2*len"
)]

use core::num::NonZeroUsize;

use core_anafis::{Executor, Limb};
use mp_anafis_kernels::{
    ConvertDispatch, DivDispatch, GcdDispatch, Karatsuba, LimbOutput, Lopsided, ModularDispatch,
    MulDispatch, Schoolbook, TierCeiling, Toom3, Toom4, Toom6, Toom8, Toom32, Toom43, Widths,
};
#[cfg(not(target_pointer_width = "16"))]
use mp_anafis_kernels::{LimbSink, ScratchBuffer, Ssa, TransformChoice};

#[cfg(not(target_pointer_width = "16"))]
use super::NttBridge;
use super::{
    BURNIKEL_ZIEGLER_THRESHOLD, EXTENDED_HGCD_CROSSOVER_THRESHOLD, HGCD_CROSSOVER_THRESHOLD,
    KARATSUBA_THRESHOLD, LOPSIDED_TRANSFORM_BLOCK_RATIO, LOW_PRODUCT_FULL_THRESHOLD,
    LOW_PRODUCT_RECURSIVE_THRESHOLD, MONTGOMERY_POW_MOD_THRESHOLD, NEWTON_RAPHSON_THRESHOLD,
    RADIX_FORMAT_DECIMAL_RECURSIVE_THRESHOLD, RADIX_PARSE_DECIMAL_RECURSIVE_THRESHOLD,
    SQR_KARATSUBA_THRESHOLD, SQR_TOOM_COOK_4_THRESHOLD, SQR_TOOM_COOK_6_THRESHOLD,
    SQR_TOOM_COOK_85_THRESHOLD, SQR_TOOM_COOK_THRESHOLD, TOOM_COOK_4_THRESHOLD,
    TOOM_COOK_6_THRESHOLD, TOOM_COOK_85_THRESHOLD, TOOM_COOK_THRESHOLD,
};
#[cfg(not(target_pointer_width = "16"))]
use super::{
    MUL_MOD_BNM1_THRESHOLD, SQR_SSA_THRESHOLD, SSA_THRESHOLD, TRANSFORM_MAX_OPERAND_RATIO,
    TRANSFORM_MIN_SMALLER_LIMBS,
};

/// Zero-sized production dispatch policy parameterized by build-time thresholds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MpDispatch;

/// Selected multiplication tier for a concrete `(len_a, len_b, ceiling)` query.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MulPlan {
    Schoolbook,
    Lopsided,
    Karatsuba,
    Toom3,
    Toom32,
    Toom43,
    Toom4,
    Toom6,
    Toom8,
    #[cfg(not(target_pointer_width = "16"))]
    Ntt,
    #[cfg(not(target_pointer_width = "16"))]
    Ssa,
}

/// Selected squaring tier for a concrete `(len, ceiling)` query.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SquarePlan {
    Schoolbook,
    Karatsuba,
    Toom3,
    Toom4,
    Toom6,
    Toom8,
    #[cfg(not(target_pointer_width = "16"))]
    Ntt,
    #[cfg(not(target_pointer_width = "16"))]
    Ssa,
}

impl MpDispatch {
    /// Selects a multiplication tier respecting `ceiling`, crossovers, and shape bounds.
    #[inline]
    pub fn select_mul(len_a: usize, len_b: usize, ceiling: TierCeiling) -> MulPlan {
        let widths = Widths::new(len_a, len_b);
        if widths.smaller() < KARATSUBA_THRESHOLD {
            return MulPlan::Schoolbook;
        }
        if matches!(ceiling, TierCeiling::Karatsuba) {
            return MulPlan::Karatsuba;
        }

        #[cfg(not(target_pointer_width = "16"))]
        if ceiling == TierCeiling::Full {
            let ntt_threshold = NttBridge::mul_threshold();
            if ntt_threshold != 0 {
                if widths.smaller() >= ntt_threshold >> 1
                    && widths.smaller().saturating_add(widths.larger())
                        >= ntt_threshold.saturating_mul(2)
                {
                    if NttBridge::plan_admits(widths) {
                        return MulPlan::Ntt;
                    }
                    if transform_padding_is_affordable(widths)
                        && Ssa::admits_mul::<Self>(len_a, len_b)
                    {
                        return MulPlan::Ssa;
                    }
                }
            } else if transform_padding_is_affordable(widths)
                && crossover_admits(SSA_THRESHOLD, widths)
                && Ssa::admits_mul::<Self>(len_a, len_b)
            {
                return MulPlan::Ssa;
            }
        }

        if matches!(ceiling, TierCeiling::Toom6 | TierCeiling::Full)
            && crossover_admits(TOOM_COOK_THRESHOLD, widths)
            && widths.prefers_fractional_split()
        {
            if widths.toom32_suitable() {
                return MulPlan::Toom32;
            }
            if widths.toom43_suitable() {
                return MulPlan::Toom43;
            }
        }
        if matches!(ceiling, TierCeiling::Toom6 | TierCeiling::Full)
            && widths.prefers_blocked_product()
        {
            return MulPlan::Lopsided;
        }
        if ceiling == TierCeiling::Toom4 && widths.degenerate_child_split() {
            return MulPlan::Schoolbook;
        }
        if !crossover_admits(TOOM_COOK_THRESHOLD, widths) {
            return MulPlan::Karatsuba;
        }

        let selects_toom4 =
            crossover_admits(TOOM_COOK_4_THRESHOLD, widths) && widths.toom4_balanced();
        if ceiling == TierCeiling::Toom3 || !selects_toom4 {
            return if widths.smaller() >= TOOM_COOK_THRESHOLD.max(3) {
                MulPlan::Toom3
            } else {
                MulPlan::Karatsuba
            };
        }

        let selects_toom6 = crossover_admits(TOOM_COOK_6_THRESHOLD, widths)
            && (widths.toom6_balanced() || widths.toom6_half_suitable());
        if ceiling == TierCeiling::Toom4 || !selects_toom6 {
            return MulPlan::Toom4;
        }

        let selects_toom8 = crossover_admits(TOOM_COOK_85_THRESHOLD, widths)
            && (widths.toom8_balanced() || widths.toom8_half_suitable());
        if ceiling == TierCeiling::Toom6 || !selects_toom8 {
            return MulPlan::Toom6;
        }
        MulPlan::Toom8
    }

    /// Selects a squaring tier respecting `ceiling`, crossovers, and shape bounds.
    #[inline]
    pub fn select_sqr(len: usize, ceiling: TierCeiling) -> SquarePlan {
        if len < SQR_KARATSUBA_THRESHOLD {
            return SquarePlan::Schoolbook;
        }
        if matches!(ceiling, TierCeiling::Karatsuba) {
            return SquarePlan::Karatsuba;
        }
        let widths = Widths::new(len, len);

        #[cfg(not(target_pointer_width = "16"))]
        if ceiling == TierCeiling::Full {
            let ntt_threshold = NttBridge::sqr_threshold();
            if ntt_threshold != 0 {
                if len >= ntt_threshold {
                    if NttBridge::plan_admits(widths) {
                        return SquarePlan::Ntt;
                    }
                    if Ssa::admits_sqr::<Self>(len) {
                        return SquarePlan::Ssa;
                    }
                }
            } else if crossover_admits(SQR_SSA_THRESHOLD, widths) && Ssa::admits_sqr::<Self>(len) {
                return SquarePlan::Ssa;
            }
        }

        if len < SQR_TOOM_COOK_THRESHOLD {
            return SquarePlan::Karatsuba;
        }

        if ceiling == TierCeiling::Toom3 || !crossover_admits(SQR_TOOM_COOK_4_THRESHOLD, widths) {
            return SquarePlan::Toom3;
        }
        if ceiling == TierCeiling::Toom4 || !crossover_admits(SQR_TOOM_COOK_6_THRESHOLD, widths) {
            return SquarePlan::Toom4;
        }
        if ceiling == TierCeiling::Toom6
            || !crossover_admits(SQR_TOOM_COOK_85_THRESHOLD, widths)
            || !Widths::operand_has_eight_parts(len)
        {
            return SquarePlan::Toom6;
        }
        SquarePlan::Toom8
    }
}

impl MulDispatch for MpDispatch {
    const KARATSUBA_THRESHOLD: usize = KARATSUBA_THRESHOLD;
    const SQR_KARATSUBA_THRESHOLD: usize = SQR_KARATSUBA_THRESHOLD;
    const LOW_PRODUCT_RECURSIVE_THRESHOLD: usize = LOW_PRODUCT_RECURSIVE_THRESHOLD;
    const LOW_PRODUCT_FULL_THRESHOLD: usize = LOW_PRODUCT_FULL_THRESHOLD;
    const LOPSIDED_TRANSFORM_BLOCK_RATIO: usize = LOPSIDED_TRANSFORM_BLOCK_RATIO;
    #[cfg(not(target_pointer_width = "16"))]
    const MUL_MOD_BNM1_THRESHOLD: usize = MUL_MOD_BNM1_THRESHOLD;

    fn mul_with_executor<E: Executor>(
        dst: &mut [impl LimbOutput],
        a: &[Limb],
        b: &[Limb],
        scratch: &mut [Limb],
        ceiling: TierCeiling,
        executor: &E,
    ) {
        match Self::select_mul(a.len(), b.len(), ceiling) {
            MulPlan::Schoolbook => Schoolbook::mul(dst, a, b),
            MulPlan::Lopsided => {
                let (larger, smaller) = if a.len() >= b.len() { (a, b) } else { (b, a) };
                let Some(smaller_width) = NonZeroUsize::new(smaller.len()) else {
                    dst.fill(LimbOutput::from_limb(0));
                    return;
                };
                // SAFETY: ordering and `smaller_width` prove `larger.len() >= smaller.len() > 0`.
                let larger_width = unsafe { NonZeroUsize::new_unchecked(larger.len()) };
                let block_len = Lopsided::block_len::<Self>(larger_width, smaller_width);
                Lopsided::mul::<Self, E>(dst, larger, smaller, scratch, block_len, executor);
            }
            MulPlan::Karatsuba => Karatsuba::mul::<Self>(dst, a, b, scratch),
            MulPlan::Toom3 => Toom3::mul::<Self>(dst, a, b, scratch),
            MulPlan::Toom32 => Toom32::mul::<Self>(dst, a, b, scratch),
            MulPlan::Toom43 => Toom43::mul::<Self>(dst, a, b, scratch),
            MulPlan::Toom4 => Toom4::mul::<Self>(dst, a, b, scratch),
            MulPlan::Toom6 => Toom6::mul::<Self>(dst, a, b, scratch),
            MulPlan::Toom8 => Toom8::mul::<Self>(dst, a, b, scratch),
            #[cfg(not(target_pointer_width = "16"))]
            MulPlan::Ntt => {
                if !NttBridge::mul(dst, a, b, scratch) {
                    fallback_mul_from_ntt(dst, a, b, executor);
                }
            }
            #[cfg(not(target_pointer_width = "16"))]
            MulPlan::Ssa => {
                let computed = Ssa::try_mul_with_executor::<Self, E>(
                    dst,
                    a,
                    b,
                    TransformChoice::PLANNED,
                    scratch,
                    executor,
                );
                debug_assert!(computed, "validated SSA product plan and scratch must run");
            }
        }
    }

    fn mul_scratch_len(
        len_a: usize,
        len_b: usize,
        ceiling: TierCeiling,
        parallelism: usize,
    ) -> Option<usize> {
        Self::compute_mul_scratch_len(len_a, len_b, ceiling, parallelism)
    }

    fn sqr_with_executor<E: Executor>(
        dst: &mut [Limb],
        a: &[Limb],
        scratch: &mut [Limb],
        ceiling: TierCeiling,
        executor: &E,
    ) {
        #[cfg(target_pointer_width = "16")]
        let _ = executor;
        // SAFETY: a valid limb slice spans at most isize::MAX bytes with Limb >= 2 bytes,
        // so `2 * a.len() <= isize::MAX < usize::MAX` across all supported pointer widths.
        let square_len = unsafe { a.len().unchecked_mul(2) };
        if dst.len() > square_len {
            let (_, guard) = dst.split_at_mut(square_len);
            guard.fill(0);
        }
        match Self::select_sqr(a.len(), ceiling) {
            SquarePlan::Schoolbook => Schoolbook::sqr(dst, a),
            SquarePlan::Karatsuba => Karatsuba::sqr::<Self>(dst, a, scratch),
            SquarePlan::Toom3 => Toom3::sqr::<Self>(dst, a, scratch),
            SquarePlan::Toom4 => Toom4::sqr::<Self>(dst, a, scratch),
            SquarePlan::Toom6 => Toom6::sqr::<Self>(dst, a, scratch),
            SquarePlan::Toom8 => Toom8::sqr::<Self>(dst, a, scratch),
            #[cfg(not(target_pointer_width = "16"))]
            SquarePlan::Ntt => {
                if !NttBridge::sqr(dst, a, scratch) {
                    fallback_sqr_from_ntt(dst, a, executor);
                }
            }
            #[cfg(not(target_pointer_width = "16"))]
            SquarePlan::Ssa => {
                let computed = Ssa::try_sqr_with_executor::<Self, E>(
                    dst,
                    a,
                    TransformChoice::PLANNED,
                    scratch,
                    executor,
                );
                debug_assert!(computed, "validated SSA square plan and scratch must run");
            }
        }
    }

    fn sqr_scratch_len(len: usize, ceiling: TierCeiling, parallelism: usize) -> Option<usize> {
        Self::compute_sqr_scratch_len(len, ceiling, parallelism)
    }

    fn mulders_small_len<const FALLBACK_DIVISOR: usize>(len: usize) -> usize {
        Self::compute_mulders_small_len::<FALLBACK_DIVISOR>(len)
    }

    #[inline]
    fn mul_is_transform(len_a: usize, len_b: usize) -> bool {
        #[cfg(not(target_pointer_width = "16"))]
        {
            matches!(
                Self::select_mul(len_a, len_b, TierCeiling::Full),
                MulPlan::Ntt | MulPlan::Ssa
            )
        }
        #[cfg(target_pointer_width = "16")]
        {
            let _ = (len_a, len_b);
            false
        }
    }

    #[cfg(not(target_pointer_width = "16"))]
    #[inline]
    fn mul_uses_ssa(len_a: usize, len_b: usize) -> bool {
        Self::select_mul(len_a, len_b, TierCeiling::Full) == MulPlan::Ssa
    }

    #[inline]
    fn mul_reaches_widest_tier(len_a: usize, len_b: usize) -> bool {
        #[cfg(not(target_pointer_width = "16"))]
        {
            matches!(
                Self::select_mul(len_a, len_b, TierCeiling::Full),
                MulPlan::Toom8 | MulPlan::Ntt | MulPlan::Ssa
            )
        }
        #[cfg(target_pointer_width = "16")]
        {
            Self::select_mul(len_a, len_b, TierCeiling::Full) == MulPlan::Toom8
        }
    }

    #[inline]
    fn sqr_is_transform(len: usize) -> bool {
        #[cfg(not(target_pointer_width = "16"))]
        {
            matches!(
                Self::select_sqr(len, TierCeiling::Full),
                SquarePlan::Ntt | SquarePlan::Ssa
            )
        }
        #[cfg(target_pointer_width = "16")]
        {
            let _ = len;
            false
        }
    }

    #[cfg(not(target_pointer_width = "16"))]
    fn structural_product_work(len_a: usize, len_b: usize) -> usize {
        Self::compute_structural_product_work(len_a, len_b)
    }

    #[cfg(not(target_pointer_width = "16"))]
    fn structural_square_work(len: usize) -> usize {
        Self::compute_structural_square_work(len)
    }
}

impl DivDispatch for MpDispatch {
    const BURNIKEL_ZIEGLER_THRESHOLD: usize = BURNIKEL_ZIEGLER_THRESHOLD;
    const NEWTON_RAPHSON_THRESHOLD: usize = NEWTON_RAPHSON_THRESHOLD;
}

impl GcdDispatch for MpDispatch {
    const HGCD_CROSSOVER_THRESHOLD: usize = HGCD_CROSSOVER_THRESHOLD;
    const EXTENDED_HGCD_CROSSOVER_THRESHOLD: usize = EXTENDED_HGCD_CROSSOVER_THRESHOLD;
}

impl ModularDispatch for MpDispatch {
    const MONTGOMERY_POW_MOD_THRESHOLD: usize = MONTGOMERY_POW_MOD_THRESHOLD;
}

impl ConvertDispatch for MpDispatch {
    const RADIX_FORMAT_DECIMAL_RECURSIVE_THRESHOLD: usize =
        RADIX_FORMAT_DECIMAL_RECURSIVE_THRESHOLD;
    const RADIX_PARSE_DECIMAL_RECURSIVE_THRESHOLD: usize = RADIX_PARSE_DECIMAL_RECURSIVE_THRESHOLD;
}

/// Whether a configured width crossover admits `widths` (`0` disables the tier).
#[inline]
const fn crossover_admits(threshold: usize, widths: Widths) -> bool {
    threshold != 0 && widths.larger() >= threshold
}

/// Whether single-transform padding stays within configured operand aspect bounds.
#[cfg(not(target_pointer_width = "16"))]
#[inline]
const fn transform_padding_is_affordable(widths: Widths) -> bool {
    widths.smaller() >= TRANSFORM_MIN_SMALLER_LIMBS
        && widths.smaller() >= widths.larger().div_ceil(TRANSFORM_MAX_OPERAND_RATIO)
}

/// Panic-free fallback if an admitted NTT plan is unexpectedly rejected at runtime.
#[cfg(not(target_pointer_width = "16"))]
#[cold]
#[inline(never)]
fn fallback_mul_from_ntt<E: Executor>(
    dst: &mut [impl LimbOutput],
    a: &[Limb],
    b: &[Limb],
    executor: &E,
) {
    if let Some(needed) = Ssa::mul_scratch_len_for_parallelism::<MpDispatch>(
        a.len(),
        b.len(),
        executor.budget().get(),
    ) {
        let mut temp = ScratchBuffer::acquire(needed);
        let work = temp.prepare_zeroed(needed);
        if Ssa::try_mul_with_executor::<MpDispatch, E>(
            dst,
            a,
            b,
            TransformChoice::PLANNED,
            work,
            executor,
        ) {
            return;
        }
    }
    Schoolbook::mul(dst, a, b);
}

/// Panic-free fallback if an admitted NTT square plan is unexpectedly rejected at runtime.
#[cfg(not(target_pointer_width = "16"))]
#[cold]
#[inline(never)]
fn fallback_sqr_from_ntt<E: Executor>(dst: &mut [Limb], a: &[Limb], executor: &E) {
    if let Some(needed) =
        Ssa::sqr_scratch_len_for_parallelism::<MpDispatch>(a.len(), executor.budget().get())
    {
        let mut temp = ScratchBuffer::acquire(needed);
        let work = temp.prepare_zeroed(needed);
        if Ssa::try_sqr_with_executor::<MpDispatch, E>(
            dst,
            a,
            TransformChoice::PLANNED,
            work,
            executor,
        ) {
            return;
        }
    }
    Schoolbook::sqr(dst, a);
}
