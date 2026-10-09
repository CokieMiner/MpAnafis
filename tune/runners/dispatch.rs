//! Zero-sized dispatch policy connecting compiled `OUT_DIR/thresholds.rs`
//! crossovers to `mp_anafis_kernels` and `ntt_anafis` inside `mp_tune`.

#![expect(
    unsafe_code,
    reason = "Validated nonempty operand widths bound lopsided splits and double-width square spans"
)]

use core::{num::NonZeroUsize, ptr::eq};

use core_anafis::{Executor, Limb};
use mp_anafis_kernels::{
    ConvertDispatch, DivDispatch, GcdDispatch, Karatsuba, LimbOutput, Lopsided, ModularDispatch,
    MulDispatch, MulScratch, Schoolbook, TierCeiling, Toom3, Toom4, Toom6, Toom8, Toom32, Toom43,
    Widths,
};
#[cfg(not(target_pointer_width = "16"))]
use mp_anafis_kernels::{
    Ssa, TOOM8_BALANCED_PARTS, TOOM8_HALF_LARGE_PARTS, TOOM8_HALF_SMALL_PARTS, TransformChoice,
};

#[cfg(not(target_pointer_width = "16"))]
use super::TuneNtt;

include!(concat!(env!("OUT_DIR"), "/thresholds.rs"));

const LOPSIDED_TRANSFORM_BLOCK_RATIO: usize = 16;
#[cfg(not(target_pointer_width = "16"))]
const TRANSFORM_MIN_SMALLER_LIMBS: usize = 1_100;
#[cfg(not(target_pointer_width = "16"))]
const TRANSFORM_MAX_OPERAND_RATIO: usize = 32;

/// Zero-sized dispatch policy mirroring `mp_anafis`'s compiled `MpDispatch`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct TuneDispatch;

/// Selected multiplication tier for a concrete `(len_a, len_b, ceiling)` query.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DispatchMulPlan {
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
#[non_exhaustive]
pub enum DispatchSquarePlan {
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

impl TuneDispatch {
    /// Selects a multiplication tier respecting `ceiling`, crossovers, and shape bounds.
    #[inline]
    #[must_use]
    pub fn select_mul(len_a: usize, len_b: usize, ceiling: TierCeiling) -> DispatchMulPlan {
        let widths = Widths::new(len_a, len_b);
        if widths.smaller() < KARATSUBA_THRESHOLD {
            return DispatchMulPlan::Schoolbook;
        }
        if matches!(ceiling, TierCeiling::Karatsuba) {
            return DispatchMulPlan::Karatsuba;
        }

        #[cfg(not(target_pointer_width = "16"))]
        if ceiling == TierCeiling::Full {
            if NTT_THRESHOLD != 0 {
                if widths.smaller() >= NTT_THRESHOLD >> 1
                    && widths.smaller().saturating_add(widths.larger())
                        >= NTT_THRESHOLD.saturating_mul(2)
                {
                    if TuneNtt::admits(widths) {
                        return DispatchMulPlan::Ntt;
                    }
                    if transform_padding_is_affordable(widths)
                        && Ssa::admits_mul::<Self>(len_a, len_b)
                    {
                        return DispatchMulPlan::Ssa;
                    }
                }
            } else if transform_padding_is_affordable(widths)
                && crossover_admits(SSA_THRESHOLD, widths)
                && Ssa::admits_mul::<Self>(len_a, len_b)
            {
                return DispatchMulPlan::Ssa;
            }
        }

        if matches!(ceiling, TierCeiling::Toom6 | TierCeiling::Full)
            && crossover_admits(TOOM_COOK_THRESHOLD, widths)
            && widths.prefers_fractional_split()
        {
            if widths.toom32_suitable() {
                return DispatchMulPlan::Toom32;
            }
            if widths.toom43_suitable() {
                return DispatchMulPlan::Toom43;
            }
        }
        if matches!(ceiling, TierCeiling::Toom6 | TierCeiling::Full)
            && widths.prefers_blocked_product()
        {
            return DispatchMulPlan::Lopsided;
        }
        if ceiling == TierCeiling::Toom4 && widths.degenerate_child_split() {
            return DispatchMulPlan::Schoolbook;
        }
        if !crossover_admits(TOOM_COOK_THRESHOLD, widths) {
            return DispatchMulPlan::Karatsuba;
        }

        let selects_toom4 =
            crossover_admits(TOOM_COOK_4_THRESHOLD, widths) && widths.toom4_balanced();
        if ceiling == TierCeiling::Toom3 || !selects_toom4 {
            return if widths.smaller() >= TOOM_COOK_THRESHOLD.max(3) {
                DispatchMulPlan::Toom3
            } else {
                DispatchMulPlan::Karatsuba
            };
        }
        let selects_toom6 = crossover_admits(TOOM_COOK_6_THRESHOLD, widths)
            && (widths.toom6_balanced() || widths.toom6_half_suitable());
        if ceiling == TierCeiling::Toom4 || !selects_toom6 {
            return DispatchMulPlan::Toom4;
        }
        let selects_toom8 = crossover_admits(TOOM_COOK_85_THRESHOLD, widths)
            && (widths.toom8_balanced() || widths.toom8_half_suitable());
        if ceiling == TierCeiling::Toom6 || !selects_toom8 {
            return DispatchMulPlan::Toom6;
        }
        DispatchMulPlan::Toom8
    }

    /// Selects a squaring tier respecting `ceiling`, crossovers, and shape bounds.
    #[inline]
    #[must_use]
    pub fn select_sqr(len: usize, ceiling: TierCeiling) -> DispatchSquarePlan {
        if len < SQR_KARATSUBA_THRESHOLD {
            return DispatchSquarePlan::Schoolbook;
        }
        if matches!(ceiling, TierCeiling::Karatsuba) {
            return DispatchSquarePlan::Karatsuba;
        }
        let widths = Widths::new(len, len);

        #[cfg(not(target_pointer_width = "16"))]
        if ceiling == TierCeiling::Full {
            if SQR_NTT_THRESHOLD != 0 {
                if len >= SQR_NTT_THRESHOLD {
                    if TuneNtt::admits(widths) {
                        return DispatchSquarePlan::Ntt;
                    }
                    if Ssa::admits_sqr::<Self>(len) {
                        return DispatchSquarePlan::Ssa;
                    }
                }
            } else if crossover_admits(SQR_SSA_THRESHOLD, widths) && Ssa::admits_sqr::<Self>(len) {
                return DispatchSquarePlan::Ssa;
            }
        }

        if len < SQR_TOOM_COOK_THRESHOLD {
            return DispatchSquarePlan::Karatsuba;
        }
        if ceiling == TierCeiling::Toom3 || !crossover_admits(SQR_TOOM_COOK_4_THRESHOLD, widths) {
            return DispatchSquarePlan::Toom3;
        }
        if ceiling == TierCeiling::Toom4 || !crossover_admits(SQR_TOOM_COOK_6_THRESHOLD, widths) {
            return DispatchSquarePlan::Toom4;
        }
        if ceiling == TierCeiling::Toom6
            || !crossover_admits(SQR_TOOM_COOK_85_THRESHOLD, widths)
            || !Widths::operand_has_eight_parts(len)
        {
            return DispatchSquarePlan::Toom6;
        }
        DispatchSquarePlan::Toom8
    }

    /// Executes production multiplication into `dst` reusing `scratch`.
    pub fn mul_limbs_with_scratch(
        a: &[Limb],
        b: &[Limb],
        dst: &mut [Limb],
        scratch: &mut MulScratch,
    ) {
        if eq(a.as_ptr(), b.as_ptr()) && a.len() == b.len() {
            Self::sqr_limbs_with_scratch(a, dst, scratch);
            return;
        }
        if a.is_empty() || b.is_empty() {
            dst.fill(0);
            return;
        }
        if let Some(needed) = Self::mul_scratch_len_default(a.len(), b.len(), TierCeiling::Full) {
            let work = scratch.prepare(needed);
            Self::mul(dst, a, b, work, TierCeiling::Full);
        } else {
            Schoolbook::mul_nonempty_distinct(dst, a, b);
        }
    }

    /// Executes production squaring into `dst` reusing `scratch`.
    pub fn sqr_limbs_with_scratch(a: &[Limb], dst: &mut [Limb], scratch: &mut MulScratch) {
        if a.is_empty() {
            dst.fill(0);
            return;
        }
        if let Some(needed) = Self::sqr_scratch_len_default(a.len(), TierCeiling::Full) {
            let work = scratch.prepare(needed);
            Self::sqr(dst, a, work, TierCeiling::Full);
        } else {
            Schoolbook::sqr_nonempty(dst, a);
        }
    }
}

impl MulDispatch for TuneDispatch {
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
            DispatchMulPlan::Schoolbook => Schoolbook::mul(dst, a, b),
            DispatchMulPlan::Lopsided => {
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
            DispatchMulPlan::Karatsuba => Karatsuba::mul::<Self>(dst, a, b, scratch),
            DispatchMulPlan::Toom3 => Toom3::mul::<Self>(dst, a, b, scratch),
            DispatchMulPlan::Toom32 => Toom32::mul::<Self>(dst, a, b, scratch),
            DispatchMulPlan::Toom43 => Toom43::mul::<Self>(dst, a, b, scratch),
            DispatchMulPlan::Toom4 => Toom4::mul::<Self>(dst, a, b, scratch),
            DispatchMulPlan::Toom6 => Toom6::mul::<Self>(dst, a, b, scratch),
            DispatchMulPlan::Toom8 => Toom8::mul::<Self>(dst, a, b, scratch),
            #[cfg(not(target_pointer_width = "16"))]
            DispatchMulPlan::Ntt => {
                if !TuneNtt::mul(dst, a, b, scratch) {
                    Schoolbook::mul(dst, a, b);
                }
            }
            #[cfg(not(target_pointer_width = "16"))]
            DispatchMulPlan::Ssa => {
                let computed = Ssa::try_mul_with_executor::<Self, E>(
                    dst,
                    a,
                    b,
                    TransformChoice::PLANNED,
                    scratch,
                    executor,
                );
                debug_assert!(computed, "validated SSA product plan must run");
            }
        }
    }

    fn mul_scratch_len(
        len_a: usize,
        len_b: usize,
        ceiling: TierCeiling,
        parallelism: usize,
    ) -> Option<usize> {
        match Self::select_mul(len_a, len_b, ceiling) {
            DispatchMulPlan::Schoolbook => Some(0),
            DispatchMulPlan::Lopsided => {
                let widths = Widths::new(len_a, len_b);
                let Some(smaller_width) = NonZeroUsize::new(widths.smaller()) else {
                    return Some(0);
                };
                // SAFETY: `Widths` orders `larger >= smaller > 0`.
                let larger_width = unsafe { NonZeroUsize::new_unchecked(widths.larger()) };
                let block_len = Lopsided::block_len::<Self>(larger_width, smaller_width);
                Lopsided::mul_scratch_len::<Self>(len_a, len_b, block_len, parallelism)
            }
            DispatchMulPlan::Karatsuba => Karatsuba::mul_scratch_len::<Self>(len_a, len_b),
            DispatchMulPlan::Toom3 => Toom3::mul_scratch_len::<Self>(len_a, len_b),
            DispatchMulPlan::Toom32 => Toom32::mul_scratch_len::<Self>(len_a, len_b),
            DispatchMulPlan::Toom43 => Toom43::mul_scratch_len::<Self>(len_a, len_b),
            DispatchMulPlan::Toom4 => Toom4::mul_scratch_len::<Self>(len_a, len_b),
            DispatchMulPlan::Toom6 => Toom6::mul_scratch_len::<Self>(len_a, len_b),
            DispatchMulPlan::Toom8 => Toom8::mul_scratch_len::<Self>(len_a, len_b),
            #[cfg(not(target_pointer_width = "16"))]
            DispatchMulPlan::Ntt => TuneNtt::mul_scratch_len(len_a, len_b),
            #[cfg(not(target_pointer_width = "16"))]
            DispatchMulPlan::Ssa => {
                Ssa::mul_scratch_len_for_parallelism::<Self>(len_a, len_b, parallelism)
            }
        }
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
        // SAFETY: valid slice byte bound proves `2 * a.len() <= isize::MAX`.
        let square_len = unsafe { a.len().unchecked_mul(2) };
        if dst.len() > square_len {
            let (_, guard) = dst.split_at_mut(square_len);
            guard.fill(0);
        }
        match Self::select_sqr(a.len(), ceiling) {
            DispatchSquarePlan::Schoolbook => Schoolbook::sqr(dst, a),
            DispatchSquarePlan::Karatsuba => Karatsuba::sqr::<Self>(dst, a, scratch),
            DispatchSquarePlan::Toom3 => Toom3::sqr::<Self>(dst, a, scratch),
            DispatchSquarePlan::Toom4 => Toom4::sqr::<Self>(dst, a, scratch),
            DispatchSquarePlan::Toom6 => Toom6::sqr::<Self>(dst, a, scratch),
            DispatchSquarePlan::Toom8 => Toom8::sqr::<Self>(dst, a, scratch),
            #[cfg(not(target_pointer_width = "16"))]
            DispatchSquarePlan::Ntt => {
                if !TuneNtt::sqr(dst, a, scratch) {
                    Schoolbook::sqr(dst, a);
                }
            }
            #[cfg(not(target_pointer_width = "16"))]
            DispatchSquarePlan::Ssa => {
                let computed = Ssa::try_sqr_with_executor::<Self, E>(
                    dst,
                    a,
                    TransformChoice::PLANNED,
                    scratch,
                    executor,
                );
                debug_assert!(computed, "validated SSA square plan must run");
            }
        }
    }

    fn sqr_scratch_len(len: usize, ceiling: TierCeiling, parallelism: usize) -> Option<usize> {
        #[cfg(target_pointer_width = "16")]
        let _ = parallelism;
        match Self::select_sqr(len, ceiling) {
            DispatchSquarePlan::Schoolbook => Some(0),
            DispatchSquarePlan::Karatsuba => Karatsuba::sqr_scratch_len::<Self>(len),
            DispatchSquarePlan::Toom3 => Toom3::sqr_scratch_len::<Self>(len),
            DispatchSquarePlan::Toom4 => Toom4::sqr_scratch_len::<Self>(len),
            DispatchSquarePlan::Toom6 => Toom6::sqr_scratch_len::<Self>(len),
            DispatchSquarePlan::Toom8 => Toom8::sqr_scratch_len::<Self>(len),
            #[cfg(not(target_pointer_width = "16"))]
            DispatchSquarePlan::Ntt => TuneNtt::sqr_scratch_len(len),
            #[cfg(not(target_pointer_width = "16"))]
            DispatchSquarePlan::Ssa => {
                Ssa::sqr_scratch_len_for_parallelism::<Self>(len, parallelism)
            }
        }
    }

    fn mulders_small_len<const FALLBACK_DIVISOR: usize>(len: usize) -> usize {
        for (small, threshold) in [
            (len.div_euclid(10), TOOM_COOK_85_THRESHOLD),
            (len.div_euclid(8), TOOM_COOK_6_THRESHOLD),
            (scaled_split(len, 7, 39), TOOM_COOK_4_THRESHOLD),
            (scaled_split(len, 9, 40), TOOM_COOK_THRESHOLD),
            (scaled_split(len, 11, 36), KARATSUBA_THRESHOLD),
        ] {
            if small != 0 && threshold != 0 && len.saturating_sub(small) >= threshold {
                return small;
            }
        }
        len.div_euclid(FALLBACK_DIVISOR)
    }

    fn mul_is_transform(len_a: usize, len_b: usize) -> bool {
        #[cfg(not(target_pointer_width = "16"))]
        {
            matches!(
                Self::select_mul(len_a, len_b, TierCeiling::Full),
                DispatchMulPlan::Ntt | DispatchMulPlan::Ssa
            )
        }
        #[cfg(target_pointer_width = "16")]
        {
            let _ = (len_a, len_b);
            false
        }
    }

    #[cfg(not(target_pointer_width = "16"))]
    fn mul_uses_ssa(len_a: usize, len_b: usize) -> bool {
        Self::select_mul(len_a, len_b, TierCeiling::Full) == DispatchMulPlan::Ssa
    }

    fn mul_reaches_widest_tier(len_a: usize, len_b: usize) -> bool {
        #[cfg(not(target_pointer_width = "16"))]
        {
            matches!(
                Self::select_mul(len_a, len_b, TierCeiling::Full),
                DispatchMulPlan::Toom8 | DispatchMulPlan::Ntt | DispatchMulPlan::Ssa
            )
        }
        #[cfg(target_pointer_width = "16")]
        {
            Self::select_mul(len_a, len_b, TierCeiling::Full) == DispatchMulPlan::Toom8
        }
    }

    fn sqr_is_transform(len: usize) -> bool {
        #[cfg(not(target_pointer_width = "16"))]
        {
            matches!(
                Self::select_sqr(len, TierCeiling::Full),
                DispatchSquarePlan::Ntt | DispatchSquarePlan::Ssa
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
        let widths = Widths::new(len_a, len_b);
        if widths.smaller() == 0 {
            return 0;
        }
        match Self::select_mul(len_a, len_b, TierCeiling::Full) {
            DispatchMulPlan::Schoolbook | DispatchMulPlan::Lopsided => {
                widths.smaller().saturating_mul(widths.larger())
            }
            DispatchMulPlan::Karatsuba => split_work(widths, 2, 2),
            DispatchMulPlan::Toom32 => split_work(widths, 3, 2),
            DispatchMulPlan::Toom3 => split_work(widths, 3, 3),
            DispatchMulPlan::Toom43 => split_work(widths, 4, 3),
            DispatchMulPlan::Toom4 => split_work(widths, 4, 4),
            DispatchMulPlan::Toom6 => {
                split_work(widths, if widths.toom6_balanced() { 6 } else { 7 }, 6)
            }
            DispatchMulPlan::Toom8 => split_work(
                widths,
                if widths.toom8_balanced() {
                    TOOM8_BALANCED_PARTS
                } else {
                    TOOM8_HALF_LARGE_PARTS
                },
                TOOM8_HALF_SMALL_PARTS,
            ),
            DispatchMulPlan::Ntt => TuneNtt::work(len_a.saturating_add(len_b), 2, 1),
            DispatchMulPlan::Ssa => Ssa::product_work::<Self>(len_a, len_b).unwrap_or(usize::MAX),
        }
    }

    #[cfg(not(target_pointer_width = "16"))]
    fn structural_square_work(len: usize) -> usize {
        if len == 0 {
            return 0;
        }
        let parts = match Self::select_sqr(len, TierCeiling::Full) {
            DispatchSquarePlan::Schoolbook => {
                return len
                    .saturating_mul(len.saturating_add(1))
                    .div_euclid(2)
                    .saturating_add(len.saturating_mul(2));
            }
            DispatchSquarePlan::Karatsuba => 2,
            DispatchSquarePlan::Toom3 => 3,
            DispatchSquarePlan::Toom4 => 4,
            DispatchSquarePlan::Toom6 => 6,
            DispatchSquarePlan::Toom8 => TOOM8_BALANCED_PARTS,
            DispatchSquarePlan::Ntt => return TuneNtt::work(len.saturating_mul(2), 3, 2),
            DispatchSquarePlan::Ssa => return Ssa::square_work::<Self>(len).unwrap_or(usize::MAX),
        };
        let points = parts.saturating_mul(2).saturating_sub(1);
        let child = len.div_ceil(parts).saturating_add(1);
        let child_work = if child >= len {
            child.saturating_mul(child)
        } else {
            Self::structural_square_work(child)
        };
        child_work
            .saturating_mul(points)
            .saturating_add(len.saturating_mul(points))
    }
}

impl DivDispatch for TuneDispatch {
    const BURNIKEL_ZIEGLER_THRESHOLD: usize = BURNIKEL_ZIEGLER_THRESHOLD;
    const NEWTON_RAPHSON_THRESHOLD: usize = NEWTON_RAPHSON_THRESHOLD;
}

impl GcdDispatch for TuneDispatch {
    const HGCD_CROSSOVER_THRESHOLD: usize = HGCD_CROSSOVER_THRESHOLD;
    const EXTENDED_HGCD_CROSSOVER_THRESHOLD: usize = EXTENDED_HGCD_CROSSOVER_THRESHOLD;
}

impl ModularDispatch for TuneDispatch {
    const MONTGOMERY_POW_MOD_THRESHOLD: usize = MONTGOMERY_POW_MOD_THRESHOLD;
}

impl ConvertDispatch for TuneDispatch {
    const RADIX_FORMAT_DECIMAL_RECURSIVE_THRESHOLD: usize =
        RADIX_FORMAT_DECIMAL_RECURSIVE_THRESHOLD;
    const RADIX_PARSE_DECIMAL_RECURSIVE_THRESHOLD: usize = RADIX_PARSE_DECIMAL_RECURSIVE_THRESHOLD;
}

const fn crossover_admits(threshold: usize, widths: Widths) -> bool {
    threshold != 0 && widths.larger() >= threshold
}

#[cfg(not(target_pointer_width = "16"))]
const fn transform_padding_is_affordable(widths: Widths) -> bool {
    widths.smaller() >= TRANSFORM_MIN_SMALLER_LIMBS
        && widths.smaller() >= widths.larger().div_ceil(TRANSFORM_MAX_OPERAND_RATIO)
}

const fn scaled_split(len: usize, numerator: usize, denominator: usize) -> usize {
    let q = len.div_euclid(denominator);
    let r = len.rem_euclid(denominator);
    q.saturating_mul(numerator)
        .saturating_add(r.saturating_mul(numerator).div_euclid(denominator))
}

#[cfg(not(target_pointer_width = "16"))]
fn split_work(widths: Widths, larger_parts: usize, smaller_parts: usize) -> usize {
    let points = larger_parts.saturating_add(smaller_parts).saturating_sub(1);
    let child = widths
        .larger()
        .div_ceil(larger_parts)
        .max(widths.smaller().div_ceil(smaller_parts))
        .saturating_add(1);
    let child_work = if child >= widths.larger() {
        child.saturating_mul(child)
    } else {
        TuneDispatch::structural_product_work(child, child)
    };
    child_work.saturating_mul(points).saturating_add(
        widths
            .larger()
            .saturating_add(widths.smaller())
            .saturating_mul(points),
    )
}
