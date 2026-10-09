//! Reference zero-sized `MulDispatch` used by `mp_anafis_kernels` unit tests.

use core::num::NonZeroUsize;

use core_anafis::{Executor, Limb};

use crate::mul::{
    Karatsuba, LimbOutput, Lopsided, MulDispatch, Schoolbook, TierCeiling, Toom3, Toom4, Toom6,
    Toom8, Toom32, Toom43, Widths,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TestMulDispatch;

const TOOM3_MIN: usize = 48;
const TOOM4_MIN: usize = 96;
const TOOM6_MIN: usize = 192;
const TOOM8_MIN: usize = 320;

const SQR_TOOM3_MIN: usize = 64;
const SQR_TOOM4_MIN: usize = 128;
const SQR_TOOM6_MIN: usize = 256;
const SQR_TOOM8_MIN: usize = 384;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TestMulPlan {
    Schoolbook,
    Karatsuba,
    Lopsided,
    Toom3,
    Toom32,
    Toom43,
    Toom4,
    Toom6,
    Toom8,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TestSquarePlan {
    Schoolbook,
    Karatsuba,
    Toom3,
    Toom4,
    Toom6,
    Toom8,
}

impl TestMulDispatch {
    const fn select_mul(len_a: usize, len_b: usize, ceiling: TierCeiling) -> TestMulPlan {
        let widths = Widths::new(len_a, len_b);
        if widths.smaller() < Self::KARATSUBA_THRESHOLD {
            return TestMulPlan::Schoolbook;
        }
        if matches!(ceiling, TierCeiling::Karatsuba) {
            return TestMulPlan::Karatsuba;
        }
        if matches!(ceiling, TierCeiling::Toom6 | TierCeiling::Full)
            && widths.larger() >= TOOM3_MIN
            && widths.prefers_fractional_split()
        {
            if widths.toom32_suitable() {
                return TestMulPlan::Toom32;
            }
            if widths.toom43_suitable() {
                return TestMulPlan::Toom43;
            }
        }
        if matches!(ceiling, TierCeiling::Toom6 | TierCeiling::Full)
            && widths.prefers_blocked_product()
        {
            return TestMulPlan::Lopsided;
        }
        if matches!(ceiling, TierCeiling::Toom4) && widths.degenerate_child_split() {
            return TestMulPlan::Schoolbook;
        }
        if widths.larger() < TOOM3_MIN {
            return TestMulPlan::Karatsuba;
        }
        let selects_toom4 = widths.larger() >= TOOM4_MIN && widths.toom4_balanced();
        if matches!(ceiling, TierCeiling::Toom3) || !selects_toom4 {
            return if widths.smaller() >= TOOM3_MIN {
                TestMulPlan::Toom3
            } else {
                TestMulPlan::Karatsuba
            };
        }
        let selects_toom6 = widths.larger() >= TOOM6_MIN
            && (widths.toom6_balanced() || widths.toom6_half_suitable());
        if matches!(ceiling, TierCeiling::Toom4) || !selects_toom6 {
            return TestMulPlan::Toom4;
        }
        let selects_toom8 = widths.larger() >= TOOM8_MIN
            && (widths.toom8_balanced() || widths.toom8_half_suitable());
        if matches!(ceiling, TierCeiling::Toom6) || !selects_toom8 {
            return TestMulPlan::Toom6;
        }
        TestMulPlan::Toom8
    }

    const fn select_sqr(len: usize, ceiling: TierCeiling) -> TestSquarePlan {
        if len < Self::SQR_KARATSUBA_THRESHOLD {
            return TestSquarePlan::Schoolbook;
        }
        if matches!(ceiling, TierCeiling::Karatsuba) || len < SQR_TOOM3_MIN {
            return TestSquarePlan::Karatsuba;
        }
        if matches!(ceiling, TierCeiling::Toom3) || len < SQR_TOOM4_MIN {
            return TestSquarePlan::Toom3;
        }
        if matches!(ceiling, TierCeiling::Toom4) || len < SQR_TOOM6_MIN {
            return TestSquarePlan::Toom4;
        }
        if matches!(ceiling, TierCeiling::Toom6)
            || len < SQR_TOOM8_MIN
            || !Widths::operand_has_eight_parts(len)
        {
            return TestSquarePlan::Toom6;
        }
        TestSquarePlan::Toom8
    }
}

impl MulDispatch for TestMulDispatch {
    const KARATSUBA_THRESHOLD: usize = 18;
    const SQR_KARATSUBA_THRESHOLD: usize = 28;
    const LOW_PRODUCT_RECURSIVE_THRESHOLD: usize = 32;
    const LOW_PRODUCT_FULL_THRESHOLD: usize = 128;
    #[cfg(not(target_pointer_width = "16"))]
    const MUL_MOD_BNM1_THRESHOLD: usize = 512;
    const CACHE_SSA_PLANS: bool = false;

    fn mul_with_executor<E: Executor>(
        dst: &mut [impl LimbOutput],
        a: &[Limb],
        b: &[Limb],
        scratch: &mut [Limb],
        ceiling: TierCeiling,
        executor: &E,
    ) {
        match Self::select_mul(a.len(), b.len(), ceiling) {
            TestMulPlan::Schoolbook => Schoolbook::mul(dst, a, b),
            TestMulPlan::Karatsuba => Karatsuba::mul::<Self>(dst, a, b, scratch),
            TestMulPlan::Lopsided => {
                let (larger, smaller) = if a.len() >= b.len() { (a, b) } else { (b, a) };
                let larger_width = NonZeroUsize::new(larger.len()).expect("nonempty larger");
                let smaller_width = NonZeroUsize::new(smaller.len()).expect("nonempty smaller");
                let block_len = Lopsided::block_len::<Self>(larger_width, smaller_width);
                Lopsided::mul::<Self, E>(dst, larger, smaller, scratch, block_len, executor);
            }
            TestMulPlan::Toom3 => Toom3::mul::<Self>(dst, a, b, scratch),
            TestMulPlan::Toom32 => Toom32::mul::<Self>(dst, a, b, scratch),
            TestMulPlan::Toom43 => Toom43::mul::<Self>(dst, a, b, scratch),
            TestMulPlan::Toom4 => Toom4::mul::<Self>(dst, a, b, scratch),
            TestMulPlan::Toom6 => Toom6::mul::<Self>(dst, a, b, scratch),
            TestMulPlan::Toom8 => Toom8::mul::<Self>(dst, a, b, scratch),
        }
    }

    fn mul_scratch_len(
        len_a: usize,
        len_b: usize,
        ceiling: TierCeiling,
        parallelism: usize,
    ) -> Option<usize> {
        match Self::select_mul(len_a, len_b, ceiling) {
            TestMulPlan::Schoolbook => Some(0),
            TestMulPlan::Karatsuba => Karatsuba::mul_scratch_len::<Self>(len_a, len_b),
            TestMulPlan::Lopsided => {
                let widths = Widths::new(len_a, len_b);
                let larger_width = NonZeroUsize::new(widths.larger())?;
                let smaller_width = NonZeroUsize::new(widths.smaller())?;
                let block_len = Lopsided::block_len::<Self>(larger_width, smaller_width);
                Lopsided::mul_scratch_len::<Self>(len_a, len_b, block_len, parallelism)
            }
            TestMulPlan::Toom3 => Toom3::mul_scratch_len::<Self>(len_a, len_b),
            TestMulPlan::Toom32 => Toom32::mul_scratch_len::<Self>(len_a, len_b),
            TestMulPlan::Toom43 => Toom43::mul_scratch_len::<Self>(len_a, len_b),
            TestMulPlan::Toom4 => Toom4::mul_scratch_len::<Self>(len_a, len_b),
            TestMulPlan::Toom6 => Toom6::mul_scratch_len::<Self>(len_a, len_b),
            TestMulPlan::Toom8 => Toom8::mul_scratch_len::<Self>(len_a, len_b),
        }
    }

    fn sqr_with_executor<E: Executor>(
        dst: &mut [Limb],
        a: &[Limb],
        scratch: &mut [Limb],
        ceiling: TierCeiling,
        _executor: &E,
    ) {
        let square_len = a.len().saturating_mul(2);
        if dst.len() > square_len {
            let (_, guard) = dst.split_at_mut(square_len);
            guard.fill(0);
        }
        match Self::select_sqr(a.len(), ceiling) {
            TestSquarePlan::Schoolbook => Schoolbook::sqr(dst, a),
            TestSquarePlan::Karatsuba => Karatsuba::sqr::<Self>(dst, a, scratch),
            TestSquarePlan::Toom3 => Toom3::sqr::<Self>(dst, a, scratch),
            TestSquarePlan::Toom4 => Toom4::sqr::<Self>(dst, a, scratch),
            TestSquarePlan::Toom6 => Toom6::sqr::<Self>(dst, a, scratch),
            TestSquarePlan::Toom8 => Toom8::sqr::<Self>(dst, a, scratch),
        }
    }

    fn sqr_scratch_len(len: usize, ceiling: TierCeiling, _parallelism: usize) -> Option<usize> {
        match Self::select_sqr(len, ceiling) {
            TestSquarePlan::Schoolbook => Some(0),
            TestSquarePlan::Karatsuba => Karatsuba::sqr_scratch_len::<Self>(len),
            TestSquarePlan::Toom3 => Toom3::sqr_scratch_len::<Self>(len),
            TestSquarePlan::Toom4 => Toom4::sqr_scratch_len::<Self>(len),
            TestSquarePlan::Toom6 => Toom6::sqr_scratch_len::<Self>(len),
            TestSquarePlan::Toom8 => Toom8::sqr_scratch_len::<Self>(len),
        }
    }

    fn mulders_small_len<const FALLBACK_DIVISOR: usize>(len: usize) -> usize {
        len.div_euclid(FALLBACK_DIVISOR)
    }

    fn mul_is_transform(_len_a: usize, _len_b: usize) -> bool {
        false
    }

    fn mul_reaches_widest_tier(len_a: usize, len_b: usize) -> bool {
        Self::select_mul(len_a, len_b, TierCeiling::Full) == TestMulPlan::Toom8
    }

    fn sqr_is_transform(_len: usize) -> bool {
        false
    }

    #[cfg(not(target_pointer_width = "16"))]
    fn structural_product_work(len_a: usize, len_b: usize) -> usize {
        len_a.saturating_mul(len_b)
    }

    #[cfg(not(target_pointer_width = "16"))]
    fn structural_square_work(len: usize) -> usize {
        len.saturating_mul(len).div_euclid(2)
    }
}
