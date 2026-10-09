//! Test division dispatch profiles and exact Euclidean verification helpers.

use core::cmp::Ordering;

use alloc::vec::Vec;

use core_anafis::{Executor, Limb};

use crate::{
    add::Addition,
    div::DivDispatch,
    mul::{LimbOutput, MulDispatch, TierCeiling},
    tests::{Oracle, TestMulDispatch},
};

impl DivDispatch for TestMulDispatch {
    const BURNIKEL_ZIEGLER_THRESHOLD: usize = 12;
    const NEWTON_RAPHSON_THRESHOLD: usize = 32;
    const BURNIKEL_QUOTIENT_THRESHOLD: usize = 14;
    const BURNIKEL_LONG_QUOTIENT_THRESHOLD: usize = 10;
    const NEWTON_QUOTIENT_THRESHOLD: usize = 32;
    const BURNIKEL_ZIEGLER_BLOCK_LIMBS: usize = 6;
    const NEWTON_RAPHSON_BASECASE_LIMBS: usize = 6;
    const APPROXIMATE_DIVISION_BLOCK_LIMBS: usize = 6;
    const DIVISION_DIVISIBLE_THRESHOLD: usize = 12;
    const SCALAR_BLOCK_REMAINDER_THRESHOLD: usize = 8;
}

/// Dispatch profile forcing cyclic `mul_mod_bnm1` at small widths to exercise
/// Newton Mersenne error products and wrapped remainder reconstruction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WrappedDivDispatch;

impl MulDispatch for WrappedDivDispatch {
    const KARATSUBA_THRESHOLD: usize = TestMulDispatch::KARATSUBA_THRESHOLD;
    const SQR_KARATSUBA_THRESHOLD: usize = TestMulDispatch::SQR_KARATSUBA_THRESHOLD;
    const LOW_PRODUCT_RECURSIVE_THRESHOLD: usize = TestMulDispatch::LOW_PRODUCT_RECURSIVE_THRESHOLD;
    const LOW_PRODUCT_FULL_THRESHOLD: usize = TestMulDispatch::LOW_PRODUCT_FULL_THRESHOLD;
    #[cfg(not(target_pointer_width = "16"))]
    const MUL_MOD_BNM1_THRESHOLD: usize = 16;
    #[cfg(not(target_pointer_width = "16"))]
    const SSA_BASE_MODULUS_BITS: usize = 128;
    #[cfg(not(target_pointer_width = "16"))]
    const SSA_BNM1_BASECASE_LIMBS: usize = 8;
    const CACHE_SSA_PLANS: bool = false;

    fn mul_with_executor<E: Executor>(
        dst: &mut [impl LimbOutput],
        a: &[Limb],
        b: &[Limb],
        scratch: &mut [Limb],
        ceiling: TierCeiling,
        executor: &E,
    ) {
        TestMulDispatch::mul_with_executor(dst, a, b, scratch, ceiling, executor);
    }

    fn mul_scratch_len(
        len_a: usize,
        len_b: usize,
        ceiling: TierCeiling,
        parallelism: usize,
    ) -> Option<usize> {
        TestMulDispatch::mul_scratch_len(len_a, len_b, ceiling, parallelism)
    }

    fn sqr_with_executor<E: Executor>(
        dst: &mut [Limb],
        a: &[Limb],
        scratch: &mut [Limb],
        ceiling: TierCeiling,
        executor: &E,
    ) {
        TestMulDispatch::sqr_with_executor(dst, a, scratch, ceiling, executor);
    }

    fn sqr_scratch_len(len: usize, ceiling: TierCeiling, parallelism: usize) -> Option<usize> {
        TestMulDispatch::sqr_scratch_len(len, ceiling, parallelism)
    }

    fn mulders_small_len<const FALLBACK_DIVISOR: usize>(len: usize) -> usize {
        TestMulDispatch::mulders_small_len::<FALLBACK_DIVISOR>(len)
    }

    fn mul_is_transform(len_a: usize, len_b: usize) -> bool {
        TestMulDispatch::mul_is_transform(len_a, len_b)
    }

    fn mul_reaches_widest_tier(len_a: usize, len_b: usize) -> bool {
        TestMulDispatch::mul_reaches_widest_tier(len_a, len_b)
    }

    fn sqr_is_transform(len: usize) -> bool {
        TestMulDispatch::sqr_is_transform(len)
    }

    #[cfg(not(target_pointer_width = "16"))]
    fn structural_product_work(len_a: usize, len_b: usize) -> usize {
        TestMulDispatch::structural_product_work(len_a, len_b)
    }

    #[cfg(not(target_pointer_width = "16"))]
    fn structural_square_work(len: usize) -> usize {
        TestMulDispatch::structural_square_work(len)
    }
}

impl DivDispatch for WrappedDivDispatch {
    const BURNIKEL_ZIEGLER_THRESHOLD: usize = 10;
    const NEWTON_RAPHSON_THRESHOLD: usize = 16;
    const BURNIKEL_QUOTIENT_THRESHOLD: usize = 10;
    const BURNIKEL_LONG_QUOTIENT_THRESHOLD: usize = 8;
    const NEWTON_QUOTIENT_THRESHOLD: usize = 16;
    const BURNIKEL_ZIEGLER_BLOCK_LIMBS: usize = 6;
    const NEWTON_RAPHSON_BASECASE_LIMBS: usize = 6;
    const APPROXIMATE_DIVISION_BLOCK_LIMBS: usize = 6;
    const DIVISION_DIVISIBLE_THRESHOLD: usize = 10;
    const SCALAR_BLOCK_REMAINDER_THRESHOLD: usize = 8;
}

/// Deterministic pseudo-random canonical limb sequence of exact length `len`.
pub fn gen_canonical(len: usize, seed: usize) -> Vec<Limb> {
    let mut state = u64::try_from(seed).unwrap_or(0);
    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "test generator narrows a pseudo-random u64 to native Limb on 16/32/64-bit targets"
        )]
        let mut word = (state ^ (state >> 17)) as Limb;
        if len.checked_sub(1) == Some(idx) && word == 0 {
            word = 1;
        }
        out.push(word);
    }
    out
}

/// Verifies `u == q * v + r`, `r < v`, and canonical normalization of `q` and `r`.
pub fn assert_euclidean(u: &[Limb], v: &[Limb], q: &[Limb], r: &[Limb]) {
    assert!(
        q.last().is_none_or(|&top| top != 0),
        "quotient must be canonical: {q:?}"
    );
    assert!(
        r.last().is_none_or(|&top| top != 0),
        "remainder must be canonical: {r:?}"
    );
    assert_eq!(
        Addition::cmp_limbs(r, v),
        Ordering::Less,
        "remainder must be strictly below divisor"
    );
    let qv = Oracle::product(q, v);
    let reconstructed = Oracle::add_vecs(&qv, r);
    assert_eq!(
        Oracle::trim(&reconstructed),
        Oracle::trim(u),
        "q * v + r != u"
    );
}
