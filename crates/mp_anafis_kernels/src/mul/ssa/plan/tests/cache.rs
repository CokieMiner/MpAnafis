//! Thread-local plan cache key retention, eviction, isolation, and opt-out policy.

use std::{sync::Barrier, thread};

use core_anafis::{Executor, LIMB_BITS, Limb};

use crate::mul::{LimbOutput, MulDispatch, TierCeiling, tests::TestMulDispatch};

use super::{FftPlan, Geometry, SsaOperation, SsaPlan};

/// Test dispatch wrapper that enables SSA TLS caching to exercise retention and eviction.
#[derive(Clone, Copy, Debug)]
struct CachedTestDispatch;

impl MulDispatch for CachedTestDispatch {
    const KARATSUBA_THRESHOLD: usize = TestMulDispatch::KARATSUBA_THRESHOLD;
    const SQR_KARATSUBA_THRESHOLD: usize = TestMulDispatch::SQR_KARATSUBA_THRESHOLD;
    const LOW_PRODUCT_RECURSIVE_THRESHOLD: usize = TestMulDispatch::LOW_PRODUCT_RECURSIVE_THRESHOLD;
    const LOW_PRODUCT_FULL_THRESHOLD: usize = TestMulDispatch::LOW_PRODUCT_FULL_THRESHOLD;
    const MUL_MOD_BNM1_THRESHOLD: usize = TestMulDispatch::MUL_MOD_BNM1_THRESHOLD;
    const CACHE_SSA_PLANS: bool = true;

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

    fn structural_product_work(len_a: usize, len_b: usize) -> usize {
        TestMulDispatch::structural_product_work(len_a, len_b)
    }

    fn structural_square_work(len: usize) -> usize {
        TestMulDispatch::structural_square_work(len)
    }
}

#[test]
fn geometry_cache_retains_power_of_two_and_irregular_widths() {
    let widths = [
        1 << 18,
        1 << 19,
        1 << 20,
        768 * LIMB_BITS,
        196_608 * LIMB_BITS,
    ];
    for bits in widths {
        let plan = FftPlan::new::<CachedTestDispatch>(bits).expect("valid plan");
        let cached =
            Geometry::cached::<CachedTestDispatch>(bits, SsaOperation::Multiply).expect("retained");
        assert_eq!(
            (cached.transform_len, cached.chunk_bits, cached.inner_bits),
            (plan.transform_len, plan.chunk_bits, plan.inner_bits)
        );
        // Dispatch with CACHE_SSA_PLANS = false bypasses the TLS cache.
        assert_eq!(
            Geometry::cached::<TestMulDispatch>(bits, SsaOperation::Multiply),
            None
        );
    }
}

#[test]
fn crt_cache_keeps_complete_keys_and_replaces_evicted_entries() {
    for operation in [
        SsaOperation::Multiply,
        SsaOperation::Square,
        SsaOperation::Pair,
    ] {
        for required in [1024 * LIMB_BITS, 4096 * LIMB_BITS + 1] {
            if let Some(first) =
                SsaPlan::best_crt_half_width::<CachedTestDispatch>(required, operation)
            {
                assert_eq!(
                    SsaPlan::best_crt_half_width::<CachedTestDispatch>(required, operation),
                    Some(first)
                );
            }
        }
    }
    let low = 17 * LIMB_BITS;
    let high = low | 1_usize.rotate_right(2);
    let entries = [
        (low, SsaOperation::Multiply, 128),
        (high, SsaOperation::Multiply, 256),
        (low, SsaOperation::Square, 384),
        (high, SsaOperation::Square, 512),
        (low, SsaOperation::Pair, 640),
        (high, SsaOperation::Pair, 768),
    ];
    for (bits, operation, width) in entries {
        SsaPlan::cache_crt_half_width::<CachedTestDispatch>(bits, operation, width);
    }
    for (bits, operation, width) in entries {
        assert_eq!(
            SsaPlan::cached_crt_half_width::<CachedTestDispatch>(bits, operation),
            Some(width)
        );
    }
    for bits in 100..180 {
        SsaPlan::cache_crt_half_width::<CachedTestDispatch>(bits, SsaOperation::Multiply, bits);
    }
    for (bits, operation, _) in entries {
        assert_eq!(
            SsaPlan::cached_crt_half_width::<CachedTestDispatch>(bits, operation),
            None
        );
    }
    assert_eq!(
        SsaPlan::cached_crt_half_width::<CachedTestDispatch>(179, SsaOperation::Multiply),
        Some(179)
    );
}

#[test]
fn crt_cache_replacements_remain_thread_local() {
    let barrier = Barrier::new(2);
    thread::scope(|scope| {
        for payload in [128, 256] {
            let gate = &barrier;
            let _worker = scope.spawn(move || {
                SsaPlan::cache_crt_half_width::<CachedTestDispatch>(
                    usize::MAX,
                    SsaOperation::Pair,
                    payload,
                );
                let _arrival = gate.wait();
                assert_eq!(
                    SsaPlan::cached_crt_half_width::<CachedTestDispatch>(
                        usize::MAX,
                        SsaOperation::Pair
                    ),
                    Some(payload)
                );
            });
        }
    });
}
