//! Fused matrix squares against schoolbook products and staged TFTs.

#![expect(
    unsafe_code,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "Bounded test plans establish exact initialized operands, worker-sized arenas, and disjoint output canaries"
)]

use core::num::NonZeroUsize;

use alloc::{vec, vec::Vec};

#[cfg(feature = "rayon")]
use core_anafis::Budgeted;
use core_anafis::{Executor, LIMB_BITS, Limb};
use proptest::prelude::*;

use crate::mul::{Schoolbook, tests::TestMulDispatch};

use super::{
    FftPlan, PointwiseSquarePlan, SsaPointwise, SsaTransform, TruncatedTransform, WorkerBudget,
};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(if cfg!(miri) { 2 } else { 8 }))]

    #[test]
    fn fused_squares_preserve_partial_rows_dirty_scratch_and_output_guards(
        size in prop::sample::select(if cfg!(miri) { vec![32_usize] } else { vec![32_usize, 128, 512, 2048] }),
        support_seed in any::<usize>(), seed in any::<Limb>(),
    ) {
        let plan = FftPlan::new_for_square::<TestMulDispatch>(size * LIMB_BITS).expect("valid plan");
        let half = plan.transform_len >> 1;
        let active = (half >> 1) + 1 + support_seed.rem_euclid(half >> 1);
        for workers in if cfg!(miri) { &[1][..] } else { &[1, 2, 3, 5, 8][..] } {
            check_square(plan, active, seed, &WorkerBudget(NonZeroUsize::new(*workers).expect("positive workers")));
        }
    }
}

#[cfg(feature = "rayon")]
#[cfg_attr(
    miri,
    ignore = "Native Rayon scheduling uses a three-worker pool; small deterministic fused squares run under Miri"
)]
#[test]
fn rayon_fused_squares_cover_cache_dispatch_and_odd_partial_rows() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .expect("test pool");
    let plan = FftPlan::new_for_square::<TestMulDispatch>(32768 * LIMB_BITS).expect("valid plan");
    assert!(plan.transform_len > TruncatedTransform::new(&plan).max_resident);
    let half = plan.transform_len >> 1;
    pool.install(|| {
        Budgeted::resolve(|executor| {
            for active in [(half >> 1) + 1, (half * 3) >> 2, half] {
                check_square(plan, active, Limb::MAX, executor);
            }
        });
    });
}

#[expect(
    clippy::too_many_lines,
    reason = "Fixture validates fused, staged, and dispatched truncated squares across guarded and dirty variants"
)]
fn check_square<E: Executor>(plan: FftPlan, active: usize, seed: Limb, executor: &E) {
    let pointwise_plan =
        PointwiseSquarePlan::try_new::<TestMulDispatch>(plan.inner_bits).expect("pointwise plan");
    let bits = active * plan.chunk_bits.get();
    let mut state = seed;
    let mut input: Vec<Limb> = (0..bits.div_ceil(LIMB_BITS))
        .map(|_| {
            state = state.wrapping_mul(33).wrapping_add(7);
            state
        })
        .collect();
    let remainder = bits.rem_euclid(LIMB_BITS);
    let tail = input.last_mut().expect("positive support");
    if remainder != 0 {
        *tail = (*tail & (Limb::MAX >> (LIMB_BITS - remainder))) | (1 << (remainder - 1));
    } else {
        *tail |= 1 << (LIMB_BITS - 1);
    }
    let support = 2 * active - 1;
    let complete_output = plan.modulus_bits.div_euclid(LIMB_BITS) + 1;
    let mut expected = vec![0; complete_output];
    Schoolbook::mul(&mut expected[..2 * input.len()], &input, &input);
    let mut transform = TruncatedTransform::new(&plan);
    transform.max_resident = 0;
    let workers = executor.budget().get();
    let scratch_len = plan
        .transform_sqr_scratch::<TestMulDispatch>(workers)
        .expect("scratch");
    let mut scratch = vec![Limb::MAX; scratch_len + 2];
    let mut actual = vec![37; complete_output + 2];
    let mut staged = actual.clone();
    let mut dispatched = actual.clone();
    let pointwise = |[row]: [&mut [Limb]; 1], count, budget, work: &mut [Limb]| {
        // SAFETY: complete spectra and private square arena for the leaf budget.
        unsafe {
            SsaPointwise::pointwise_square_with_executor::<TestMulDispatch, false, _>(
                row,
                count,
                budget,
                &pointwise_plan,
                executor,
                work,
            );
        }
    };
    for guarded in [false, true] {
        let output_len = complete_output - usize::from(!guarded);
        for dirty in [Limb::MAX, 21] {
            for buf in [
                &mut scratch[1..=scratch_len],
                &mut actual[1..=output_len],
                &mut staged[1..=output_len],
                &mut dispatched[1..=output_len],
            ] {
                buf.fill(dirty);
            }
            // SAFETY: K/2<support=2*active-1<K and 2*bits<=modulus_bits prove
            // the square's zero polynomial tail and exact output bound.
            unsafe {
                SsaTransform::fused_matrix_truncated_product(
                    [&input[..]],
                    &mut actual[1..=output_len],
                    [active],
                    support,
                    &plan,
                    &transform,
                    pointwise_plan.scratch_len.get().max(plan.inner_cl.get()),
                    executor,
                    &mut scratch[1..=scratch_len],
                    pointwise,
                );
                scratch[1..=scratch_len].fill(dirty);
                SsaTransform::truncated_product(
                    [&input[..]],
                    [&mut staged[1..=output_len]],
                    [active],
                    [support],
                    [support],
                    &plan,
                    executor,
                    &mut scratch[1..=scratch_len],
                    |prefixes, work| {
                        pointwise(prefixes, support, plan.pointwise_leaf_count(workers), work);
                    },
                );
                scratch[1..=scratch_len].fill(dirty);
                SsaTransform::fft_sqr_mod_slices_with_executor::<TestMulDispatch, _>(
                    &mut dispatched[1..=output_len],
                    &input,
                    plan.modulus_bits,
                    true,
                    Some(plan),
                    executor,
                    &mut scratch[1..=scratch_len],
                );
            }
            for result in [&actual, &staged, &dispatched] {
                assert_eq!(
                    &result[1..=output_len],
                    &expected[..output_len],
                    "active={active}, workers={workers}, guarded={guarded}"
                );
                assert_eq!(
                    (
                        result[0],
                        result[output_len + 1],
                        result[complete_output + 1]
                    ),
                    (37, 37, 37)
                );
            }
            assert_eq!(
                (scratch[0], scratch[scratch_len + 1]),
                (Limb::MAX, Limb::MAX)
            );
        }
    }
}
