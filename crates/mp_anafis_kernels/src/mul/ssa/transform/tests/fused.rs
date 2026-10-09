//! Fused row products against schoolbook multiplication and staged TFTs.

#![expect(
    unsafe_code,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "Bounded test plans establish exact disjoint operand, matrix, output, and sentinel spans"
)]

use core::num::NonZeroUsize;

use alloc::{vec, vec::Vec};

#[cfg(feature = "rayon")]
use core_anafis::Budgeted;
use core_anafis::{Executor, LIMB_BITS, Limb};
use proptest::prelude::*;

use crate::mul::{Schoolbook, tests::TestMulDispatch};

use super::{FftPlan, PointwiseMulPlan, SsaPointwise, SsaTransform, TruncatedTransform};

pub struct WorkerBudget(pub NonZeroUsize);

impl Executor for WorkerBudget {
    fn budget(&self) -> NonZeroUsize {
        self.0
    }

    fn join<A, B, RA, RB>(&self, left: A, right: B) -> (RA, RB)
    where
        A: FnOnce() -> RA + Send,
        B: FnOnce() -> RB + Send,
        RA: Send,
        RB: Send,
    {
        (left(), right())
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(if cfg!(miri) { 2 } else { 8 }))]

    #[test]
    fn fused_products_preserve_supports_dirty_arenas_and_exact_outputs(
        size in prop::sample::select(if cfg!(miri) { vec![32_usize] } else { vec![32_usize, 128, 512, 2048] }),
        support_seed in any::<usize>(), split_seed in any::<usize>(), seed in any::<Limb>(),
    ) {
        let plan = FftPlan::new::<TestMulDispatch>(size * LIMB_BITS).expect("valid plan");
        let half = plan.transform_len >> 1;
        let support = half + 1 + support_seed.rem_euclid(half - 1);
        let active_left = 1 + split_seed.rem_euclid(support);
        for workers in if cfg!(miri) { &[1][..] } else { &[1, 2, 3, 5, 8][..] } {
            check_product(plan, support, active_left, seed, &WorkerBudget(NonZeroUsize::new(*workers).expect("positive workers")));
        }
    }
}

#[cfg_attr(
    miri,
    ignore = "the native sweep checks every partial row at a 2048-limb ring; smaller arbitrary fused products run under Miri"
)]
#[test]
fn every_partial_row_and_non_power_of_two_worker_budget_matches_schoolbook() {
    let plan = FftPlan::new::<TestMulDispatch>(2048 * LIMB_BITS).expect("valid plan");
    let log = plan.transform_len.trailing_zeros();
    let width = 1_usize << (log - (log >> 1));
    let aligned = ((plan.transform_len * 3) >> 2).div_euclid(width) * width;
    for support in
        (aligned..aligned + width).chain([(plan.transform_len >> 1) + 1, plan.transform_len - 1])
    {
        for workers in [1, 2, 3, 5, 8] {
            for active_left in [1, (support >> 1) + 1, support] {
                check_product(
                    plan,
                    support,
                    active_left,
                    Limb::MAX,
                    &WorkerBudget(NonZeroUsize::new(workers).expect("positive workers")),
                );
            }
        }
    }
}

#[cfg(feature = "rayon")]
#[cfg_attr(
    miri,
    ignore = "native Rayon scheduling is checked with a three-worker pool; deterministic worker budgets cover the same partitions under Miri"
)]
#[test]
fn rayon_fused_rows_match_schoolbook_in_a_three_worker_pool() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .expect("test pool");
    let plan = FftPlan::new::<TestMulDispatch>(2048 * LIMB_BITS).expect("valid plan");
    pool.install(|| {
        Budgeted::resolve(|executor| {
            for support in [
                (plan.transform_len >> 1) + 1,
                (plan.transform_len * 3) >> 2,
                plan.transform_len - 1,
            ] {
                check_product(plan, support, (support >> 1) + 1, 17, executor);
            }
        });
    });
}

fn check_product<E: Executor>(
    plan: FftPlan,
    support: usize,
    active_left: usize,
    seed: Limb,
    executor: &E,
) {
    let pointwise_plan =
        PointwiseMulPlan::try_new::<TestMulDispatch>(plan.inner_bits).expect("pointwise plan");
    let active = [active_left, support + 1 - active_left];
    let inputs = active.map(|count| {
        let bits = count * plan.chunk_bits.get();
        let mut state = seed;
        let mut data: Vec<Limb> = (0..bits.div_ceil(LIMB_BITS))
            .map(|_| {
                state = state.wrapping_mul(33).wrapping_add(7);
                state
            })
            .collect();
        let tail = data.last_mut().expect("positive support");
        let remainder = bits.rem_euclid(LIMB_BITS);
        if remainder != 0 {
            *tail &= Limb::MAX >> (LIMB_BITS - remainder);
        }
        *tail |= 1;
        data
    });
    let output_len = plan.modulus_bits.div_euclid(LIMB_BITS) + 1;
    let mut expected = vec![0; output_len];
    let product_len = inputs[0].len() + inputs[1].len();
    Schoolbook::mul(&mut expected[..product_len], &inputs[0], &inputs[1]);
    let mut transform = TruncatedTransform::new(&plan);
    transform.max_resident = 0;
    let workers = executor.budget().get();
    let scratch_len = plan
        .transform_mul_scratch::<TestMulDispatch>(workers)
        .expect("scratch fits");
    let mut fused_scratch = vec![Limb::MAX; scratch_len + 2];
    let mut staged_scratch = fused_scratch.clone();
    let scratch_address = fused_scratch.as_ptr();
    let mut fused = vec![37; output_len + 2];
    let mut staged = fused.clone();
    let pointwise = |[left, right]: [&mut [Limb]; 2], count, budget, work: &mut [Limb]| {
        // SAFETY: each caller supplies complete spectra in this plan's ring
        // and the exact private arena for its admitted coefficient-leaf budget.
        unsafe {
            SsaPointwise::pointwise_multiply_with_executor::<TestMulDispatch, false, _>(
                left,
                right,
                count,
                budget,
                &pointwise_plan,
                executor,
                work,
            );
        }
    };
    for dirty in [Limb::MAX, 21] {
        fused_scratch[1..=scratch_len].fill(dirty);
        staged_scratch[1..=scratch_len].fill(dirty);
        fused[1..=output_len].fill(dirty);
        staged[1..=output_len].fill(dirty);
        // SAFETY: active supports sum to support+1<=K, hence the exact product
        // is below 2^modulus_bits and has a zero time tail. The initialized
        // arenas have their exact worker-sized plan spans; all buffers are
        // disjoint and both outputs include the complete guarded ring span.
        unsafe {
            SsaTransform::fused_matrix_truncated_product(
                [&inputs[0][..], &inputs[1][..]],
                &mut fused[1..=output_len],
                active,
                support,
                &plan,
                &transform,
                pointwise_plan.scratch_len.get().max(plan.inner_cl.get()),
                executor,
                &mut fused_scratch[1..=scratch_len],
                pointwise,
            );
            SsaTransform::truncated_product(
                [&inputs[0][..], &inputs[1][..]],
                [&mut staged[1..=output_len]],
                active,
                [support; 2],
                [support],
                &plan,
                executor,
                &mut staged_scratch[1..=scratch_len],
                |prefixes, work| {
                    pointwise(prefixes, support, plan.pointwise_leaf_count(workers), work);
                },
            );
        }
        for result in [&fused, &staged] {
            assert_eq!(
                &result[1..=output_len],
                expected,
                "support={support}, active={active:?}, workers={workers}"
            );
            assert_eq!((result[0], result[output_len + 1]), (37, 37));
        }
        for arena in [&fused_scratch, &staged_scratch] {
            assert_eq!((arena[0], arena[scratch_len + 1]), (Limb::MAX, Limb::MAX));
        }
        assert_eq!(fused_scratch.as_ptr(), scratch_address);
    }
}
