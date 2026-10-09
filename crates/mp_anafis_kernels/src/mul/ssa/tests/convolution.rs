//! Fused convolution subtrees and ring drivers against staged and scalar oracles.

#![expect(
    unsafe_code,
    reason = "Complete canonical matrices, primitive roots, and operation-sized private arenas satisfy each convolution and transform contract"
)]

use core::mem::size_of;

use crate::arch::ArchKernels;

use super::{
    transform::{Convolution, TransformContext},
    *,
};

const CACHE_BLOCK_BYTES: usize = 32 * 1024;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(if cfg!(miri) { 2 } else { 16 }))]

    #[test]
    fn fused_subtrees_match_staged_products_squares_and_shared_spectra(seed in any::<Limb>()) {
        for &len in if cfg!(miri) { &[4_usize, 16][..] } else { &[4_usize, 16, 1024][..] } {
            let bits = if len == 1024 { 8192 } else { 512 };
            let cl = SsaRing::coeff_limbs(bits).get();
            let root = bits.checked_mul(2).expect("period fits").div_euclid(len);
            let product = PointwiseMulPlan::try_new::<TestMulDispatch>(bits).expect("valid mul plan");
            let square = PointwiseSquarePlan::try_new::<TestMulDispatch>(bits).expect("valid sqr plan");
            let sequential = Sequential::new();
            let ctx = TransformContext::new(bits, ArchKernels::selected_add_sub_from_limbs_unchecked(), &sequential);
            let inputs = [matrix(len, cl, seed ^ 0x1111), matrix(len, cl, seed ^ 0x2222), matrix(len, cl, seed ^ 0x3333)];
            let mut staged = inputs.clone();
            let mut recursive = inputs.first().expect("three matrices").clone();
            let work_len = len.checked_mul(cl).and_then(|n| n.checked_mul(6)).expect("arena fits").max(product.scratch_len.get()).max(square.scratch_len.get());
            let mut work = vec![Limb::MAX; work_len];
            // SAFETY: matrices contain len complete canonical coefficients,
            // root*len=2*bits, and work covers either retained leaf strategy.
            unsafe {
                SsaTransform::fft_recursive_dif_with_executor(&mut recursive, len, root, &mut work, len, &ctx);
                for input in &mut staged {
                    SsaTransform::fft_in_place_with_executor(input, len, root, bits, false, len, &Sequential::new(), &mut work);
                }
            }
            prop_assert_eq!(&recursive, staged.first().expect("first matrix"));
            let [mut expected_a, mut expected_b, mut spectrum] = staged;
            let mut expected_square = recursive;
            let [mut fused_a, mut fused_b, mut fused_x] = inputs.clone();
            let mut fused_product = inputs.first().expect("first matrix").clone();
            let mut product_right = inputs.get(2).expect("shared matrix").clone();
            let mut fused_square = inputs.first().expect("first matrix").clone();
            let executor = CountingExecutor::default();
            // SAFETY: the staged matrices establish every requested frequency;
            // each fused call receives complete independent canonical matrices
            // and a private arena reused only after the preceding call returns.
            unsafe {
                SsaPointwise::pointwise_multiply_with_executor::<TestMulDispatch, false, _>(&mut expected_a, &mut spectrum, len, NonZeroUsize::MIN, &product, &Sequential::new(), &mut work);
                SsaPointwise::pointwise_multiply_with_executor::<TestMulDispatch, false, _>(&mut expected_b, &mut spectrum, len, NonZeroUsize::MIN, &product, &Sequential::new(), &mut work);
                SsaPointwise::pointwise_square_with_executor::<TestMulDispatch, false, _>(&mut expected_square, len, NonZeroUsize::MIN, &square, &Sequential::new(), &mut work);
                for output in [&mut expected_a, &mut expected_b] {
                    SsaTransform::fft_in_place_with_executor(output, len, root, bits, true, len, &Sequential::new(), &mut work);
                }
                SsaTransform::fft_recursive_dit_with_executor(&mut expected_square, len, root, &mut work, len, &ctx);
                SsaTransform::convolve_subtrees::<TestMulDispatch, _>(&mut fused_product, &mut product_right, len, root, &product, &executor, &mut work);
                SsaTransform::convolve_square_subtrees::<TestMulDispatch, _>(&mut fused_square, len, root, &square, &executor, &mut work);
                SsaTransform::convolve_pair_subtrees::<TestMulDispatch, _>([&mut fused_a, &mut fused_b, &mut fused_x], len, root, &product, &executor, &mut work);
            }
            prop_assert_eq!(&fused_product, &expected_a);
            prop_assert_eq!(&fused_square, &expected_square);
            prop_assert_eq!(fused_a, expected_a);
            prop_assert_eq!(fused_b, expected_b);
            prop_assert_eq!(fused_x, spectrum);
        }
    }

    #[test]
    fn complete_ring_drivers_match_scalar_products_with_exact_dirty_arenas(seed in any::<Limb>()) {
        check_drivers(seed, &Sequential::new());
        check_drivers(seed, &CountingExecutor::default());
        let single_worker = OneSlotCountingExecutor::default();
        check_drivers(seed, &single_worker);
        prop_assert_eq!(single_worker.joins.load(Ordering::Relaxed), 0);
    }
}

#[test]
fn coefficient_products_retain_workers_below_the_linear_stage_grain() {
    let bits = LIMB_BITS.checked_mul(15).expect("small test ring");
    let cl = SsaRing::coeff_limbs(bits).get();
    let len = 8;
    let root = bits.checked_mul(2).expect("period fits").div_euclid(len);
    let plan = PointwiseMulPlan::try_new::<TestMulDispatch>(bits).expect("valid mul plan");
    let arena_unit = plan.scratch_len.get();
    let mut work = vec![Limb::MAX; arena_unit.checked_mul(2).expect("two leaf arenas")];
    let mut actual = matrix(len, cl, 17);
    let mut right = matrix(len, cl, 29);
    let mut expected = actual.clone();
    let mut expected_right = right.clone();
    let executor = CountingExecutor::default();
    // SAFETY: both pairs contain complete canonical coefficients, len divides
    // the ring period, and two exact private coefficient arenas cover both
    // staged and fused execution. The reference uses one worker per phase.
    unsafe {
        for input in [&mut expected, &mut expected_right] {
            SsaTransform::fft_in_place_with_executor(
                input,
                len,
                root,
                bits,
                false,
                len,
                &Sequential::new(),
                &mut work,
            );
        }
        SsaPointwise::pointwise_multiply_with_executor::<TestMulDispatch, false, _>(
            &mut expected,
            &mut expected_right,
            len,
            NonZeroUsize::MIN,
            &plan,
            &Sequential::new(),
            &mut work,
        );
        SsaTransform::fft_in_place_with_executor(
            &mut expected,
            len,
            root,
            bits,
            true,
            len,
            &Sequential::new(),
            &mut work,
        );
        SsaTransform::convolve_subtrees::<TestMulDispatch, _>(
            &mut actual,
            &mut right,
            len,
            root,
            &plan,
            &executor,
            &mut work,
        );
    }
    assert_eq!(actual, expected);
    // A short subtree can admit coefficient products while rejecting the
    // linear butterfly pass. In that shape, the retained worker share must fork.
    let linear = SsaTransform::should_parallelize(len >> 1, cl, cl, arena_unit, 2);
    let products = SsaTransform::should_parallelize(
        len >> 1,
        SsaPlan::basecase_product_cost(cl),
        cl,
        arena_unit,
        2,
    );
    if products && !linear {
        assert!(executor.joins.load(Ordering::Relaxed) > 0);
    }
}

#[test]
fn cache_leaves_retain_pointwise_workers_with_exact_arenas() {
    let bits = LIMB_BITS.checked_mul(15).expect("small test ring");
    let cl = SsaRing::coeff_limbs(bits).get();
    let len = 4;
    let root = bits.checked_mul(2).expect("period fits").div_euclid(len);
    let product = PointwiseMulPlan::try_new::<TestMulDispatch>(bits).expect("valid mul plan");
    let square = PointwiseSquarePlan::try_new::<TestMulDispatch>(bits).expect("valid sqr plan");
    let width = len.checked_mul(cl).expect("four complete coefficients");
    let mut inputs = [vec![0; width], vec![0; width], vec![0; width]];
    for (input, scalar) in inputs.iter_mut().zip([1, 2, 3]) {
        *input.first_mut().expect("constant coefficient") = scalar;
    }
    // Constant inputs have constant spectra. The unscaled inverse multiplies
    // their constant product by len and leaves every other coefficient zero.
    let mut expected_product = vec![0; width];
    *expected_product.first_mut().expect("constant product") =
        len.checked_mul(3).expect("small product");
    let mut expected_square = vec![0; width];
    *expected_square.first_mut().expect("constant square") = len;
    let mut expected_pair = vec![0; width];
    *expected_pair.first_mut().expect("paired product") =
        len.checked_mul(6).expect("small product");
    for workers in [1_usize, 2, 3, 4, 5, 8] {
        for operation in 0..3 {
            let arena_unit = if operation == 1 {
                square.scratch_len
            } else {
                product.scratch_len
            };
            let arena_len = arena_unit
                .get()
                .checked_mul(workers)
                .expect("worker arenas fit");
            let mut guarded = vec![Limb::MAX; arena_len.checked_add(2).expect("canaries fit")];
            let work = guarded.get_mut(1..=arena_len).expect("exact arenas");
            let [mut actual_a, mut actual_b, mut shared] = inputs.clone();
            let executor = CountingExecutor::default();
            // SAFETY: the independent matrices contain complete canonical
            // transforms. The interior arena supplies exactly workers complete
            // strategies; neither boundary canary belongs to the arena.
            unsafe {
                match operation {
                    0 => SsaTransform::convolve_subtrees::<TestMulDispatch, _>(
                        &mut actual_a,
                        &mut shared,
                        len,
                        root,
                        &product,
                        &executor,
                        work,
                    ),
                    1 => SsaTransform::convolve_square_subtrees::<TestMulDispatch, _>(
                        &mut actual_a,
                        len,
                        root,
                        &square,
                        &executor,
                        work,
                    ),
                    _ => SsaTransform::convolve_pair_subtrees::<TestMulDispatch, _>(
                        [&mut actual_a, &mut actual_b, &mut shared],
                        len,
                        root,
                        &product,
                        &executor,
                        work,
                    ),
                }
            }
            assert_eq!(
                &actual_a,
                if operation == 1 {
                    &expected_square
                } else {
                    &expected_product
                }
            );
            if operation == 2 {
                assert_eq!(actual_b, expected_pair);
                for coefficient in shared.chunks_exact(cl) {
                    assert_eq!(coefficient.first(), Some(&3));
                    assert!(
                        coefficient.iter().skip(1).all(|word| *word == 0),
                        "the shared spectrum stays canonical"
                    );
                }
            }
            let joins = executor.joins.load(Ordering::Relaxed);
            if workers == 1 {
                assert_eq!(joins, 0);
            } else {
                assert!(
                    joins > 0,
                    "resident coefficient products retain their worker budget"
                );
                assert!(
                    joins < workers,
                    "pointwise forks stay within the reserved arenas"
                );
            }
            assert_eq!(guarded.first(), Some(&Limb::MAX));
            assert_eq!(guarded.last(), Some(&Limb::MAX));
        }
    }
}

#[test]
fn coefficient_arena_capacity_does_not_fragment_resident_transforms() {
    let bits = 512;
    let len = 64;
    let cl = SsaRing::coeff_limbs(bits).get();
    let root = bits.checked_mul(2).expect("period fits").div_euclid(len);
    let plan = PointwiseMulPlan::try_new::<TestMulDispatch>(bits).expect("valid mul plan");
    let cache_limbs = CACHE_BLOCK_BYTES.div_euclid(size_of::<Limb>());
    let work_len = NonZeroUsize::new(
        cache_limbs
            .checked_add(plan.scratch_len.get())
            .expect("oversized arena fits"),
    )
    .expect("positive arena");
    let mut work = vec![Limb::MAX; work_len.get()];
    let inputs = [matrix(len, cl, 17), matrix(len, cl, 29)];
    let [mut actual, mut right] = inputs.clone();
    let [mut expected, mut expected_right] = inputs;
    let leaves = AtomicUsize::new(0);
    // SAFETY: both complete canonical matrices share the admitted ring and
    // primitive root. The initialized arena covers the declared work_len and
    // the product plan; transforms require only one staging coefficient.
    unsafe {
        let (convolution, workers) =
            Convolution::new::<2>(bits, work_len, NonZeroUsize::MIN, work.len(), len);
        convolution.run::<2, 1, _, _>(
            [&mut actual, &mut right],
            len,
            root,
            workers,
            &Sequential::new(),
            &mut work,
            &|[left, rhs], leaf_len, leaf_budget, leaf_work| {
                let _ = leaves.fetch_add(1, Ordering::Relaxed);
                SsaPointwise::pointwise_multiply_with_executor::<TestMulDispatch, true, _>(
                    left,
                    rhs,
                    leaf_len,
                    leaf_budget,
                    &plan,
                    &Sequential::new(),
                    leaf_work,
                );
            },
        );
        for input in [&mut expected, &mut expected_right] {
            SsaTransform::fft_in_place_with_executor(
                input,
                len,
                root,
                bits,
                false,
                len,
                &Sequential::new(),
                &mut work,
            );
        }
        SsaPointwise::pointwise_multiply_with_executor::<TestMulDispatch, false, _>(
            &mut expected,
            &mut expected_right,
            len,
            NonZeroUsize::MIN,
            &plan,
            &Sequential::new(),
            &mut work,
        );
        SsaTransform::fft_in_place_with_executor(
            &mut expected,
            len,
            root,
            bits,
            true,
            len,
            &Sequential::new(),
            &mut work,
        );
    }
    assert_eq!(actual, expected);
    assert_eq!(
        leaves.load(Ordering::Relaxed),
        1,
        "product arena capacity does not reduce the transform leaf"
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "Fixture compares product, square, and pair drivers against basecase oracles across dirty runs"
)]
fn check_drivers<E: Executor>(seed: Limb, executor: &E) {
    let bits = 512;
    let cl = SsaRing::coeff_limbs(bits).get();
    let left = matrix(1, cl, seed ^ 0xDDDD);
    let right = matrix(1, cl, seed ^ 0xEEEE);
    let shared = matrix(1, cl, seed ^ 0xCCCC);
    let workers = executor.budget().get();
    let product_plan = FftPlan::new::<TestMulDispatch>(bits).expect("valid product plan");
    let square_plan = FftPlan::new_for_square::<TestMulDispatch>(bits).expect("valid square plan");
    let pair_plan = FftPlan::new_for_pair::<TestMulDispatch>(bits).expect("valid pair plan");
    let mut product_work = vec![
        Limb::MAX;
        product_plan
            .transform_mul_scratch::<TestMulDispatch>(workers)
            .expect("mul scratch")
    ];
    let mut square_work = vec![
        Limb::MAX;
        square_plan
            .transform_sqr_scratch::<TestMulDispatch>(workers)
            .expect("sqr scratch")
    ];
    let mut pair_work = vec![
        Limb::MAX;
        pair_plan
            .transform_mul_two_by_one_scratch::<TestMulDispatch>(workers)
            .expect("pair scratch")
    ];
    let mut oracle_work = vec![
        Limb::MAX;
        SsaPointwise::fermat_basecase_scratch_len::<TestMulDispatch>(bits)
            .expect("basecase scratch")
    ];
    let mut actual = vec![Limb::MAX; cl];
    let mut paired = vec![Limb::MAX; cl];
    let mut expected = vec![0; cl];
    let mut expected_pair = vec![0; cl];
    for _ in 0..2 {
        product_work.fill(Limb::MAX);
        square_work.fill(Limb::MAX);
        pair_work.fill(Limb::MAX);
        // SAFETY: complete canonical coefficients, disjoint outputs, and exact planned arenas.
        unsafe {
            SsaTransform::fft_mul_mod_slices_with_executor::<TestMulDispatch, _>(
                &mut actual,
                &left,
                &right,
                bits,
                None,
                true,
                Some(product_plan),
                executor,
                &mut product_work,
            );
            SsaPointwise::fermat_basecase_mul_into::<TestMulDispatch>(
                &mut expected,
                &left,
                &right,
                bits,
                &mut oracle_work,
            );
            assert_eq!(actual, expected);
            SsaTransform::fft_sqr_mod_slices_with_executor::<TestMulDispatch, _>(
                &mut actual,
                &left,
                bits,
                true,
                Some(square_plan),
                executor,
                &mut square_work,
            );
            SsaPointwise::fermat_basecase_sqr_into::<TestMulDispatch>(
                &mut expected,
                &left,
                bits,
                &mut oracle_work,
            );
            assert_eq!(actual, expected);
            SsaTransform::fft_mul_two_by_one_mod_slices_with_executor::<TestMulDispatch, _>(
                &mut actual,
                &mut paired,
                &left,
                &right,
                &shared,
                bits,
                None,
                true,
                Some(pair_plan),
                executor,
                &mut pair_work,
            );
            SsaPointwise::fermat_basecase_mul_into::<TestMulDispatch>(
                &mut expected,
                &left,
                &shared,
                bits,
                &mut oracle_work,
            );
            SsaPointwise::fermat_basecase_mul_into::<TestMulDispatch>(
                &mut expected_pair,
                &right,
                &shared,
                bits,
                &mut oracle_work,
            );
        }
        assert_eq!(actual, expected);
        assert_eq!(paired, expected_pair);
    }
}

fn matrix(len: usize, cl: usize, seed: Limb) -> Vec<Limb> {
    let mut values = vec![0; len.checked_mul(cl).expect("matrix fits")];
    let mut state = seed;
    for coefficient in values.chunks_exact_mut(cl) {
        for word in coefficient
            .iter_mut()
            .take(cl.checked_sub(1).expect("guarded width"))
        {
            state = state.wrapping_mul(33).wrapping_add(7);
            *word = state;
        }
    }
    *values.first_mut().expect("nonempty matrix") |= 1;
    values
}
