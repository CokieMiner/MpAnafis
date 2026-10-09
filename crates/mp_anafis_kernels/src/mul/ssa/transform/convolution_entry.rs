//! Prepared product, square, and paired-product convolution entry points.

#![expect(
    unsafe_code,
    reason = "Admitted coefficient plans establish complete disjoint matrices and per-worker arenas"
)]

use core_anafis::{Executor, Limb};

use super::{
    Convolution, MulDispatch, PointwiseMulPlan, PointwiseSquarePlan, SsaPointwise, SsaTransform,
};

impl SsaTransform {
    /// Completes matched forward, product, and inverse subtrees.
    ///
    /// # Safety
    /// Both matrices contain `transform_len` complete semi-normalized
    /// coefficients in the plan's ring. The length is a power of two at least
    /// four, `root_shift` defines its root, and `arena` holds at least
    /// `plan.scratch_len` initialized limbs. All buffers are disjoint.
    pub unsafe fn convolve_subtrees<D: MulDispatch, E: Executor>(
        left: &mut [Limb],
        right: &mut [Limb],
        transform_len: usize,
        root_shift: usize,
        plan: &PointwiseMulPlan,
        executor: &E,
        arena: &mut [Limb],
    ) {
        // SAFETY: the admitted ring and complete arena satisfy the workspace
        // constructor; its fixed arity accounts for both live matrices.
        let (convolution, active_workers) = unsafe {
            Convolution::new::<2>(
                plan.bits,
                plan.scratch_len,
                executor.budget(),
                arena.len(),
                transform_len,
            )
        };
        // SAFETY: the matrices contain the admitted transform and the prepared
        // strategy matches every leaf's ring. Each retained pointwise worker
        // has one complete private arena after the resident forward transforms.
        // The convolution admits the leaf grain from its cached product cost.
        unsafe {
            convolution.run::<2, 1, E, _>(
                [left, right],
                transform_len,
                root_shift,
                active_workers,
                executor,
                arena,
                &|[leaf_left, leaf_right], len, leaf_budget, leaf_work| {
                    SsaPointwise::pointwise_multiply_with_executor::<D, true, _>(
                        leaf_left,
                        leaf_right,
                        len,
                        leaf_budget,
                        plan,
                        executor,
                        leaf_work,
                    );
                },
            );
        }
    }

    /// Completes matched forward, square, and inverse subtrees.
    ///
    /// # Safety
    /// The matrix contains a complete semi-normalized power-of-two transform
    /// of length at least four in the plan's ring for `root_shift`. The disjoint
    /// initialized `arena` holds at least `plan.scratch_len` limbs.
    pub unsafe fn convolve_square_subtrees<D: MulDispatch, E: Executor>(
        matrix: &mut [Limb],
        transform_len: usize,
        root_shift: usize,
        plan: &PointwiseSquarePlan,
        executor: &E,
        arena: &mut [Limb],
    ) {
        // SAFETY: the admitted ring and complete square arena satisfy the
        // workspace constructor with one live input matrix.
        let (convolution, active_workers) = unsafe {
            Convolution::new::<1>(
                plan.bits,
                plan.scratch_len,
                executor.budget(),
                arena.len(),
                transform_len,
            )
        };
        // SAFETY: the complete matrix, retained square strategy, and private
        // per-worker partitions describe the same coefficient ring. Leaf grain
        // is admitted once from the convolution's cached product cost.
        unsafe {
            convolution.run::<1, 1, E, _>(
                [matrix],
                transform_len,
                root_shift,
                active_workers,
                executor,
                arena,
                &|[leaf_matrix], len, leaf_budget, leaf_work| {
                    SsaPointwise::pointwise_square_with_executor::<D, true, _>(
                        leaf_matrix,
                        len,
                        leaf_budget,
                        plan,
                        executor,
                        leaf_work,
                    );
                },
            );
        }
    }

    /// Completes three forwards, two shared products, and two inverses.
    ///
    /// # Safety
    /// The disjoint matrices contain complete semi-normalized power-of-two
    /// transforms of length at least four in the plan's ring for `root_shift`.
    /// The disjoint initialized `arena` holds at least `plan.scratch_len` limbs.
    pub unsafe fn convolve_pair_subtrees<D: MulDispatch, E: Executor>(
        matrices: [&mut [Limb]; 3],
        transform_len: usize,
        root_shift: usize,
        plan: &PointwiseMulPlan,
        executor: &E,
        arena: &mut [Limb],
    ) {
        // SAFETY: the admitted ring and complete product arena satisfy the
        // workspace constructor with three live input matrices.
        let (convolution, active_workers) = unsafe {
            Convolution::new::<3>(
                plan.bits,
                plan.scratch_len,
                executor.budget(),
                arena.len(),
                transform_len,
            )
        };
        // SAFETY: the matrices and shared product strategy have matching ring
        // dimensions. Leaf partitions are disjoint and retain complete arenas;
        // their admitted grain accounts for both products of each coefficient.
        unsafe {
            convolution.run::<3, 2, E, _>(
                matrices,
                transform_len,
                root_shift,
                active_workers,
                executor,
                arena,
                &|[leaf_a, leaf_b, leaf_x], len, leaf_budget, leaf_work| {
                    SsaPointwise::pointwise_multiply_pair_with_executor::<D, true, _>(
                        [leaf_a, leaf_b, leaf_x],
                        len,
                        leaf_budget,
                        plan,
                        executor,
                        leaf_work,
                    );
                },
            );
        }
    }
}
