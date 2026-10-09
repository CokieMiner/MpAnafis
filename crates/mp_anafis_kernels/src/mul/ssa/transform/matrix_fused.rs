//! Row fusion of forward TFT, pointwise product, and inverse TFT.
//!
//! Each complete row finishes its multiplication or square before the column
//! inverse, retaining one private execution arena.

#![expect(
    unsafe_code,
    reason = "The accepted plan bounds complete matrix partitions, row supports, and private execution arenas"
)]

use core::{array, mem::take, num::NonZeroUsize};

use core_anafis::{Executor, Limb, Sequential};

use super::{
    CoefficientView, FftPlan, LimbOutput, SsaCoefficients, SsaPlan, SsaTransform,
    TruncatedTransform,
};

/// Geometry and workspace bounds shared by every complete-row batch.
struct FusedRows<'plan, const INPUTS: usize, P> {
    width: NonZeroUsize,
    row_root: usize,
    supports: [usize; INPUTS],
    row_limbs: usize,
    row_work: usize,
    minimum_scratch: usize,
    plan: &'plan FftPlan,
    transform: &'plan TruncatedTransform,
    pointwise: &'plan P,
}

impl SsaTransform {
    /// Executes row-wise fused matrix multiplication or squaring.
    ///
    /// INPUTS is two for multiplication and one for squaring. The callback
    /// overwrites the first spectrum with the result, using one coefficient
    /// arena per requested leaf. Complete rows request one leaf; the partial
    /// frequency row may use the enclosing plan's parallel leaf budget.
    ///
    /// # Safety
    /// Input supports are nonempty and within K=`plan.transform_len`, K>=4,
    /// and K/2<support<K. The result polynomial is zero above support.
    /// Transform and plan have identical coefficient, ring, and root geometry.
    /// Scratch covers the operation's executor-sized plan, including at least
    /// `minimum_scratch>=inner_cl` limbs per coefficient leaf. All buffers are
    /// disjoint. The destination holds the complete guarded ring coefficient
    /// or the proven exact product. The callback accepts these ring spectra
    /// and budgets, and runs nested coefficient operations sequentially.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Fused matrix execution binds input staging, column support, row products, partial frequencies, and reconstruction"
    )]
    pub unsafe fn fused_matrix_truncated_product<const INPUTS: usize, E, P>(
        inputs: [&[Limb]; INPUTS],
        dst: &mut [impl LimbOutput],
        active: [usize; INPUTS],
        support: usize,
        plan: &FftPlan,
        transform: &TruncatedTransform,
        minimum_scratch: usize,
        executor: &E,
        scratch: &mut [Limb],
        pointwise: P,
    ) where
        E: Executor,
        P: Fn([&mut [Limb]; INPUTS], usize, NonZeroUsize, &mut [Limb]) + Sync,
    {
        let cl = plan.inner_cl.get();
        {
            // SAFETY: the operation reserves INPUTS complete matrices followed
            // by its reusable staging, coefficient, and reconstruction arena.
            let (matrix_storage, work) = unsafe {
                scratch.split_at_mut_unchecked(plan.mat_limbs.get().unchecked_mul(INPUTS))
            };
            // SAFETY: K>=4 and its representable K*cl span bounds 4*cl.
            let minimum_fork = unsafe { cl.unchecked_mul(4) };
            if INPUTS == 2 && executor.budget().get() > 1 && work.len() >= minimum_fork {
                // SAFETY: this multiplication has two full matrices and
                // metadata entries. Each prefix is <=K*cl and each half
                // arena retains the two coefficients needed for staging.
                let (
                    first_matrix,
                    second_matrix,
                    first_input,
                    second_input,
                    first_count,
                    second_count,
                ) = unsafe {
                    let (first, second) =
                        matrix_storage.split_at_mut_unchecked(plan.mat_limbs.get());
                    let first_count = *active.get_unchecked(0);
                    let second_count = *active.get_unchecked(1);
                    (
                        first.get_unchecked_mut(..first_count.unchecked_mul(cl)),
                        second.get_unchecked_mut(..second_count.unchecked_mul(cl)),
                        *inputs.get_unchecked(0),
                        *inputs.get_unchecked(1),
                        first_count,
                        second_count,
                    )
                };
                let (first_work, second_work) = work.split_at_mut(work.len() >> 1);
                let ((), ()) = executor.join(
                    // SAFETY: the first complete input prefix and its private
                    // staging arena are disjoint from the second closure.
                    || unsafe {
                        SsaCoefficients::split_twisted_with_executor(
                            first_input,
                            first_matrix,
                            first_count,
                            plan.chunk_bits,
                            plan.inner_cl,
                            plan.periods,
                            plan.twist_step_half,
                            executor,
                            first_work,
                        );
                    },
                    // SAFETY: the second closure owns the remaining input
                    // prefix and the disjoint second staging arena.
                    || unsafe {
                        SsaCoefficients::split_twisted_with_executor(
                            second_input,
                            second_matrix,
                            second_count,
                            plan.chunk_bits,
                            plan.inner_cl,
                            plan.periods,
                            plan.twist_step_half,
                            executor,
                            second_work,
                        );
                    },
                );
            } else {
                for ((matrix, input), count) in matrix_storage
                    .chunks_exact_mut(plan.mat_limbs.get())
                    .zip(inputs)
                    .zip(active)
                {
                    // SAFETY: count<=K bounds this complete input prefix.
                    // Staging initializes it before any column reads, using
                    // the disjoint arena after every complete matrix.
                    unsafe {
                        SsaCoefficients::split_twisted_with_executor(
                            input,
                            matrix.get_unchecked_mut(..count.unchecked_mul(cl)),
                            count,
                            plan.chunk_bits,
                            plan.inner_cl,
                            plan.periods,
                            plan.twist_step_half,
                            executor,
                            work,
                        );
                    }
                }
            }
            let mut remaining = matrix_storage;
            let mut matrices: [&mut [Limb]; INPUTS] = array::from_fn(|_| {
                // SAFETY: INPUTS complete spans are consumed exactly INPUTS
                // times. Each returned matrix has one exclusive owner.
                let (matrix, tail) =
                    unsafe { take(&mut remaining).split_at_mut_unchecked(plan.mat_limbs.get()) };
                remaining = tail;
                matrix
            });
            let mut counts = active.into_iter();
            let columns = matrices.each_mut().map(|matrix| {
                // SAFETY: metadata and matrix arrays have identical arity;
                // staging established each declared active prefix. The same
                // output support gives identical row geometry for every input.
                unsafe {
                    transform.matrix_forward_columns(
                        &mut CoefficientView::new(matrix, plan.transform_len, plan.inner_cl),
                        plan.twist_step_half,
                        0,
                        counts.next().unwrap_unchecked(),
                        support,
                        executor,
                        work,
                    )
                }
            });
            // SAFETY: INPUTS is one or two, so the first geometry exists.
            let &(width, row_root, _, _, n1, n2) = unsafe { columns.get_unchecked(0) };
            let supports = columns.map(|(_, _, _, count, _, _)| count);
            // SAFETY: K>=4 gives width<=K/2<support, hence n1>0. Both the
            // row span and complete-row prefix are bounded by K*cl. Columns
            // initialized exactly the row supports read below.
            unsafe {
                let row_limbs = width.get().unchecked_mul(cl);
                let complete_limbs = n1.unchecked_mul(row_limbs);
                let rows = FusedRows {
                    width,
                    row_root,
                    supports,
                    row_limbs,
                    row_work: width
                        .get()
                        .saturating_mul(SsaPlan::basecase_product_cost(cl)),
                    minimum_scratch,
                    plan,
                    transform,
                    pointwise: &pointwise,
                };
                rows.run(
                    NonZeroUsize::new_unchecked(n1),
                    matrices
                        .each_mut()
                        .map(|matrix| matrix.get_unchecked_mut(..complete_limbs)),
                    executor,
                    work,
                );
            }
            if n2 != 0 {
                // SAFETY: n2>0 gives an existing partial row n1. Its complete
                // spans fit K*cl and carry the column-established supports.
                let mut partial = unsafe {
                    let row_limbs = width.get().unchecked_mul(cl);
                    let start = n1.unchecked_mul(row_limbs);
                    let end = start.unchecked_add(row_limbs);
                    matrices
                        .each_mut()
                        .map(|matrix| matrix.get_unchecked_mut(start..end))
                };
                for (row, count) in partial.iter_mut().zip(supports) {
                    // SAFETY: each disjoint complete row has the shared
                    // primitive root and its established column support.
                    unsafe {
                        transform.matrix_forward(
                            CoefficientView::new(row, width.get(), plan.inner_cl),
                            row_root,
                            0,
                            count,
                            n2,
                            executor,
                            work,
                        );
                    }
                }
                // SAFETY: n2<=width bounds every initialized frequency prefix.
                let prefixes =
                    unsafe { partial.map(|row| row.get_unchecked_mut(..n2.unchecked_mul(cl))) };
                pointwise(
                    prefixes,
                    n2,
                    plan.pointwise_leaf_count(executor.budget().get()),
                    work,
                );
            }
            // SAFETY: the callback inverted each complete output row and
            // established n2 product frequencies in its partial row. Its
            // zero time tail permits the remaining mixed-coordinate inverse.
            unsafe {
                transform.matrix_inverse_columns_and_partial(
                    &mut CoefficientView::new(
                        matrices.get_unchecked_mut(0),
                        plan.transform_len,
                        plan.inner_cl,
                    ),
                    plan.twist_step_half,
                    0,
                    support,
                    support,
                    false,
                    executor,
                    work,
                );
            }
        }
        // SAFETY: row and input borrows ended. The first result matrix remains
        // live; every consumed matrix joins the reconstruction arena.
        let (matrix, after_matrix) =
            unsafe { scratch.split_at_mut_unchecked(plan.mat_limbs.get()) };
        // SAFETY: parallel_slots<=K bounds the twiddle prefix. Both operation
        // plans reserve the remaining reconstruction accumulator.
        let (twiddle, reconstruction) = unsafe {
            let twiddle_len = cl.unchecked_mul(plan.parallel_slots(executor.budget().get()));
            after_matrix.split_at_mut_unchecked(twiddle_len)
        };
        // SAFETY: the inverse established support complete K-scaled
        // coefficients. The plan proves their magnitude bounds and provides
        // disjoint inverse-twist and accumulator arenas for the admitted output.
        unsafe {
            SsaCoefficients::reconstruct(
                matrix.get_unchecked_mut(..support.unchecked_mul(cl)),
                plan.transform_len,
                plan.chunk_bits,
                plan.inner_bits,
                plan.modulus_bits,
                dst,
                reconstruction,
                Some((plan.inverse_twist(), twiddle)),
                executor,
            );
        }
    }
}

impl<const INPUTS: usize, P> FusedRows<'_, INPUTS, P>
where
    P: Fn([&mut [Limb]; INPUTS], usize, NonZeroUsize, &mut [Limb]) + Sync,
{
    /// Partitions independent complete rows and their private execution arenas.
    ///
    /// # Safety
    /// Every disjoint matrix has exactly `row_count` complete rows with the
    /// declared supports. Scratch contains at least `minimum_scratch` limbs.
    unsafe fn run<E: Executor>(
        &self,
        row_count: NonZeroUsize,
        mut matrices: [&mut [Limb]; INPUTS],
        executor: &E,
        scratch: &mut [Limb],
    ) {
        let count = row_count.get();
        let has_scratch = (scratch.len() >> 1) >= self.minimum_scratch;
        if count > 1
            && SsaTransform::has_parallel_work(count, self.row_work, executor.budget().get())
            && has_scratch
        {
            let half = count >> 1;
            // SAFETY: count>1 gives two positive row shares. Matrix extents
            // bound the split; each lower owner replaces its original span
            // before the disjoint upper span is returned.
            let (upper, left_count, right_count) = unsafe {
                let offset = half.unchecked_mul(self.row_limbs);
                (
                    matrices.each_mut().map(|matrix| {
                        let (lower, upper) = take(matrix).split_at_mut_unchecked(offset);
                        *matrix = lower;
                        upper
                    }),
                    NonZeroUsize::new_unchecked(half),
                    NonZeroUsize::new_unchecked(count.unchecked_sub(half)),
                )
            };
            let (first_work, second_work) = scratch.split_at_mut(scratch.len() >> 1);
            let ((), ()) = executor.join(
                // SAFETY: lower rows and their complete arena are disjoint
                // from the upper rows and second arena.
                || unsafe {
                    self.run(left_count, matrices, executor, first_work);
                },
                // SAFETY: upper rows and their complete arena are disjoint
                // from the lower closure's matrix and scratch owners.
                || unsafe {
                    self.run(right_count, upper, executor, second_work);
                },
            );
            return;
        }
        for index in 0..count {
            // SAFETY: each matrix contains count*row_limbs initialized limbs.
            // This complete row borrow ends before the next iteration.
            let mut rows = unsafe {
                let start = index.unchecked_mul(self.row_limbs);
                let end = start.unchecked_add(self.row_limbs);
                matrices
                    .each_mut()
                    .map(|matrix| matrix.get_unchecked_mut(start..end))
            };
            for (row, support) in rows.iter_mut().zip(self.supports) {
                // SAFETY: the complete row has its declared support and root.
                // Its transform uses one private coefficient arena.
                unsafe {
                    self.transform.matrix_forward(
                        CoefficientView::new(row, self.width.get(), self.plan.inner_cl),
                        self.row_root,
                        0,
                        support,
                        self.width.get(),
                        &Sequential::new(),
                        scratch,
                    );
                }
            }
            (self.pointwise)(
                rows.each_mut().map(|row| &mut **row),
                self.width.get(),
                NonZeroUsize::MIN,
                scratch,
            );
            // SAFETY: the callback establishes every frequency in the first
            // complete row. One leaf fits minimum_scratch; inversion reuses
            // that arena only after all coefficient operations have completed.
            unsafe {
                self.transform.matrix_inverse(
                    CoefficientView::new(
                        rows.get_unchecked_mut(0),
                        self.width.get(),
                        self.plan.inner_cl,
                    ),
                    self.row_root,
                    0,
                    self.width.get(),
                    self.width.get(),
                    false,
                    &Sequential::new(),
                    scratch,
                );
            }
        }
    }
}
