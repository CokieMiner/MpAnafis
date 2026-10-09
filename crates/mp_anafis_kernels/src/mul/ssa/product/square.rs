//! Pointwise transform squaring and coefficient traversal.

#![expect(
    unsafe_code,
    reason = "Complete coefficient spans and admitted leaf arenas bound in-place squares and disjoint recursive worker partitions"
)]

use core::num::NonZeroUsize;

use core_anafis::{Executor, Limb};

use super::{
    DenseWorkspace, MulDispatch, PointwiseSquarePlan, PointwiseSquareStrategy, Residue, SsaPlan,
    SsaPointwise, SsaRing, SsaTransform, resolve_pointwise_leaves,
};

impl SsaPointwise {
    /// Squares every coefficient of a transformed matrix in place.
    ///
    /// # Safety
    /// `matrix` holds `transform_len` complete `SsaRing::coeff_limbs(mod_bits)`-limb
    /// coefficients. `leaf_budget` is the enclosing transform's admitted power
    /// of two. `sqr_scratch` covers that budget after reduction to the active
    /// prefix's largest power of two.
    /// If `ADMITTED_DENSE_LEAF` and the budget exceeds one, `transform_len` is
    /// a power of two at least two and the product grain is already admitted.
    pub unsafe fn pointwise_square_with_executor<
        D: MulDispatch,
        const ADMITTED_DENSE_LEAF: bool,
        E: Executor,
    >(
        matrix: &mut [Limb],
        transform_len: usize,
        leaf_budget: NonZeroUsize,
        plan: &PointwiseSquarePlan,
        executor: &E,
        sqr_scratch: &mut [Limb],
    ) {
        let mod_bits = plan.bits;
        let cl = SsaRing::coeff_limbs(mod_bits).get();
        let leaf_count = resolve_pointwise_leaves::<ADMITTED_DENSE_LEAF>(
            transform_len,
            leaf_budget,
            SsaPlan::basecase_product_cost(cl),
            executor.budget().get(),
        );
        if leaf_count > 1 {
            let needed_scratch = plan.scratch_len.get();
            // SAFETY: leaf_count <= leaf_budget, whose complete square workspace
            // product was checked at the enclosing transform admission.
            let required_scratch = unsafe { needed_scratch.unchecked_mul(leaf_count) };
            debug_assert!(
                sqr_scratch.len() >= required_scratch,
                "pointwise square scratch must be partitioned at the outer transform boundary"
            );
            // SAFETY: matrix and scratch are complete, coefficient-aligned partitions.
            unsafe {
                pointwise_square_parallel::<D, E>(
                    matrix,
                    transform_len,
                    mod_bits,
                    plan.strategy,
                    needed_scratch,
                    leaf_count,
                    sqr_scratch,
                    executor,
                );
            }
            return;
        }

        // SAFETY: the matrix contains transform_len complete coefficients;
        // sqr_scratch covers the selected sequential square strategy.
        unsafe {
            pointwise_square_sequential::<D>(
                matrix,
                transform_len,
                mod_bits,
                plan.strategy,
                sqr_scratch,
            );
        }
    }

    /// The squaring counterpart of special residue handling: `0^2 = 0` and `(-1)^2 = 1`.
    ///
    /// # Safety
    /// `dst` spans at least `cl` limbs and `cl` is non-zero.
    pub unsafe fn write_special_residue_square(
        dst: &mut [Limb],
        cl: usize,
        class: Residue,
    ) -> bool {
        if class == Residue::Ordinary {
            return false;
        }
        // SAFETY: cl>0 and dst spans cl limbs. Every special output writes its
        // low digit once and establishes the remaining zero data and guard.
        unsafe {
            *dst.get_unchecked_mut(0) = Limb::from(class == Residue::NegOne);
            dst.get_unchecked_mut(1..cl).fill(0);
        }
        true
    }
}

/// Executes pointwise squaring in disjoint coefficient ranges.
///
/// # Safety
/// The matrix contains `transform_len` complete coefficients. Recursive
/// splits occur only on coefficient boundaries; every leaf owns an independent
/// caller-provided scratch range before calling the shared sequential kernel.
#[expect(
    clippy::too_many_arguments,
    reason = "The recursive worker carries one immutable plan and one executor alongside the disjoint matrix ranges"
)]
unsafe fn pointwise_square_parallel<D: MulDispatch, E: Executor>(
    matrix: &mut [Limb],
    transform_len: usize,
    mod_bits: usize,
    strategy: PointwiseSquareStrategy,
    needed_scratch: usize,
    leaf_count: usize,
    scratch: &mut [Limb],
    executor: &E,
) {
    let cl = SsaRing::coeff_limbs(mod_bits).get();
    if leaf_count == 1 {
        debug_assert!(
            scratch.len() >= needed_scratch,
            "validated pointwise square leaf scratch must cover its workspace"
        );
        // SAFETY: the outer preparation proved one complete arena per leaf.
        let leaf_scratch = unsafe { scratch.get_unchecked_mut(..needed_scratch) };
        // SAFETY: this leaf is a complete coefficient-aligned matrix partition.
        unsafe {
            pointwise_square_sequential::<D>(
                matrix,
                transform_len,
                mod_bits,
                strategy,
                leaf_scratch,
            );
        }
        return;
    }

    let left_count = transform_len.div_euclid(2);
    let left_leaves = leaf_count >> 1;
    // SAFETY: matrix contains transform_len*cl limbs, and the checked arena
    // contains leaf_count workspaces. Both half partitions are bounded by them.
    let (right_count, (left_matrix, right_matrix), (left_scratch, right_scratch)) = unsafe {
        let left_limbs = left_count.unchecked_mul(cl);
        let left_scratch_len = needed_scratch.unchecked_mul(left_leaves);
        (
            transform_len.unchecked_sub(left_count),
            matrix.split_at_mut_unchecked(left_limbs),
            scratch.split_at_mut_unchecked(left_scratch_len),
        )
    };
    let ((), ()) = executor.join(
        || {
            // SAFETY: the first matrix range is disjoint and complete.
            unsafe {
                pointwise_square_parallel::<D, E>(
                    left_matrix,
                    left_count,
                    mod_bits,
                    strategy,
                    needed_scratch,
                    left_leaves,
                    left_scratch,
                    executor,
                );
            }
        },
        || {
            // SAFETY: the second matrix range is disjoint and complete.
            unsafe {
                pointwise_square_parallel::<D, E>(
                    right_matrix,
                    right_count,
                    mod_bits,
                    strategy,
                    needed_scratch,
                    left_leaves,
                    right_scratch,
                    executor,
                );
            }
        },
    );
}

/// Sequential loop for pointwise squaring over a contiguous chunk of coefficients.
///
/// # Safety
/// `matrix` holds `transform_len` complete `SsaRing::coeff_limbs(mod_bits)`-limb
/// coefficients and `sqr_scratch` covers the selected strategy's arena.
unsafe fn pointwise_square_sequential<D: MulDispatch>(
    matrix: &mut [Limb],
    transform_len: usize,
    mod_bits: usize,
    strategy: PointwiseSquareStrategy,
    sqr_scratch: &mut [Limb],
) {
    match strategy {
        PointwiseSquareStrategy::Basecase => {
            // SAFETY: basecase squaring operates on complete canonical slots.
            unsafe {
                pointwise_square_loop(
                    matrix,
                    transform_len,
                    mod_bits,
                    sqr_scratch,
                    |slot, arena| {
                        SsaPointwise::fermat_basecase_sqr_assign::<D>(slot, mod_bits, arena);
                    },
                );
            }
        }
        PointwiseSquareStrategy::Transform(plan) => {
            // SAFETY: nested transform squaring uses the complete sequential arena.
            unsafe {
                pointwise_square_loop(
                    matrix,
                    transform_len,
                    mod_bits,
                    sqr_scratch,
                    |slot, arena| {
                        DenseWorkspace::sqr_assign::<D>(plan, slot, arena);
                    },
                );
            }
        }
    }
}

/// Shared sequential normalization, special-residue guard, and square dispatch loop.
///
/// # Safety
/// `matrix` holds `transform_len` complete `SsaRing::coeff_limbs(mod_bits)` slots
/// and `sqr_scratch` covers the callback's arena.
unsafe fn pointwise_square_loop<S>(
    matrix: &mut [Limb],
    transform_len: usize,
    mod_bits: usize,
    sqr_scratch: &mut [Limb],
    mut square: S,
) where
    S: FnMut(&mut [Limb], &mut [Limb]),
{
    let cl = SsaRing::coeff_limbs(mod_bits).get();
    // SAFETY: the admitted positive ring has at least one data limb and its guard.
    let guard_index = unsafe { cl.unchecked_sub(1) };
    for index in 0..transform_len {
        // SAFETY: index is inside the complete coefficient matrix.
        let slot = unsafe { SsaTransform::coeff_mut(matrix, index, cl) };
        // SAFETY: slot and scratch are complete and disjoint. After normalization,
        // guard one denotes B^ml = -1 with all data zero; its square is 1.
        unsafe {
            if SsaRing::normalize(slot, mod_bits) {
                *slot.get_unchecked_mut(0) = 1;
                *slot.get_unchecked_mut(guard_index) = 0;
                continue;
            }
            if slot
                .get_unchecked(..guard_index)
                .iter()
                .all(|&limb| limb == 0)
            {
                continue;
            }
            square(slot, sqr_scratch);
        }
    }
}
