//! Dense convolution with input borrows ending before reconstruction.

#![expect(
    unsafe_code,
    reason = "Retained operation plans bound staging, convolution, and reconstruction partitions with explicit phase lifetimes"
)]

use core_anafis::{Executor, Limb, Sequential};

use super::{
    FftPlan, LimbOutput, MulDispatch, PointwiseMulPlan, PointwiseSquarePlan, Residue,
    SsaCoefficients, SsaRing, SsaTransform,
};

/// An inverted coefficient matrix and the arena available for reconstruction.
///
/// The `Copy` plan, scratch, and admitted twiddle width are retained. Operand
/// borrows end when convolution returns, so reconstruction may overwrite either
/// consumed input. Multiplication also releases its right matrix into the
/// reconstruction arena.
pub struct DenseWorkspace<'work> {
    plan: FftPlan,
    matrix: &'work mut [Limb],
    scratch: &'work mut [Limb],
    twiddle_len: usize,
}

impl DenseWorkspace<'_> {
    /// Multiplies a canonical coefficient in place using the supplied `Copy` plan.
    ///
    /// # Safety
    /// Both operands are complete coefficients for `plan.modulus_bits`, with
    /// zero guards. `scratch` covers `plan.transform_mul_scratch::<D>(1)`. All
    /// three slices are disjoint; `right` remains available after execution.
    pub unsafe fn mul_assign_left<D: MulDispatch>(
        plan: FftPlan,
        left: &mut [Limb],
        right: &[Limb],
        scratch: &mut [Limb],
    ) {
        let ml = SsaRing::mod_limbs(plan.modulus_bits);
        // SAFETY: both canonical coefficients contain their complete data and
        // guard spans. The caller has already handled the -1 representation.
        unsafe {
            debug_assert_eq!(*left.get_unchecked(ml), 0, "ordinary left coefficient");
            debug_assert_eq!(*right.get_unchecked(ml), 0, "ordinary right coefficient");
            if SsaRing::classify_residue(left, ml) == Residue::Zero {
                return;
            }
            if SsaRing::classify_residue(right, ml) == Residue::Zero {
                left.fill(0);
                return;
            }
        }
        // SAFETY: plan was admitted by PointwiseMulPlan::try_new, so its inner
        // ring strategy is already validated and infallible.
        let pointwise =
            unsafe { PointwiseMulPlan::try_new::<D>(plan.inner_bits).unwrap_unchecked() };
        // SAFETY: canonical zero-guard inputs occupy the complete ring width.
        // Convolution retains no input borrow after returning, so reconstruction
        // may overwrite `left`.
        unsafe {
            DenseWorkspace::mul::<D, _>(left, right, plan, &pointwise, &Sequential::new(), scratch)
                .reconstruct(left, &Sequential::new());
        }
    }

    /// Squares a canonical coefficient in place using the supplied `Copy` plan.
    ///
    /// # Safety
    /// `value` is a complete coefficient for `plan.modulus_bits` with a zero
    /// guard. Disjoint `scratch` covers `plan.transform_sqr_scratch::<D>(1)`.
    pub unsafe fn sqr_assign<D: MulDispatch>(
        plan: FftPlan,
        value: &mut [Limb],
        scratch: &mut [Limb],
    ) {
        let ml = SsaRing::mod_limbs(plan.modulus_bits);
        // SAFETY: the canonical coefficient contains its data and zero guard;
        // the pointwise boundary has already handled the -1 representation.
        unsafe {
            debug_assert_eq!(*value.get_unchecked(ml), 0, "ordinary square coefficient");
            if SsaRing::classify_residue(value, ml) == Residue::Zero {
                return;
            }
        }
        // SAFETY: plan was admitted by PointwiseSquarePlan::try_new, so its
        // inner ring strategy is already validated and infallible.
        let pointwise =
            unsafe { PointwiseSquarePlan::try_new::<D>(plan.inner_bits).unwrap_unchecked() };
        // SAFETY: the complete canonical input and plan-sized scratch are
        // disjoint. The workspace retains no input borrow after convolution.
        unsafe {
            DenseWorkspace::sqr::<D, _>(value, plan, &pointwise, &Sequential::new(), scratch)
                .reconstruct(value, &Sequential::new());
        }
    }
}

impl<'work> DenseWorkspace<'work> {
    /// Stages both inputs, multiplies their spectra, and inverts the left matrix.
    ///
    /// # Safety
    /// Both operands have canonical zero guards or implicit zero high limbs.
    /// The selected transform uses every input chunk. `scratch` is disjoint
    /// from both operands and covers the executor-sized multiplication plan.
    pub unsafe fn mul<D: MulDispatch, E: Executor>(
        left: &[Limb],
        right: &[Limb],
        plan: FftPlan,
        pointwise: &PointwiseMulPlan,
        executor: &E,
        scratch: &'work mut [Limb],
    ) -> Self {
        let parallelism = executor.budget().get();
        debug_assert!(
            plan.transform_mul_scratch_with_pointwise(parallelism, pointwise.scratch_len)
                .is_some_and(|need| scratch.len() >= need),
            "dense product arena must cover the executor-sized plan"
        );
        // SAFETY: the validated layout contains two complete matrices followed
        // by the staging/convolution arena. Splitting retains disjoint borrows.
        let (left_matrix, after_left) =
            unsafe { scratch.split_at_mut_unchecked(plan.mat_limbs.get()) };
        // SAFETY: the second matrix is reserved after the first in the same plan.
        let (right_matrix, after_right) =
            unsafe { after_left.split_at_mut_unchecked(plan.mat_limbs.get()) };
        // SAFETY: parallel_slots<=K and the forward plan reserves two disjoint
        // twiddle arenas, each retaining at least two complete coefficients.
        let twiddle_len = unsafe {
            plan.inner_cl
                .get()
                .unchecked_mul(plan.parallel_slots(parallelism))
        };
        // SAFETY: both exact staging prefixes fit the accepted forward arena.
        let (left_stage, right_stage) = unsafe {
            let (first, tail) = after_right.split_at_mut_unchecked(twiddle_len);
            (first, tail.get_unchecked_mut(..twiddle_len))
        };
        // SAFETY: the left closure owns a complete input matrix and private
        // staging span, disjoint from every right-closure partition.
        let mut stage_left = || unsafe {
            SsaCoefficients::split_twisted_with_executor(
                left,
                left_matrix,
                plan.transform_len,
                plan.chunk_bits,
                plan.inner_cl,
                plan.periods,
                plan.twist_step_half,
                executor,
                left_stage,
            );
        };
        // SAFETY: the right closure owns its complete matrix and the
        // disjoint second staging span under the same admitted geometry.
        let mut stage_right = || unsafe {
            SsaCoefficients::split_twisted_with_executor(
                right,
                right_matrix,
                plan.transform_len,
                plan.chunk_bits,
                plan.inner_cl,
                plan.periods,
                plan.twist_step_half,
                executor,
                right_stage,
            );
        };
        if parallelism > 1 {
            let ((), ()) = executor.join(stage_left, stage_right);
        } else {
            stage_left();
            stage_right();
        }
        // SAFETY: staging has ended. Both complete matrices and the retained
        // pointwise plan share this ring, and after_right covers its leaf arena.
        unsafe {
            SsaTransform::convolve_subtrees::<D, _>(
                left_matrix,
                right_matrix,
                plan.transform_len,
                plan.twist_step_half,
                pointwise,
                executor,
                after_right,
            );
        }
        Self {
            plan,
            matrix: left_matrix,
            scratch: after_left,
            twiddle_len,
        }
    }

    /// Stages an input, squares its spectrum, and inverts the same matrix.
    ///
    /// # Safety
    /// The operand has a canonical zero guard or implicit zero high limbs and
    /// uses every input chunk. Disjoint scratch covers the executor-sized plan.
    pub unsafe fn sqr<D: MulDispatch, E: Executor>(
        value: &[Limb],
        plan: FftPlan,
        pointwise: &PointwiseSquarePlan,
        executor: &E,
        scratch: &'work mut [Limb],
    ) -> Self {
        debug_assert!(
            plan.transform_sqr_scratch_with_pointwise(
                executor.budget().get(),
                pointwise.scratch_len
            )
            .is_some_and(|need| scratch.len() >= need),
            "dense square arena must cover the executor-sized plan"
        );
        // SAFETY: the validated square layout reserves one complete matrix and
        // the reusable staging, pointwise, and reconstruction arena after it.
        let (matrix, after_matrix) =
            unsafe { scratch.split_at_mut_unchecked(plan.mat_limbs.get()) };
        // SAFETY: parallel_slots<=K bounds the exact twiddle product by the
        // plan's admitted matrix span; the square arena reserves this prefix.
        let twiddle_len = unsafe {
            plan.inner_cl
                .get()
                .unchecked_mul(plan.parallel_slots(executor.budget().get()))
        };
        // SAFETY: the complete staging prefix fits the executor-sized arena.
        let stage = unsafe { after_matrix.get_unchecked_mut(..twiddle_len) };
        // SAFETY: the input, complete matrix, and staging span are disjoint.
        // After splitting, no operation retains a borrow of the input.
        unsafe {
            SsaCoefficients::split_twisted_with_executor(
                value,
                matrix,
                plan.transform_len,
                plan.chunk_bits,
                plan.inner_cl,
                plan.periods,
                plan.twist_step_half,
                executor,
                stage,
            );
            SsaTransform::convolve_square_subtrees::<D, _>(
                matrix,
                plan.transform_len,
                plan.twist_step_half,
                pointwise,
                executor,
                after_matrix,
            );
        }
        Self {
            plan,
            matrix,
            scratch: after_matrix,
            twiddle_len,
        }
    }

    /// Consumes the inverse matrix and folds directly into the output coefficient.
    ///
    /// # Safety
    /// `dst` contains a complete coefficient for the plan's modulus, or a
    /// shorter guard-free span proved to contain the exact unreduced product.
    /// The executor reports the same worker budget used to construct the workspace.
    pub unsafe fn reconstruct<E: Executor>(self, dst: &mut [impl LimbOutput], executor: &E) {
        let plan = self.plan;
        // SAFETY: the plan reserves executor-sized inverse-twiddle slots and the
        // reconstruction arena after the live matrix. Multiplication releases
        // the consumed right matrix into this span before constructing Self.
        let (twiddle, reconstruction) =
            unsafe { self.scratch.split_at_mut_unchecked(self.twiddle_len) };
        // SAFETY: convolution established every inverse coefficient and its
        // signed reconstruction bound. Matrix, twiddle, accumulator, and output
        // are disjoint; no operand references remain in this workspace.
        unsafe {
            SsaCoefficients::reconstruct(
                self.matrix,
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
