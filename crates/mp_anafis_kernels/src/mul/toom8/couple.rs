//! Evaluation-point orchestration and reciprocal coupling for Toom-8/8.5.

#![expect(
    unsafe_code,
    reason = "Packed point widths, equal guarded evaluations, and complete first writes bound all coupled product spans"
)]

use core::num::NonZeroUsize;

use core_anafis::Limb;

use crate::arch::ArchKernels;

use super::{
    AddMulKernel, CouplingContext, EvaluationDirection, EvaluationPoint,
    FULL_GUARD_PRODUCT_MIN_SPLIT_LIMBS, LimbOutput, MulDispatch, PointShift, ProductPair,
    Recursive, SharedEval, TierCeiling, Values,
};

/// Toom-8 evaluation proves each guard is below `2^EVALUATION_GUARD_BITS`, but
/// that does not fit a 16-bit limb, so the shared bound assertion is left open
/// here and the guard product is always given its two-limb width.
const GUARD_BOUND: Limb = Limb::MAX;

pub struct MulEvaluationBuffers<'buffer> {
    pub eval_a: &'buffer mut [Limb],
    pub eval_b: &'buffer mut [Limb],
    pub odd_a: &'buffer mut [Limb],
    pub odd_b: &'buffer mut [Limb],
    pub scratch: &'buffer mut [Limb],
    pub fast_paired_add_sub: bool,
    pub add_mul_kernel: AddMulKernel,
}

pub struct SqrEvaluationBuffers<'buffer> {
    pub eval: &'buffer mut [Limb],
    pub odd: &'buffer mut [Limb],
    pub scratch: &'buffer mut [Limb],
    pub fast_paired_add_sub: bool,
    pub add_mul_kernel: AddMulKernel,
}

const ONE: EvaluationPoint = EvaluationPoint {
    direction: EvaluationDirection::Direct,
    shift: PointShift::Zero,
};
const TWO: EvaluationPoint = EvaluationPoint {
    direction: EvaluationDirection::Direct,
    shift: PointShift::One,
};
const FOUR: EvaluationPoint = EvaluationPoint {
    direction: EvaluationDirection::Direct,
    shift: PointShift::Two,
};
const EIGHT: EvaluationPoint = EvaluationPoint {
    direction: EvaluationDirection::Direct,
    shift: PointShift::Three,
};
const HALF: EvaluationPoint = EvaluationPoint {
    direction: EvaluationDirection::Reciprocal,
    shift: PointShift::One,
};
const QUARTER: EvaluationPoint = EvaluationPoint {
    direction: EvaluationDirection::Reciprocal,
    shift: PointShift::Two,
};
const EIGHTH: EvaluationPoint = EvaluationPoint {
    direction: EvaluationDirection::Reciprocal,
    shift: PointShift::Three,
};

impl MulEvaluationBuffers<'_> {
    pub fn evaluate_and_couple<D: MulDispatch>(
        &mut self,
        values: &mut Values<'_, impl LimbOutput>,
        temporary: &mut [Limb],
        a: &[Limb],
        b: &[Limb],
        context: &CouplingContext<'_>,
    ) {
        self.evaluate_point::<D>(values.one, temporary, a, b, context, ONE);
        self.evaluate_point::<D>(values.two, temporary, a, b, context, TWO);
        self.evaluate_point::<D>(values.half, temporary, a, b, context, HALF);
        // SAFETY: the initialized equal-width two/half packed buffers are
        // disjoint. The kernel writes their sum and reverse difference; final
        // carry/borrow represent only fixed-width sign extension.
        unsafe {
            let _ = ArchKernels::add_reverse_sub_limbs_unchecked(
                values.two.as_mut_ptr().cast(),
                values.half.as_mut_ptr().cast(),
                values.two.len(),
            );
        }
        self.evaluate_point::<D>(values.four, temporary, a, b, context, FOUR);
        self.evaluate_point::<D>(values.quarter, temporary, a, b, context, QUARTER);
        // SAFETY: four/quarter are disjoint initialized packed windows of
        // equal checked width; their retained guards bound both signed rows.
        unsafe {
            let _ = ArchKernels::add_reverse_sub_limbs_unchecked(
                values.four.as_mut_ptr().cast(),
                values.quarter.as_mut_ptr().cast(),
                values.four.len(),
            );
        }
        self.evaluate_point::<D>(values.eight, temporary, a, b, context, EIGHT);
        self.evaluate_point::<D>(values.eighth, temporary, a, b, context, EIGHTH);
        // SAFETY: eight/eighth are disjoint initialized packed windows of
        // equal width. The matrix guard retains the signed reverse difference.
        unsafe {
            let _ = ArchKernels::add_reverse_sub_limbs_unchecked(
                values.eight.as_mut_ptr().cast(),
                values.eighth.as_mut_ptr().cast(),
                values.eight.len(),
            );
        }
    }

    #[inline]
    fn evaluate_point<D: MulDispatch>(
        &mut self,
        packed: &mut [impl LimbOutput],
        temporary: &mut [Limb],
        a: &[Limb],
        b: &[Limb],
        context: &CouplingContext<'_>,
        evaluation_point: EvaluationPoint,
    ) {
        // SAFETY: packed has 3m+g limbs and temporary the same width. Removing
        // its m-limb prefix yields 2m+g<=temporary.len(), the exact point width.
        let negative = unsafe {
            temporary
                .split_at_mut_unchecked(packed.len().unchecked_sub(context.split_len.get()))
                .0
        };
        let sign =
            self.evaluate_pair::<D>(packed, negative, a, b, context.split_len, evaluation_point);
        match evaluation_point.direction {
            EvaluationDirection::Direct => {
                Values::couple_direct(packed, negative, sign, context, evaluation_point.shift);
            }
            EvaluationDirection::Reciprocal => {
                Values::couple_reciprocal(packed, negative, sign, context, evaluation_point.shift);
            }
        }
    }

    fn evaluate_pair<D: MulDispatch>(
        &mut self,
        packed: &mut [impl LimbOutput],
        negative: &mut [Limb],
        a: &[Limb],
        b: &[Limb],
        split_width: NonZeroUsize,
        point: EvaluationPoint,
    ) -> bool {
        let split_len = split_width.get();
        debug_assert_eq!(
            packed.len().saturating_sub(split_len),
            negative.len(),
            "packed point product has the wrong width"
        );
        // SAFETY: the driver supplies packed.len()=3m+g and negative.len()=2m+g,
        // so the m-limb prefix leaves exactly one disjoint point-product window.
        let positive = unsafe { packed.split_at_mut_unchecked(split_len).1 };
        // SAFETY: negative is initialized scratch, and each recursive product
        // stores only initialized limb values without deinitializing any slot.
        let negative_output = unsafe { LimbOutput::from_initialized_mut(negative) };
        let pair = ProductPair {
            positive,
            negative: negative_output,
        };

        let negative_a =
            point.evaluate_even_odd(self.eval_a, self.odd_a, a, split_width, self.add_mul_kernel);
        let negative_b =
            point.evaluate_even_odd(self.eval_b, self.odd_b, b, split_width, self.add_mul_kernel);
        let negative_product_is_negative = negative_a ^ negative_b;
        let fast_paired = self.fast_paired_add_sub;
        if fast_paired {
            SharedEval::apply_sum_and_absolute_difference(self.eval_a, self.odd_a, negative_a);
            SharedEval::apply_sum_and_absolute_difference(self.eval_b, self.odd_b, negative_b);
        } else {
            // SAFETY: each Toom-8 even/odd pair is allocated with identical
            // guarded widths by the evaluation scratch layout.
            unsafe {
                SharedEval::add_part(self.eval_a, self.odd_a);
            }
            // SAFETY: the second operand pair has the same exact-width layout.
            unsafe {
                SharedEval::add_part(self.eval_b, self.odd_b);
            }
        }
        // For W(-x)=-N, route (N,P) into (packed,temporary); otherwise route
        // (P,N). Coupling then forms E in the packed high window in either case,
        // eliminating the full-window relocation and high-window zero fill.
        let (positive_dst, magnitude_dst) = if negative_product_is_negative {
            (pair.negative, pair.positive)
        } else {
            (pair.positive, pair.negative)
        };
        Self::mul_evaluation::<D>(
            positive_dst,
            self.eval_a,
            self.eval_b,
            self.scratch,
            split_len,
            self.add_mul_kernel,
        );

        if fast_paired {
            Self::mul_evaluation::<D>(
                magnitude_dst,
                self.odd_a,
                self.odd_b,
                self.scratch,
                split_len,
                self.add_mul_kernel,
            );
        } else {
            SharedEval::overwrite_sum_with_absolute_difference(self.eval_a, self.odd_a, negative_a);
            SharedEval::overwrite_sum_with_absolute_difference(self.eval_b, self.odd_b, negative_b);
            Self::mul_evaluation::<D>(
                magnitude_dst,
                self.eval_a,
                self.eval_b,
                self.scratch,
                split_len,
                self.add_mul_kernel,
            );
        }
        negative_product_is_negative
    }

    pub fn mul_evaluation<D: MulDispatch>(
        dst: &mut [impl LimbOutput],
        a: &[Limb],
        b: &[Limb],
        scratch: &mut [Limb],
        split_len: usize,
        kernel: AddMulKernel,
    ) {
        // At short widths, retaining an m-by-m recursive product avoids a tier
        // size discontinuity. Above FULL_GUARD_PRODUCT_MIN_SPLIT_LIMBS the four
        // linear guard passes become dearer than the complete (m+1)-limb product.
        // SAFETY: every evaluation has at least m+1 limbs, bounding this sum
        // by its actual slice length even on the two-guard 16-bit layout.
        let guarded_len = unsafe { split_len.unchecked_add(1) };
        if split_len < FULL_GUARD_PRODUCT_MIN_SPLIT_LIMBS
            && a.len() == guarded_len
            && b.len() == guarded_len
        {
            Recursive::guarded_evaluation_product::<GUARD_BOUND, 2, _>(
                dst,
                a,
                b,
                scratch,
                kernel,
                |p, low_a, low_b, s| {
                    Recursive::recursive_mul::<D>(p, low_a, low_b, s, TierCeiling::Toom6);
                },
            );
            return;
        }
        let active_a = evaluation_prefix(a, split_len);
        let active_b = evaluation_prefix(b, split_len);
        Recursive::recursive_mul::<D>(dst, active_a, active_b, scratch, TierCeiling::Toom6);
    }
}

impl SqrEvaluationBuffers<'_> {
    pub fn evaluate_and_couple<D: MulDispatch>(
        &mut self,
        values: &mut Values<'_>,
        temporary: &mut [Limb],
        operand: &[Limb],
        context: &CouplingContext<'_>,
    ) {
        self.evaluate_point::<D>(values.one, temporary, operand, context, ONE);
        self.evaluate_point::<D>(values.two, temporary, operand, context, TWO);
        self.evaluate_point::<D>(values.half, temporary, operand, context, HALF);
        // SAFETY: two/half are equal-width disjoint initialized square-point
        // buffers; the signed row's guard makes carry/borrow sign extension.
        unsafe {
            let _ = ArchKernels::add_reverse_sub_limbs_unchecked(
                values.two.as_mut_ptr(),
                values.half.as_mut_ptr(),
                values.two.len(),
            );
        }
        self.evaluate_point::<D>(values.four, temporary, operand, context, FOUR);
        self.evaluate_point::<D>(values.quarter, temporary, operand, context, QUARTER);
        // SAFETY: four/quarter share the checked packed width and are
        // initialized disjoint buffers; their signed sum/difference fit its guard.
        unsafe {
            let _ = ArchKernels::add_reverse_sub_limbs_unchecked(
                values.four.as_mut_ptr(),
                values.quarter.as_mut_ptr(),
                values.four.len(),
            );
        }
        self.evaluate_point::<D>(values.eight, temporary, operand, context, EIGHT);
        self.evaluate_point::<D>(values.eighth, temporary, operand, context, EIGHTH);
        // SAFETY: eight/eighth are equal-width initialized disjoint buffers.
        // The finite interpolation matrix bounds both resulting signed rows.
        unsafe {
            let _ = ArchKernels::add_reverse_sub_limbs_unchecked(
                values.eight.as_mut_ptr(),
                values.eighth.as_mut_ptr(),
                values.eight.len(),
            );
        }
    }

    #[inline]
    fn evaluate_point<D: MulDispatch>(
        &mut self,
        packed: &mut [Limb],
        temporary: &mut [Limb],
        operand: &[Limb],
        context: &CouplingContext<'_>,
        evaluation_point: EvaluationPoint,
    ) {
        // SAFETY: the square layout gives packed/temporary 3m+g limbs, so its
        // 2m+g-limb point-product prefix fits the temporary without subtraction overflow.
        let negative = unsafe {
            temporary
                .split_at_mut_unchecked(packed.len().unchecked_sub(context.split_len.get()))
                .0
        };
        self.evaluate_pair::<D>(
            packed,
            negative,
            operand,
            context.split_len,
            evaluation_point,
        );
        match evaluation_point.direction {
            EvaluationDirection::Direct => {
                Values::couple_direct(packed, negative, false, context, evaluation_point.shift);
            }
            EvaluationDirection::Reciprocal => {
                Values::couple_reciprocal(packed, negative, false, context, evaluation_point.shift);
            }
        }
    }

    fn evaluate_pair<D: MulDispatch>(
        &mut self,
        packed: &mut [Limb],
        negative: &mut [Limb],
        operand: &[Limb],
        split_width: NonZeroUsize,
        point: EvaluationPoint,
    ) {
        let split_len = split_width.get();
        debug_assert_eq!(
            packed.len().saturating_sub(split_len),
            negative.len(),
            "packed point square has the wrong width"
        );
        // SAFETY: the packed square table is 3m+g limbs and its m-limb prefix
        // leaves the exact 2m+g-limb point-product width, disjoint from negative.
        let positive = unsafe { packed.split_at_mut_unchecked(split_len).1 };
        let pair = ProductPair { positive, negative };

        let negative_evaluation = point.evaluate_even_odd(
            self.eval,
            self.odd,
            operand,
            split_width,
            self.add_mul_kernel,
        );
        let fast_paired = self.fast_paired_add_sub;
        if fast_paired {
            SharedEval::apply_sum_and_absolute_difference(self.eval, self.odd, negative_evaluation);
        } else {
            // SAFETY: `eval` and `odd` are the equal-width guarded buffers of
            // one Toom-8 conjugate evaluation pair.
            unsafe {
                SharedEval::add_part(self.eval, self.odd);
            }
        }
        Self::sqr_evaluation::<D>(
            pair.positive,
            self.eval,
            self.scratch,
            split_len,
            self.add_mul_kernel,
        );
        if fast_paired {
            Self::sqr_evaluation::<D>(
                pair.negative,
                self.odd,
                self.scratch,
                split_len,
                self.add_mul_kernel,
            );
        } else {
            SharedEval::overwrite_sum_with_absolute_difference(
                self.eval,
                self.odd,
                negative_evaluation,
            );
            Self::sqr_evaluation::<D>(
                pair.negative,
                self.eval,
                self.scratch,
                split_len,
                self.add_mul_kernel,
            );
        }
    }

    fn sqr_evaluation<D: MulDispatch>(
        dst: &mut [Limb],
        value: &[Limb],
        scratch: &mut [Limb],
        split_len: usize,
        kernel: AddMulKernel,
    ) {
        // SAFETY: evaluation allocates at least m+1 limbs on every target.
        let guarded_len = unsafe { split_len.unchecked_add(1) };
        if value.len() == guarded_len {
            Recursive::guarded_evaluation_square::<GUARD_BOUND, 2>(
                dst,
                value,
                scratch,
                kernel,
                |square, low, s| {
                    Recursive::recursive_sqr::<D>(square, low, s, TierCeiling::Toom6);
                },
            );
            return;
        }
        let active = evaluation_prefix(value, split_len);
        Recursive::recursive_sqr::<D>(dst, active, scratch, TierCeiling::Toom6);
    }
}

/// Removes only inactive guard limbs, retaining the planned low-block width.
///
/// Cancellation can make either low block arbitrarily sparse. Keeping that
/// block zero-extended prevents operand contents from selecting an unplanned
/// unequal child with a different scratch layout. At most two guard limbs are
/// inspected on the supported pointer widths.
fn evaluation_prefix(value: &[Limb], split_len: usize) -> &[Limb] {
    // SAFETY: every evaluated value contains m initialized body limbs and
    // at least one initialized guard; the caller supplies split_len=m.
    let guard = unsafe { value.split_at_unchecked(split_len).1 };
    // SAFETY: active_len(guard) <= guard.len() == value.len() - split_len, so
    // the sum is bounded by the valid input slice's length on every target.
    let active_len = unsafe { split_len.unchecked_add(SharedEval::active_len(guard)) };
    // SAFETY: active_len=m+active_len(guard)<=value.len(); this keeps all
    // body limbs even when their magnitude is zero, and trims only guard zeros.
    unsafe { value.split_at_unchecked(active_len).0 }
}
