//! The Toom-Cook 4-by-3 driver: split, evaluate, recurse, interpolate.
//!
//! # References
//!
//! - Bodrato, M., & Zanoni, A. (2007). Integer and Polynomial Multiplication:
//!   Towards Optimal Toom-Cook Matrices. *Proceedings of ISSAC '07*, 17–24.
//!   <https://doi.org/10.1145/1277548.1277552>.

#![expect(
    unsafe_code,
    reason = "Shape admission and checked scratch sizing establish all endpoint and workspace partition bounds"
)]

use core::cmp::max;

use core_anafis::Limb;

use crate::arch::ArchKernels;

use super::{
    AddMulKernel, Eval, LimbOutput, MiddleProducts, MulDispatch, Recursive, SharedEval,
    TierCeiling, Widths,
};

/// Namespace for the four-by-three Toom-Cook tier.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct Toom43;

struct ScratchLayout<'buffer> {
    one: &'buffer mut [Limb],
    negative_one: &'buffer mut [Limb],
    two: &'buffer mut [Limb],
    negative_two: &'buffer mut [Limb],
    buffers: EvalBuffers<'buffer>,
}

struct EvalBuffers<'buffer> {
    evaluation_a: &'buffer mut [Limb],
    evaluation_b: &'buffer mut [Limb],
    inner: &'buffer mut [Limb],
}

impl Toom43 {
    /// Multiply a four-part operand by a three-part one.
    ///
    /// Requires [`Widths::toom43_suitable`], a complete destination, and
    /// [`Self::mul_scratch_len`] scratch limbs.
    pub fn mul<D: MulDispatch>(
        dst: &mut [impl LimbOutput],
        a: &[Limb],
        b: &[Limb],
        scratch: &mut [Limb],
    ) {
        let (larger, smaller) = if a.len() >= b.len() { (a, b) } else { (b, a) };
        debug_assert!(
            Widths::new(a.len(), b.len()).toom43_suitable(),
            "Toom-4-by-3 was selected for a shape it cannot split"
        );
        debug_assert!(
            Self::mul_scratch_len::<D>(a.len(), b.len()).is_some_and(|need| scratch.len() >= need),
            "Toom-4-by-3 scratch is undersized: have {}, need {:?} for {}x{} limbs",
            scratch.len(),
            Self::mul_scratch_len::<D>(a.len(), b.len()),
            a.len(),
            b.len()
        );

        let split_len = larger.len().div_ceil(4);
        // SAFETY: m=ceil(larger.len()/4) for a real limb slice, whose byte
        // length is <=isize::MAX; m+1 fits all supported pointer widths.
        let eval_len = unsafe { split_len.unchecked_add(1) };
        // `toom43_suitable` proved `larger > 3*split_len` and `2*split_len < smaller
        // <= 3*split_len`, so both high parts are nonempty and neither operand
        // overflows its part count.
        // SAFETY: admission gives |larger|>3m and 2m<|smaller|<=3m.
        // Consecutive immutable splits preserve full low blocks and nonempty endpoints.
        let (long_parts, short_parts) = unsafe {
            let (part0_a, after_part0_a) = larger.split_at_unchecked(split_len);
            let (part1_a, after_part1_a) = after_part0_a.split_at_unchecked(split_len);
            let (part2_a, part3_a) = after_part1_a.split_at_unchecked(split_len);
            let (part0_b, after_part0_b) = smaller.split_at_unchecked(split_len);
            let (part1_b, part2_b) = after_part0_b.split_at_unchecked(split_len);
            (
                [part0_a, part1_a, part2_a, part3_a],
                [part0_b, part1_b, part2_b],
            )
        };

        let mut layout = Self::split_scratch(scratch, eval_len);
        let add_mul_kernel = ArchKernels::selected_add_mul_limbs_unchecked();

        // Evaluate and multiply x = +/-1, then reuse the buffers for x = +/-2.
        let one_is_negative = Self::evaluate_and_multiply::<D, false>(
            layout.one,
            layout.negative_one,
            long_parts,
            short_parts,
            &mut layout.buffers,
            add_mul_kernel,
        );
        let two_is_negative = Self::evaluate_and_multiply::<D, true>(
            layout.two,
            layout.negative_two,
            long_parts,
            short_parts,
            &mut layout.buffers,
            add_mul_kernel,
        );

        // W(0) and W(inf) are exact coefficients and go straight to their radix
        // positions. The destination is exactly `5*split_len + |a3| + |b2|` limbs,
        // so the infinity product ends flush with the end of the product.
        // SAFETY: full low blocks give a 2m-limb zero product. Nonempty high
        // blocks make the exact full product 5m+|a3|+|b2|<=dst.len() limbs.
        let (low_product_len, high_product_len, high_offset) = unsafe {
            (
                split_len.unchecked_mul(2),
                long_parts[3].len().unchecked_add(short_parts[2].len()),
                split_len.unchecked_mul(5),
            )
        };
        // SAFETY: the endpoints [0,2m) and [5m,|a|+|b|) are disjoint,
        // contained in dst. Partition once, retaining them through interpolation;
        // only the intervening canvas and optional product suffix need zeroing.
        let (zero_product, middle_gap, infinity_product, trailing_gap) = unsafe {
            let (before_high, high_and_after) = dst.split_at_mut_unchecked(high_offset);
            let (zero, middle) = before_high.split_at_mut_unchecked(low_product_len);
            let (infinity, tail) = high_and_after.split_at_mut_unchecked(high_product_len);
            (zero, middle, infinity, tail)
        };
        middle_gap.fill(LimbOutput::from_limb(0));
        trailing_gap.fill(LimbOutput::from_limb(0));
        Recursive::recursive_mul::<D>(
            zero_product,
            long_parts[0],
            short_parts[0],
            layout.buffers.inner,
            TierCeiling::Full,
        );
        Recursive::recursive_mul::<D>(
            infinity_product,
            long_parts[3],
            short_parts[2],
            layout.buffers.inner,
            TierCeiling::Full,
        );
        // SAFETY: the endpoint products initialized their entire disjoint
        // spans before the interpolation reads either exact coefficient.
        let (zero_value, infinity_value) = unsafe {
            (
                LimbOutput::assume_init_mut(zero_product),
                LimbOutput::assume_init_mut(infinity_product),
            )
        };

        let middle = Eval::interpolate_middle(
            MiddleProducts {
                one: layout.one,
                negative_one: layout.negative_one,
                two: layout.two,
                negative_two: layout.negative_two,
                one_is_negative,
                two_is_negative,
            },
            zero_value,
            infinity_value,
        );
        // SAFETY: endpoint writers and the intervening/trailing gap fills
        // together initialized every element of the complete destination.
        let initialized = unsafe { LimbOutput::assume_init_mut(dst) };
        SharedEval::add_coefficient_in_place(initialized, middle.linear, split_len);
        SharedEval::add_coefficient_in_place(initialized, middle.quadratic, low_product_len);
        // SAFETY: these coefficient shifts precede the in-bounds 5m endpoint.
        let (cubic_offset, quartic_offset) =
            unsafe { (split_len.unchecked_mul(3), split_len.unchecked_mul(4)) };
        SharedEval::add_coefficient_in_place(initialized, middle.cubic, cubic_offset);
        SharedEval::add_coefficient_in_place(initialized, middle.quartic, quartic_offset);
    }

    /// Workspace in limbs required for one four-by-three multiplication level,
    /// or `None` on `usize` overflow.
    ///
    /// Requires [`Widths::toom43_suitable`]. Point products and `W(0)` use
    /// equal split widths; `W(inf)` uses the high parts. Reserves the maximum
    /// of their independently selected child layouts.
    #[must_use]
    pub fn mul_scratch_len<D: MulDispatch>(len_a: usize, len_b: usize) -> Option<usize> {
        let widths = Widths::new(len_a, len_b);
        debug_assert!(
            widths.toom43_suitable(),
            "four-by-three scratch asked for a shape the tier cannot split"
        );
        let split_len = widths.larger().div_ceil(4);
        // SAFETY: m=ceil(larger/4)<=2^(w-2), bounding both 3m and 2m by usize::MAX.
        let (large_offset, small_offset) =
            unsafe { (split_len.unchecked_mul(3), split_len.unchecked_mul(2)) };
        let high_len_a = widths.larger().saturating_sub(large_offset);
        let high_len_b = widths.smaller().saturating_sub(small_offset);

        let balanced_inner = D::mul_scratch_len_default(split_len, split_len, TierCeiling::Full)?;
        let infinity_inner = D::mul_scratch_len_default(high_len_a, high_len_b, TierCeiling::Full)?;
        let inner_space = max(balanced_inner, infinity_inner);
        // Four 2(m+1)-limb products and two (m+1)-limb positive evaluations;
        // each positive-product slot first holds its negative evaluations.
        split_len
            .checked_mul(10)?
            .checked_add(10)?
            .checked_add(inner_space)
    }

    const fn split_scratch(scratch: &mut [Limb], eval_len: usize) -> ScratchLayout<'_> {
        // SAFETY: checked local sizing reserves 10*eval_len plus child scratch:
        // four 2*eval_len products and two eval_len evaluations. Every successive
        // split remains in the initialized slice and produces disjoint spans.
        let (one, negative_one, two, negative_two, evaluation_a, evaluation_b, inner) = unsafe {
            let product_len = eval_len.unchecked_mul(2);
            let (one, after_one) = scratch.split_at_mut_unchecked(product_len);
            let (negative_one, after_negative_one) = after_one.split_at_mut_unchecked(product_len);
            let (two, after_two) = after_negative_one.split_at_mut_unchecked(product_len);
            let (negative_two, after_negative_two) = after_two.split_at_mut_unchecked(product_len);
            let (evaluation_a, after_evaluation_a) =
                after_negative_two.split_at_mut_unchecked(eval_len);
            let (evaluation_b, inner) = after_evaluation_a.split_at_mut_unchecked(eval_len);
            (
                one,
                negative_one,
                two,
                negative_two,
                evaluation_a,
                evaluation_b,
                inner,
            )
        };
        ScratchLayout {
            one,
            negative_one,
            two,
            negative_two,
            buffers: EvalBuffers {
                evaluation_a,
                evaluation_b,
                inner,
            },
        }
    }

    /// Evaluate both operands at `+x` and `-x` and run the two products.
    fn evaluate_and_multiply<D: MulDispatch, const AT_TWO: bool>(
        positive_product: &mut [Limb],
        negative_product: &mut [Limb],
        long: [&[Limb]; 4],
        short: [&[Limb]; 3],
        buffers: &mut EvalBuffers<'_>,
        add_mul_kernel: AddMulKernel,
    ) -> bool {
        // The negative evaluations die before the positive product is written.
        // Its two evaluation-width halves therefore need no separate allocation.
        // SAFETY: the product slot spans two equal evaluation widths, so this
        // split exposes disjoint temporary negative evaluations of that same width.
        let (negative_evaluation_a, negative_evaluation_b) =
            unsafe { positive_product.split_at_mut_unchecked(buffers.evaluation_a.len()) };
        let flipped_long = Eval::evaluate_four_parts::<AT_TWO>(
            buffers.evaluation_a,
            negative_evaluation_a,
            long[0],
            long[1],
            long[2],
            long[3],
            add_mul_kernel,
        );
        let flipped_short = Eval::evaluate_three_parts::<AT_TWO>(
            buffers.evaluation_b,
            negative_evaluation_b,
            short[0],
            short[1],
            short[2],
            add_mul_kernel,
        );
        Self::mul_evaluation::<D>(
            negative_product,
            negative_evaluation_a,
            negative_evaluation_b,
            buffers.inner,
            add_mul_kernel,
        );
        Self::mul_evaluation::<D>(
            positive_product,
            buffers.evaluation_a,
            buffers.evaluation_b,
            buffers.inner,
            add_mul_kernel,
        );
        flipped_long ^ flipped_short
    }

    /// Toom-4-by-3 evaluations carry a guard below fifteen.
    ///
    /// The widest is `A(2) = a0 + 2*a1 + 4*a2 + 8*a3 < 15*B^m`; `B(2) < 7*B^m`,
    /// `A(1) < 4*B^m`, and `B(1) < 3*B^m` are all smaller, and each negative point
    /// is bounded by its positive counterpart. Fifteen squared is 225, so the guard
    /// product still occupies a single limb on every supported target.
    fn mul_evaluation<D: MulDispatch>(
        dst: &mut [Limb],
        evaluation_a: &[Limb],
        evaluation_b: &[Limb],
        scratch: &mut [Limb],
        add_mul_kernel: AddMulKernel,
    ) {
        Recursive::guarded_evaluation_product::<15, 1, _>(
            dst,
            evaluation_a,
            evaluation_b,
            scratch,
            add_mul_kernel,
            |product, low_a, low_b, recursive| {
                Recursive::recursive_mul::<D>(product, low_a, low_b, recursive, TierCeiling::Full);
            },
        );
    }
}
