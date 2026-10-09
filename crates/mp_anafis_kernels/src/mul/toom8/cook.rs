//! The Toom-Cook 8 and 8.5 drivers: split, couple, interpolate, reconstruct.

#![expect(
    unsafe_code,
    reason = "Eight-/nine-part admission and checked workspace totals bound initialized endpoints, disjoint point buffers, and guard expansion"
)]

use core_anafis::{LIMB_BITS, Limb};

use crate::arch::ArchKernels;

use super::{
    BasePoints, CouplingContext, Layout, LimbOutput, MulDispatch, MulShape, Recursive, TierCeiling,
    Values, Widths,
};

/// Minimum split width at which full evaluation products replace linear guard
/// expansion on single-guard limbs.
pub const FULL_GUARD_PRODUCT_MIN_SPLIT_LIMBS: usize = 448;

// The largest finite evaluation is at |x|=8 with nine coefficients below B^m.
// Its multiplier is 1+8+...+8^8=19_173_961, whose exact bit width is 25.
#[expect(
    clippy::as_conversions,
    reason = "the fixed nine-term bound has 25 bits, which fits usize on every supported target"
)]
pub const EVALUATION_GUARD_BITS: usize = {
    let mut multiplier = 1_u32;
    let mut terms = 1_usize;
    while terms < Toom8::HALF_LARGE_PARTS {
        multiplier = multiplier
            .checked_mul(8)
            .expect("fixed evaluation bound fits u32")
            .checked_add(1)
            .expect("fixed evaluation bound fits u32");
        terms = terms.checked_add(1).expect("fixed coefficient count fits");
    }
    (u32::BITS - multiplier.leading_zeros()) as usize
};
// Point products require the complete 2*(m+e)-limb recursive output, where
// e=ceil(25/LIMB_BITS). Each product is <2^49*B^(2m); the largest signed
// interpolation row is <1_256_584_717_458*B^(3m), requiring 42 guard bits.
// Two evaluation guards provide >=64 bits on every supported target.
// SAFETY: supported limbs have 16/32/64 bits, giving e in {1,2} and 2e<=4.
pub const INTERPOLATION_GUARD_LIMBS: usize =
    unsafe { EVALUATION_GUARD_BITS.div_ceil(LIMB_BITS).unchecked_mul(2) };

/// Namespace for the eight-way and eight-and-a-half-way Toom-Cook tiers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct Toom8;

pub struct ProductPair<'buffer, Output = Limb> {
    pub positive: &'buffer mut [Output],
    pub negative: &'buffer mut [Output],
}

impl Toom8 {
    /// Polynomial coefficient count of the balanced kernel.
    pub const BALANCED_PARTS: usize = 8;
    /// Longer polynomial coefficient count of the adjacent kernel.
    pub const HALF_LARGE_PARTS: usize = Self::BALANCED_PARTS + 1;
    /// Shorter polynomial coefficient count of the adjacent kernel.
    pub const HALF_SMALL_PARTS: usize = Self::BALANCED_PARTS;

    /// Multiply with a balanced Toom-8 or adjacent unbalanced Toom-8.5 split.
    #[expect(
        clippy::too_many_lines,
        reason = "The driver keeps one linear split-evaluate-interpolate sequence whose buffers and lifetimes are coupled"
    )]
    pub fn mul<D: MulDispatch>(
        dst: &mut [impl LimbOutput],
        a: &[Limb],
        b: &[Limb],
        scratch: &mut [Limb],
    ) {
        let Some(shape) = Widths::new(a.len(), b.len()).toom8_shape() else {
            Recursive::recursive_mul::<D>(dst, a, b, scratch, TierCeiling::Toom6);
            return;
        };
        debug_assert!(
            dst.len() >= a.len().saturating_add(b.len()),
            "Toom-8 multiplication output is shorter than the full product"
        );
        debug_assert!(
            Self::mul_scratch_len::<D>(a.len(), b.len()).is_some_and(|need| scratch.len() >= need),
            "Toom-8 multiplication scratch buffer is undersized"
        );

        let split_width = Layout::multiplication_split_len(shape, a.len(), b.len());
        let split_len = split_width.get();
        let degree = match shape {
            MulShape::Balanced => 14,
            MulShape::Half => 15,
        };
        // SAFETY: m is ceil(maximum actual operand length/8) or the admitted
        // nine-/eight-part width. The isize::MAX byte bound leaves room for
        // m+ceil(25/LIMB_BITS) and the packed width 3m+2*ceil(25/LIMB_BITS).
        let (eval_len, packed_len) = unsafe {
            (
                split_len.unchecked_add(EVALUATION_GUARD_BITS.div_ceil(LIMB_BITS)),
                split_len
                    .unchecked_mul(3)
                    .unchecked_add(INTERPOLATION_GUARD_LIMBS),
            )
        };
        let expected_infinity_len = if matches!(shape, MulShape::Half) {
            // SAFETY: half admission gives |larger|>8m and |smaller|>7m;
            // their full width fits dst and exceeds the 15m infinity offset.
            unsafe {
                a.len()
                    .unchecked_add(b.len())
                    .unchecked_sub(split_len.unchecked_mul(15))
            }
        } else {
            0
        };
        let place_points =
            Layout::destination_points_fit(dst.len(), split_len, packed_len, expected_infinity_len);
        let fast_paired_add_sub = ArchKernels::fast_add_sub_limbs_available();
        let add_mul_kernel = ArchKernels::selected_add_mul_limbs_unchecked();
        let (points, temporary, mut evaluations) = Layout::split_mul_scratch(
            scratch,
            packed_len,
            eval_len,
            place_points,
            fast_paired_add_sub,
            add_mul_kernel,
        );
        let (zero_product_len, infinity_len) =
            Layout::multiply_endpoints::<D>(dst, a, b, evaluations.scratch, shape, split_len);
        debug_assert_eq!(
            infinity_len, expected_infinity_len,
            "Toom-8.5 endpoint geometry disagrees with scratch sizing"
        );
        Layout::clear_destination_gaps(
            dst,
            split_len,
            packed_len,
            zero_product_len,
            infinity_len,
            place_points,
        );
        let BasePoints {
            one,
            two,
            four,
            eight,
            half,
            quarter,
            eighth,
        } = points;
        if place_points {
            let placed = Layout::split_destination_points(dst, split_len, packed_len, infinity_len);
            // SAFETY: scratch tables already contain initialized limbs. Product
            // writers and coupling only store initialized values; every path,
            // including unwinding, preserves the original scratch validity.
            let mut values = unsafe {
                Values {
                    one: placed.one,
                    two: LimbOutput::from_initialized_mut(two),
                    four: placed.four,
                    eight: LimbOutput::from_initialized_mut(eight),
                    half: placed.half,
                    quarter: LimbOutput::from_initialized_mut(quarter),
                    eighth: LimbOutput::from_initialized_mut(eighth),
                }
            };
            // SAFETY: multiply_endpoints initialized both complete endpoint
            // spans before destination partitioning; empty infinity is readable.
            let (zero_value, infinity_value) = unsafe {
                (
                    LimbOutput::assume_init(placed.zero),
                    LimbOutput::assume_init(placed.infinity),
                )
            };
            let context = CouplingContext {
                zero: zero_value,
                infinity: infinity_value,
                split_len: split_width,
                degree,
            };
            evaluations.evaluate_and_couple::<D>(&mut values, temporary, a, b, &context);
            // SAFETY: every product writer initialized the complete high suffix;
            // coupling initialized each low prefix, including all placed tables.
            Values::interpolate_values(unsafe { values.assume_init() }, temporary, add_mul_kernel);
            // SAFETY: endpoint writers, all disjoint gap fills and the three
            // placed coupled tables now cover the complete destination.
            let initialized = unsafe { LimbOutput::assume_init_mut(dst) };
            Values::reconstruct_alternating(
                initialized,
                split_len,
                [eighth, quarter, two, eight],
                fast_paired_add_sub,
            );
        } else {
            // SAFETY: without placed points, the endpoint writers and gap fills
            // already cover every destination limb; all point tables use scratch.
            let initialized = unsafe { LimbOutput::assume_init_mut(dst) };
            // SAFETY: multiply_endpoints initialized this exact 2m-limb prefix.
            let zero = unsafe { initialized.split_at_unchecked(zero_product_len).0 };
            let infinity = if infinity_len == 0 {
                &[]
            } else {
                // SAFETY: the nonempty half endpoint occupies [15m,|a|+|b|),
                // contained in the validated full output and disjoint from zero.
                unsafe {
                    initialized
                        .split_at_unchecked(split_len.unchecked_mul(15))
                        .1
                        .split_at_unchecked(infinity_len)
                        .0
                }
            };
            let mut values = Values {
                one,
                two,
                four,
                eight,
                half,
                quarter,
                eighth,
            };
            let context = CouplingContext {
                zero,
                infinity,
                split_len: split_width,
                degree,
            };
            evaluations.evaluate_and_couple::<D>(&mut values, temporary, a, b, &context);
            Values::interpolate_and_reconstruct(
                initialized,
                split_len,
                values,
                temporary,
                add_mul_kernel,
            );
        }
    }

    /// Workspace in limbs required by [`Self::mul`], covering balanced,
    /// nine-by-eight, and fallback shapes, or `None` on `usize` overflow.
    #[must_use]
    pub fn mul_scratch_len<D: MulDispatch>(len_a: usize, len_b: usize) -> Option<usize> {
        let Some(shape) = Widths::new(len_a, len_b).toom8_shape() else {
            return D::mul_scratch_len_default(len_a, len_b, TierCeiling::Toom6);
        };
        let split_width = Layout::multiplication_split_len(shape, len_a, len_b);
        Layout::local_mul_scratch_len::<D>(shape, split_width, len_a, len_b)
    }

    /// Square with a balanced eight-way Toom-Cook split.
    pub fn sqr<D: MulDispatch>(dst: &mut [Limb], a: &[Limb], scratch: &mut [Limb]) {
        if !Widths::operand_has_eight_parts(a.len()) {
            Recursive::recursive_sqr::<D>(dst, a, scratch, TierCeiling::Toom6);
            return;
        }
        debug_assert!(
            dst.len() >= a.len().saturating_mul(2),
            "Toom-8 squaring output is shorter than the full square"
        );
        debug_assert!(
            Self::sqr_scratch_len::<D>(a.len()).is_some_and(|need| scratch.len() >= need),
            "Toom-8 squaring scratch buffer is undersized"
        );

        let split_width = Layout::multiplication_split_len(MulShape::Balanced, a.len(), a.len());
        let split_len = split_width.get();
        // SAFETY: m=ceil(|a|/8) for a real limb slice; its byte bound leaves
        // room for m+ceil(25/LIMB_BITS) and 3m+2*ceil(25/LIMB_BITS), including
        // two evaluation/four interpolation guards on a 16-bit target.
        let (eval_len, packed_len) = unsafe {
            (
                split_len.unchecked_add(EVALUATION_GUARD_BITS.div_ceil(LIMB_BITS)),
                split_len
                    .unchecked_mul(3)
                    .unchecked_add(INTERPOLATION_GUARD_LIMBS),
            )
        };
        let place_points = Layout::destination_points_fit(dst.len(), split_len, packed_len, 0);
        let fast_paired_add_sub = ArchKernels::fast_add_sub_limbs_available();
        let add_mul_kernel = ArchKernels::selected_add_mul_limbs_unchecked();
        let (points, temporary, mut evaluations) = Layout::split_sqr_scratch(
            scratch,
            packed_len,
            eval_len,
            place_points,
            fast_paired_add_sub,
            add_mul_kernel,
        );
        // SAFETY: eight-part admission gives |a|>7m, so its low m-limb part
        // exists and its 2m-limb square fits the validated complete destination.
        let (low, zero_len, zero_product) = unsafe {
            let low = a.split_at_unchecked(split_len).0;
            let zero_len = split_len.unchecked_mul(2);
            (low, zero_len, dst.split_at_mut_unchecked(zero_len).0)
        };
        Recursive::recursive_sqr::<D>(zero_product, low, evaluations.scratch, TierCeiling::Toom6);
        Layout::clear_destination_gaps(dst, split_len, packed_len, zero_len, 0, place_points);

        let BasePoints {
            one,
            two,
            four,
            eight,
            half,
            quarter,
            eighth,
        } = points;
        if place_points {
            let placed = Layout::split_destination_points(dst, split_len, packed_len, 0);
            let mut values = Values {
                one: placed.one,
                two: &mut *two,
                four: placed.four,
                eight: &mut *eight,
                half: placed.half,
                quarter: &mut *quarter,
                eighth: &mut *eighth,
            };
            let context = CouplingContext {
                zero: placed.zero,
                infinity: &[],
                split_len: split_width,
                degree: 14,
            };
            evaluations.evaluate_and_couple::<D>(&mut values, temporary, a, &context);
            Values::interpolate_values(values, temporary, add_mul_kernel);
            Values::reconstruct_alternating(
                dst,
                split_len,
                [eighth, quarter, two, eight],
                fast_paired_add_sub,
            );
        } else {
            // SAFETY: zero_len=2m is the initialized endpoint prefix.
            let (zero, _) = unsafe { dst.split_at_unchecked(zero_len) };
            let mut values = Values {
                one,
                two,
                four,
                eight,
                half,
                quarter,
                eighth,
            };
            let context = CouplingContext {
                zero,
                infinity: &[],
                split_len: split_width,
                degree: 14,
            };
            evaluations.evaluate_and_couple::<D>(&mut values, temporary, a, &context);
            Values::interpolate_and_reconstruct(dst, split_len, values, temporary, add_mul_kernel);
        }
    }

    /// Workspace in limbs required by [`Self::sqr`], or `None` on `usize` overflow.
    #[must_use]
    pub fn sqr_scratch_len<D: MulDispatch>(len: usize) -> Option<usize> {
        if !Widths::operand_has_eight_parts(len) {
            return D::sqr_scratch_len_default(len, TierCeiling::Toom6);
        }
        Layout::local_sqr_scratch_len::<D>(len)
    }
}
