//! Recursive high products with bounded error from omitted low blocks.

#![expect(
    unsafe_code,
    reason = "Materialized operand widths and bounded recursive splits establish disjoint initialized blocks, cross products, and certification guards"
)]

use core::{mem::MaybeUninit, num::NonZeroUsize, slice::from_raw_parts_mut};

use core_anafis::Limb;

use crate::{add::Addition, arch::ArchKernels};

use super::{Diagonals, HighProduct, MulDispatch, MulScratch};

/// Sealed recursive high-product block implementation on [`HighProduct`].
impl HighProduct {
    /// Work bound for a materialized operand in [`Self::high_product_blocks`];
    /// leaves need no arena.
    #[must_use]
    pub const fn blocks_scratch_len<D: MulDispatch>(operand: &[Limb]) -> usize {
        let smaller = operand.len();
        if smaller < Self::recursive_threshold::<D>() {
            0
        } else {
            // SAFETY: the slice spans at most isize::MAX bytes and each limb
            // occupies at least two bytes. Twice its length fits usize.
            unsafe { smaller.unchecked_mul(2) }
        }
    }

    /// Forms a lower high approximation, retaining two certification digits.
    ///
    /// For radix `R`, put `c = skip - 2` and split `A = A0 + R^s * A1`,
    /// `B = B0 + R^s * B1` with `2s <= c`. Let `Ah = floor(A1 / R^(c - 2s))`,
    /// and define `Bh` symmetrically. The retained sum is
    /// `floor(A1 * B1 / R^(c - 2s)) + floor(Ah * B0 / R^s) + floor(A0 * Bh / R^s)`.
    /// Omitted terms lose at most five units, plus at most one per recursive
    /// cross approximation, giving a uniform bound of seven at every level.
    ///
    /// # Safety
    ///
    /// Nonempty initialized inputs, `output`, `work`, and `mul_scratch` are
    /// pairwise disjoint; `min(a.len(), b.len()) <= skip < a.len() + b.len()`.
    /// `output` reserves `a.len() + b.len()` writable limbs and `work` covers
    /// the pending descendant spans under [`Self::blocks_scratch_len`].
    pub unsafe fn high_product_blocks<D: MulDispatch>(
        a: &[Limb],
        b: &[Limb],
        skip: usize,
        output: &mut [MaybeUninit<Limb>],
        work: &mut [MaybeUninit<Limb>],
        mul_scratch: &mut MulScratch,
    ) -> (usize, usize) {
        // SAFETY: two materialized limb counts fit usize on every target.
        let total = unsafe { a.len().unchecked_add(b.len()) };
        let smaller = a.len().min(b.len());
        if smaller < Self::recursive_threshold::<D>() {
            if skip < 3 {
                // SAFETY: the caller reserves the complete disjoint output span.
                unsafe {
                    let _ = D::mul_nonempty_distinct_into_uninit(a, b, output, mul_scratch);
                }
                return (skip, total);
            }
            // SAFETY: operands are nonempty and output covers total - cut.
            let width = unsafe {
                let cut = skip.unchecked_sub(2);
                let width = total.unchecked_sub(cut);
                Diagonals::high_product_diagonals(a, b, cut, output.get_unchecked_mut(..width));
                width
            };
            return (2, width);
        }
        // SAFETY: skip >= smaller >= 6 makes both low guards unconditional at
        // recursive widths; skip < total bounds the retained product width.
        let cut = unsafe { skip.unchecked_sub(2) };
        let small = D::mulders_small_len::<3>(smaller);
        // SAFETY: smaller >= 6 and skip >= smaller give 0 < small <= smaller / 3
        // and 2 * small <= skip - 2. All input partitions are nonempty and bounded.
        let (a0, a1, b0, b1, offset, top_start, product_len) = unsafe {
            let (a0, a1) = a.split_at_unchecked(small);
            let (b0, b1) = b.split_at_unchecked(small);
            (
                a0,
                a1,
                b0,
                b1,
                cut.unchecked_sub(small.unchecked_mul(2)),
                cut.unchecked_sub(small),
                total.unchecked_sub(small.unchecked_mul(2)),
            )
        };
        let (a_width, b_width) = (a1.len(), b1.len());
        debug_assert!(
            a_width >= 4 && b_width >= 4,
            "small <= smaller / 3 and smaller >= 6 leave at least four high limbs"
        );
        // SAFETY: a1 and b1 are nonempty, initialized, and disjoint; output
        // covers their product_len = total - 2 * small limbs.
        let full = unsafe {
            D::mul_nonempty_distinct_into_uninit(
                a1,
                b1,
                output.get_unchecked_mut(..product_len),
                mul_scratch,
            )
        };
        // SAFETY: offset = cut - 2 * small < product_len leaves total - cut digits.
        let retained = unsafe { full.get_unchecked_mut(offset..) };
        for (outer, low, tail_width) in [(a, b0, b_width), (b, a0, a_width)] {
            if top_start >= outer.len() {
                continue;
            }
            // SAFETY: comparison bounds the nonempty high prefix; work covers
            // this child's product width followed by all recursive descendants.
            let (high, high_width, child, child_work) = unsafe {
                let high = outer.get_unchecked(top_start..);
                let high_width = NonZeroUsize::new_unchecked(high.len());
                let child_len = high_width.get().unchecked_add(small);
                let (child, child_work) = work.split_at_mut_unchecked(child_len);
                (high, high_width, child, child_work)
            };
            // SAFETY: low has small limbs, high is nonempty, and small is
            // below their total width. All four owners are disjoint.
            let (start, _) = unsafe {
                Self::high_product_blocks::<D>(high, low, small, child, child_work, mul_scratch)
            };
            // SAFETY: skipping small limbs from high.len() + small leaves
            // exactly high_width > 0 initialized digits starting at start.
            let cross = unsafe { child.as_ptr().add(start).cast::<Limb>() };
            let carry = if high_width.get() < 2 {
                // SAFETY: high_width == 1 lies within both initialized spans.
                unsafe {
                    let first_output = retained.first_mut().unwrap_unchecked();
                    let (sum, overflow) = first_output.overflowing_add(cross.read());
                    *first_output = sum;
                    Limb::from(overflow)
                }
            } else {
                // SAFETY: both disjoint initialized spans cover high_width limbs.
                unsafe {
                    ArchKernels::add_limbs_unchecked(retained.as_mut_ptr(), cross, high_width.get())
                }
            };
            // SAFETY: retained.len() - high_width == tail_width >= 4; nonnegative
            // partial sums cannot overflow the product width.
            let higher = unsafe {
                from_raw_parts_mut(retained.as_mut_ptr().add(high_width.get()), tail_width)
            };
            let overflow = Addition::propagate_carry(higher, carry);
            debug_assert_eq!(
                overflow, 0,
                "the lower high-product sum fits its retained width"
            );
        }
        // SAFETY: full high block initialized product_len digits, and offset + 2
        // skips both low certification guards.
        unsafe { (offset.unchecked_add(2), product_len) }
    }
}
