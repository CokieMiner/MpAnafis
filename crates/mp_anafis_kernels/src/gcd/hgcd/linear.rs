//! Paired scalar dot products with coefficient-bounded carries and guards.

#![expect(
    unsafe_code,
    reason = "coefficient sums bound complete dot products and disjoint write guards initialize every output limb"
)]

use core_anafis::Limb;

use crate::{
    arch::ArchKernels,
    scratch::{LimbSink, ScratchBuffer},
};

use super::Gcd;

impl Gcd {
    /// Writes two scalar dot products `out_first = left*first_left + right*first_right`
    /// and `out_second = left*second_left + right*second_right`.
    ///
    /// Evaluating each output sequentially keeps every active pointer, scalar,
    /// and carry in GPRs (eliminating inner-loop stack spills) while the second
    /// pass reads `left` and `right` straight from L1 cache and selects its
    /// carry width (`c_left + c_right <= B`) independently.
    #[expect(
        clippy::too_many_arguments,
        reason = "two destinations and two source vectors share four scalar coefficients"
    )]
    pub fn assign_linear_combinations(
        out_first: &mut ScratchBuffer,
        out_second: &mut ScratchBuffer,
        left: &[Limb],
        right: &[Limb],
        first_left: Limb,
        first_right: Limb,
        second_left: Limb,
        second_right: Limb,
    ) {
        Self::assign_linear_combination(out_first, left, first_left, right, first_right);
        Self::assign_linear_combination(out_second, left, second_left, right, second_right);
    }

    /// Writes `out = left * left_scalar + right * right_scalar` in a single
    /// write-only traversal, choosing 1-limb (`c0 + c1 <= B`) or 2-limb carry.
    pub fn assign_linear_combination(
        out: &mut ScratchBuffer,
        left: &[Limb],
        left_scalar: Limb,
        right: &[Limb],
        right_scalar: Limb,
    ) {
        let (sum, ov) = left_scalar.overflowing_add(right_scalar);
        if !ov || sum == 0 {
            assign_linear_one::<true>(out, left, right, left_scalar, right_scalar);
        } else {
            assign_linear_one::<false>(out, left, right, left_scalar, right_scalar);
        }
    }
}

/// Initializes `out = left * left_scalar + right * right_scalar` in a single
/// write-only traversal with one (`NATIVE_COLUMN`) or two carry guards.
///
/// `NATIVE_COLUMN` requires `left_scalar + right_scalar <= B`.
#[inline(never)]
fn assign_linear_one<const NATIVE_COLUMN: bool>(
    out: &mut ScratchBuffer,
    left_limbs: &[Limb],
    right_limbs: &[Limb],
    left_scalar: Limb,
    right_scalar: Limb,
) {
    let left_active = if left_scalar == 0 {
        &[][..]
    } else {
        left_limbs
    };
    let right_active = if right_scalar == 0 {
        &[][..]
    } else {
        right_limbs
    };
    let common = left_active.len().min(right_active.len());
    let width = left_active.len().max(right_active.len());
    if width == 0 {
        out.clear();
        return;
    }
    let guards = if NATIVE_COLUMN { 1 } else { 2 };
    // SAFETY: Limb slices occupy at most isize::MAX bytes, and each limb
    // has at least two bytes. Adding one or two guards therefore fits usize.
    let capacity = unsafe { width.unchecked_add(guards) };
    let dst = out.prepare_write(capacity).as_mut_ptr().cast::<Limb>();

    let mut carry_lo: Limb = 0;
    let mut carry_hi = false;

    for index in 0..common {
        // SAFETY: index < common bounds both initialized source reads.
        let (a, b) = unsafe {
            (
                *left_active.get_unchecked(index),
                *right_active.get_unchecked(index),
            )
        };
        let (p1_lo, p1_hi) = a.carrying_mul(left_scalar, carry_lo);
        let (p2_lo, p2_hi) = ArchKernels::mul_limb_lo_hi(b, right_scalar);
        let (lo, c0) = p1_lo.carrying_add(p2_lo, false);
        let (hi0, ov0) = p1_hi.carrying_add(p2_hi, c0);
        if NATIVE_COLUMN {
            debug_assert!(!ov0, "native column sum must fit a single-limb carry");
            carry_lo = hi0;
        } else {
            // p1_hi <= B - 1 (with c0 == false whenever p1_hi == B - 1) and
            // p2_hi <= B - 2 bound p1_hi + p2_hi + c0 + carry_hi <= 2B - 2,
            // so ov0 and ov1 cannot both be true.
            let (hi1, ov1) = hi0.carrying_add(0, carry_hi);
            carry_lo = hi1;
            carry_hi = ov0 | ov1;
        }
        // SAFETY: prepare_write reserved capacity > width >= common disjoint limbs.
        unsafe {
            *dst.add(index) = lo;
        }
    }

    let (longer, scalar) = if left_active.len() > right_active.len() {
        (left_active, left_scalar)
    } else {
        (right_active, right_scalar)
    };
    for index in common..width {
        // SAFETY: longer.len() == width bounds this initialized source read.
        let value = unsafe { *longer.get_unchecked(index) };
        let (lo, hi) = value.carrying_mul(scalar, carry_lo);
        if NATIVE_COLUMN {
            carry_lo = hi;
        } else {
            let (next_lo, next_hi) = hi.carrying_add(0, carry_hi);
            carry_lo = next_lo;
            carry_hi = next_hi;
        }
        // SAFETY: index < width < capacity and destination is disjoint.
        unsafe {
            *dst.add(index) = lo;
        }
    }

    // SAFETY: loops initialized 0..width; guard writes complete 0..capacity before commit_len.
    unsafe {
        *dst.add(width) = carry_lo;
        if !NATIVE_COLUMN {
            *dst.add(width.unchecked_add(1)) = Limb::from(carry_hi);
        }
        out.commit_len(capacity);
    }
    out.normalize();
}
