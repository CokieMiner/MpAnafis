//! Fixed-exponent scaling and half-ring factors for Fermat coefficients.
//!
//! Mixed ITFT columns multiply by two or its inverse. These fixed exponents
//! require one data shift and bounded guard corrections. Square-root twists
//! use a fused half-ring rotation and subtraction.

#![expect(
    unsafe_code,
    reason = "Positive limb-aligned rings supply complete coefficients; guard and carry bounds justify every scaling correction"
)]

use core_anafis::Limb;

use crate::arch::ArchKernels;

use super::{SsaCarry, SsaRing};

impl SsaRing {
    /// Computes `(2^(n/2) - 1) * src` with a fused rotation and subtraction.
    ///
    /// For `R = 2^(n/2)`, write `src = L + R*H + g*R^2`. Since `R^2 = -1`,
    /// the result is `(g - L - H) + R*(L - H - g)`. Writing `L + H = S + c1*R`
    /// gives `g - L - H = !S + (g + 1) - (c1 + 1)*R`, so the low half takes a
    /// single 1-bit carry pass and the high half delegates `L - H` directly to
    /// `ArchKernels::sub_limbs_3_unchecked`. An odd data-limb count uses the
    /// general half-limb shift kernel.
    ///
    /// # Safety
    /// `mod_bits` is a positive limb multiple. Both disjoint buffers contain
    /// `coeff_limbs(mod_bits)` initialized limbs; the input guard is at most one.
    pub unsafe fn half_ring_sub_from(dst: &mut [Limb], src: &[Limb], mod_bits: usize) {
        let ml = Self::mod_limbs(mod_bits);
        if !ml.is_multiple_of(2) {
            // SAFETY: the caller proves complete disjoint coefficients and the
            // half-ring exponent is below the 2n period, even for an odd limb count.
            unsafe {
                Self::shift_from(dst, src, mod_bits >> 1, mod_bits);
                Self::sub_in_place(dst, src, mod_bits);
            }
            return;
        }

        let half = ml >> 1;
        // SAFETY: both complete coefficients contain ml data limbs and a
        // guard; positive even ml supplies two equal nonempty data halves.
        let ((source_low, source_high), source_guard, (data, destination_guard)) = unsafe {
            let (source_data, source_guard) = src.split_at_unchecked(ml);
            (
                source_data.split_at_unchecked(half),
                source_guard,
                dst.split_at_mut_unchecked(ml),
            )
        };
        // SAFETY: the complete source includes its guard at ml.
        let guard = unsafe { *source_guard.get_unchecked(0) };
        debug_assert!(guard <= 1, "the source is semi-normalized");
        // SAFETY: positive even ml partitions the complete data into two halves.
        let (low, high) = unsafe { data.split_at_mut_unchecked(half) };

        // Low half: write `!((L + H) mod R)` in one 1-bit carry pass, then add
        // `guard + 1` so `g - L - H = low - ((c1 + 1) - c2) * R`.
        let mut carry = false;
        for index in 0..half {
            // SAFETY: `index < half` and all three halves have exact length `half`.
            let (left, right, output) = unsafe {
                (
                    *source_low.get_unchecked(index),
                    *source_high.get_unchecked(index),
                    low.get_unchecked_mut(index),
                )
            };
            let (sum, next_carry) = left.carrying_add(right, carry);
            *output = !sum;
            carry = next_carry;
        }
        // SAFETY: guard <= 1, so guard + 1 <= 2.
        let low_add_carry = SsaCarry::add_limb_in_place(low, unsafe { guard.unchecked_add(1) });
        // SAFETY: carry in {0, 1} and low_add_carry in {0, 1}, so (carry + 1) >= low_add_carry
        // and low_borrow in 0..=2; adding guard <= 1 yields high_sub in 0..=3.
        let high_sub = unsafe {
            Limb::from(carry)
                .unchecked_add(1)
                .unchecked_sub(low_add_carry)
                .unchecked_add(guard)
        };

        // High half: `L - H - (low_borrow + g)` using the arch subtraction kernel.
        // SAFETY: high, source_low, and source_high are disjoint nonempty half-limb spans.
        let b1 = unsafe {
            ArchKernels::sub_limbs_3_unchecked(
                high.as_mut_ptr(),
                source_low.as_ptr(),
                source_high.as_ptr(),
                half,
            )
        };
        let b2 = SsaCarry::sub_limb_in_place(high, high_sub);
        // SAFETY: b1, b2 in {0, 1}, so final_borrow in 0..=2.
        let final_borrow = unsafe { b1.unchecked_add(b2) };

        // Since `-R^2 = 1`, add `final_borrow` back at limb 0. If that carries
        // out of all `ml` data limbs, `tail` wrapped to all zeros and `first`
        // lies in `{0, 1}`: `0` is canonical `-1` (guard 1), while `1` represents
        // `1 + 2^n = 0 mod (2^n + 1)` (first = 0, guard = 0).
        // SAFETY: positive even ml gives a first data limb and disjoint guard.
        unsafe {
            let (first, tail) = data.split_first_mut().unwrap_unchecked();
            let (corrected, carry_out) = first.overflowing_add(final_borrow);
            *first = corrected;
            if carry_out && SsaCarry::propagate_carry(tail) {
                *destination_guard.get_unchecked_mut(0) = Limb::from(*first == 0);
                *first = 0;
            } else {
                *destination_guard.get_unchecked_mut(0) = 0;
            }
        }
    }

    /// Multiplies a coefficient by two modulo `2^n + 1`.
    ///
    /// For `x = d + g*2^n`, shifting the data gives `2d = e + c*2^n`.
    /// The combined guard `h = 2g+c` lies in `0..=3`. Subtracting
    /// `max(h-1,0)*(2^n+1)` leaves a semi-normalized coefficient.
    ///
    /// # Safety
    /// `mod_bits` is positive and limb-aligned. The destination contains a
    /// complete initialized coefficient whose guard is at most one.
    pub unsafe fn double_in_place(dst: &mut [Limb], mod_bits: usize) {
        let ml = Self::mod_limbs(mod_bits);
        // SAFETY: the complete coefficient supplies ml data limbs and a guard.
        let (data, high) = unsafe { dst.split_at_mut_unchecked(ml) };
        // SAFETY: the complete coefficient contains its guard immediately
        // after the nonempty data span. The two spans are disjoint.
        let guard = unsafe { high.get_unchecked_mut(0) };
        debug_assert!(*guard <= 1, "a semi-normalized guard is at most one");
        // SAFETY: data is an initialized, aligned, exclusive ml-limb span;
        // ml >= 1 and 1 < Limb::BITS on all supported pointer widths.
        let carry = unsafe { ArchKernels::lshift_unchecked(data.as_mut_ptr(), ml, 1) };
        // SAFETY: guard<=1 and carry<=1, so 2*guard+carry<=3.
        let combined = unsafe { guard.unchecked_mul(2).unchecked_add(carry) };
        let adjustment = combined.saturating_sub(1);
        *guard = Limb::from(combined != 0);
        // SAFETY: the positive ring width gives at least one data limb, and
        // splitting it preserves exclusive access to the remaining data.
        let (first, tail) = unsafe { data.split_first_mut().unwrap_unchecked() };
        let (low, borrow) = first.overflowing_sub(adjustment);
        *first = low;
        if borrow && SsaCarry::propagate_borrow(tail) {
            // An escaping borrow requires adjustment > 0, hence guard == 1.
            // Subtracting through that guard leaves zero without underflow.
            *guard = 0;
        }
    }

    /// Divides a coefficient by two modulo the odd modulus `2^n + 1`.
    ///
    /// Let `x = d + g*2^n` and `b = d mod 2`. The integer
    /// `(x + b*(2^n+1))/2 = floor(d/2) + (g+b)*2^(n-1) + b`
    /// represents `x/2` in the ring.
    ///
    /// # Safety
    /// `mod_bits` is positive and limb-aligned. The destination contains a
    /// complete initialized coefficient whose guard is at most one.
    pub unsafe fn halve_in_place(dst: &mut [Limb], mod_bits: usize) {
        let ml = Self::mod_limbs(mod_bits);
        // SAFETY: the complete coefficient supplies ml data limbs and a guard.
        let (data, high) = unsafe { dst.split_at_mut_unchecked(ml) };
        // SAFETY: the complete coefficient contains the guard after its
        // nonempty data span. Both mutable partitions are disjoint.
        let guard = unsafe { high.get_unchecked_mut(0) };
        debug_assert!(*guard <= 1, "a semi-normalized guard is at most one");
        // SAFETY: the positive ring width establishes the first data limb.
        let odd = unsafe { *data.get_unchecked(0) } & 1;
        let top = (*guard ^ odd).wrapping_shl(Limb::BITS - 1);
        *guard &= odd;
        // SAFETY: data is an initialized, aligned, exclusive ml-limb span;
        // ml >= 1 and 0 < 1 < Limb::BITS on every supported pointer width.
        let _ = unsafe { ArchKernels::rshift_unchecked(data.as_mut_ptr(), ml, 1) };
        // SAFETY: ml >= 1, so a last data limb exists. Its top bit is clear
        // after the logical shift; inserting top is the exact bounded sum.
        unsafe {
            *data.last_mut().unwrap_unchecked() |= top;
        }
        // SAFETY: the first data limb exists and is disjoint from its tail.
        let (first, tail) = unsafe { data.split_first_mut().unwrap_unchecked() };
        let (low, carry) = first.overflowing_add(odd);
        *first = low;
        if carry && SsaCarry::propagate_carry(tail) {
            // A carry through all data limbs requires the inserted top bit,
            // which proves the previous guard was zero. The result guard is one.
            *guard = 1;
        }
    }
}
