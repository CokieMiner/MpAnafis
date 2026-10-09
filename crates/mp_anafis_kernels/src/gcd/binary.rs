//! Binary GCD for one- and two-limb operands.
//!
//! Reference: J. Stein, "Computational problems associated with Racah algebra",
//! Journal of Computational Physics 1(3), 397-405, 1967.
//! DOI: 10.1016/0021-9991(67)90047-2.

#![expect(
    unsafe_code,
    reason = "binary GCD validates operand widths and nonzero scalar divisors before limb access and reduction"
)]

use core::num::NonZeroUsize;

use core_anafis::Limb;

use super::Gcd;

impl Gcd {
    /// Computes the in-register GCD of two canonical slices of at most two
    /// limbs each, returning `[low, high]`.
    #[must_use]
    pub fn gcd_leaf_pair(left: &[Limb], right: &[Limb]) -> [Limb; 2] {
        debug_assert!(
            left.len() <= 2 && right.len() <= 2,
            "binary leaves accept at most two limbs"
        );
        let u0 = left.first().copied().unwrap_or(0);
        let u1 = left.get(1).copied().unwrap_or(0);
        let v0 = right.first().copied().unwrap_or(0);
        let v1 = right.get(1).copied().unwrap_or(0);
        if (u1 | v1) == 0 {
            return [Self::gcd_1(u0, v0), 0];
        }
        Self::gcd_2([u0, u1], [v0, v1])
    }

    /// In-register GCD for integers up to two limbs.
    #[must_use]
    pub fn gcd_2(mut u: [Limb; 2], mut v: [Limb; 2]) -> [Limb; 2] {
        if (u[0] | u[1]) == 0 {
            return v;
        }
        if (v[0] | v[1]) == 0 {
            return u;
        }

        let u_tz = trailing_zeros_2(u);
        let v_tz = trailing_zeros_2(v);
        let common_shift = if u_tz < v_tz { u_tz } else { v_tz };
        rshift_2(&mut u, u_tz);
        rshift_2(&mut v, v_tz);

        if u[1] == 0 || v[1] == 0 {
            return gcd_2_scalar(u, v, common_shift);
        }

        // Implicit least significant bit: both u and v are odd.
        // SAFETY: supported limb widths are 16, 32, and 64, all positive.
        let high_shift = unsafe { Limb::BITS.unchecked_sub(1) };
        let mut u0 = (u[0] >> 1) | (u[1] << high_shift);
        let mut u1 = u[1] >> 1;
        let mut v0 = (v[0] >> 1) | (v[1] << high_shift);
        let mut v1 = v[1] >> 1;

        if u1 != 0 || v1 != 0 {
            loop {
                let (diff0, b0) = u0.borrowing_sub(v0, false);
                // The implicit-one-bit encoding keeps both high limbs below B/2.
                // Their difference, including the low borrow, lies in [-B/2,B/2).
                // Its sign bit therefore gives the complete two-limb borrow.
                let (diff1, _) = u1.borrowing_sub(v1, b0);
                let vgtu = 0_usize.wrapping_sub(diff1 >> high_shift);

                if diff0 == 0 {
                    if diff1 == 0 {
                        let mut res = [(u0 << 1) | 1, (u1 << 1) | (u0 >> high_shift)];
                        Self::lshift_2(&mut res, common_shift);
                        return res;
                    }
                    let c = diff1.trailing_zeros();
                    v1 = v1.wrapping_add(vgtu & diff1);
                    u0 = (diff1 ^ vgtu).wrapping_sub(vgtu);
                    // SAFETY: diff1 is nonzero and represents a difference
                    // between high halves below B/2, so c + 1 < Limb::BITS.
                    u0 = unsafe { u0.unchecked_shr(c.unchecked_add(1)) };
                    u1 = 0;
                } else {
                    // SAFETY: diff0!=0 gives trailing_zeros < Limb::BITS <= 64.
                    let c = unsafe { diff0.trailing_zeros().unchecked_add(1) };
                    // v <-- min(u, v)
                    let (v0_new, c0) = v0.carrying_add(vgtu & diff0, false);
                    let (v1_new, _) = v1.carrying_add(vgtu & diff1, c0);
                    v0 = v0_new;
                    v1 = v1_new;

                    // u <-- |u - v|
                    u0 = (diff0 ^ vgtu).wrapping_sub(vgtu);
                    u1 = diff1 ^ vgtu;

                    if c == Limb::BITS {
                        u0 = u1;
                        u1 = 0;
                    } else {
                        // SAFETY: `0 < c < Limb::BITS` and `0 < complementary < Limb::BITS`.
                        unsafe {
                            let complementary = Limb::BITS.unchecked_sub(c);
                            u0 = u0.unchecked_shr(c) | u1.unchecked_shl(complementary);
                            u1 = u1.unchecked_shr(c);
                        }
                    }
                }
                // A nonzero high word excludes the unit state and retains
                // the wide state; neither terminal predicate needs its low word.
                if u1 != 0 {
                    continue;
                }
                if u0 == 0 {
                    // The implicit odd operand is one, so its GCD with v is one.
                    // SAFETY: both normalized inputs entered with nonzero high
                    // limbs, proving their removed shifts and common_shift are
                    // below Limb::BITS. Restoring this power of two fits a limb.
                    return [unsafe { 1_usize.unchecked_shl(common_shift) }, 0];
                }
                if v1 == 0 {
                    break;
                }
            }
        }

        while ((v0 | u0) & (1 << high_shift)) != 0 {
            let (diff0, borrow) = u0.overflowing_sub(v0);
            if diff0 == 0 {
                // The implicit odd value is 2*u0+1. Although the shifted
                // high limb is zero, u0's top bit still belongs to the high
                // limb of that reconstructed value.
                let mut res = [(u0 << 1) | 1, u0 >> high_shift];
                Self::lshift_2(&mut res, common_shift);
                return res;
            }
            let vgtu = if borrow { !0 } else { 0 };
            v0 = v0.wrapping_add(vgtu & diff0);
            u0 = (diff0 ^ vgtu).wrapping_sub(vgtu);
            // SAFETY: `diff0 != 0` proves `NonZeroUsize::new_unchecked` and `c < Limb::BITS`.
            let c = unsafe { NonZeroUsize::new_unchecked(diff0) }.trailing_zeros();
            // SAFETY: `c < Limb::BITS` as proved above.
            u0 = unsafe { (u0 >> 1).unchecked_shr(c) };
        }

        let g0 = Self::gcd_1((u0 << 1) | 1, (v0 << 1) | 1);
        let mut res = [g0, 0];
        Self::lshift_2(&mut res, common_shift);
        res
    }

    /// In-register binary GCD, with an initial remainder for a large bit gap.
    #[must_use]
    pub const fn gcd_1(mut u: Limb, mut v: Limb) -> Limb {
        if u == 0 {
            return v;
        }
        if v == 0 {
            return u;
        }

        let u_tz = u.trailing_zeros();
        let v_tz = v.trailing_zeros();
        let common_shift = if u_tz < v_tz { u_tz } else { v_tz };
        u >>= u_tz;
        v >>= v_tz;

        let (larger, smaller) = if u < v { (v, u) } else { (u, v) };
        if smaller == 1 {
            // SAFETY: nonzero inputs bound common_shift below Limb::BITS;
            // their GCD is exactly this retained power of two.
            return unsafe { 1_usize.unchecked_shl(common_shift) };
        }
        let (first_difference, smaller_odd) = if let Some(high) =
            larger.checked_shr(Self::BINARY_EUCLID_DIVISION_SHIFT)
            && high > smaller
        {
            // SAFETY: removing trailing zeros from nonzero inputs leaves
            // two positive odd operands, so the smaller divisor is nonzero.
            let remainder = unsafe { larger.checked_rem(smaller).unwrap_unchecked() };
            if remainder == 0 {
                // SAFETY: common_shift is a trailing-zero count of a nonzero
                // native input; the reconstructed GCD fits both original inputs.
                return unsafe { smaller.unchecked_shl(common_shift) };
            }
            let odd_remainder = remainder >> remainder.trailing_zeros();
            (
                // SAFETY: 0 < odd_remainder <= remainder < smaller. Both operands
                // are odd, so this ordered difference is positive and even.
                unsafe { NonZeroUsize::new_unchecked(smaller.unchecked_sub(odd_remainder)) },
                odd_remainder,
            )
        } else {
            if larger == smaller {
                // SAFETY: common_shift is below Limb::BITS, and restoring
                // the common factor gives a divisor of both original inputs.
                return unsafe { smaller.unchecked_shl(common_shift) };
            }
            (
                // SAFETY: the normalized operands are positive odd values, and
                // their established strict ordering gives a positive even difference.
                unsafe { NonZeroUsize::new_unchecked(larger.unchecked_sub(smaller)) },
                smaller,
            )
        };

        // Peel the first ordered subtraction before encoding the low one-bit.
        u = (first_difference.get() >> first_difference.trailing_zeros()) >> 1;
        v = smaller_odd >> 1;

        // SAFETY: common_shift<Limb::BITS follows from the nonzero inputs.
        // Restoring their shared factor gives the exact native GCD.
        unsafe { Self::binary_gcd_odd(u, v).unchecked_shl(common_shift) }
    }
    /// Computes an odd GCD from states `(odd-1)/2`, each strictly below `B/2`.
    /// A zero state denotes one and determines the result immediately.
    #[must_use]
    pub const fn binary_gcd_odd(mut left: Limb, mut right: Limb) -> Limb {
        if left == right {
            return (left << 1) | 1;
        }
        if left == 0 || right == 0 {
            return 1;
        }
        loop {
            // Compute both ordered differences in parallel and count trailing
            // zeros directly on `diff_rl` (`v_2(b - a) == v_2(a - b)`), which
            // remains live across the conditional select so x86-64 emits no
            // extra `neg` before `tzcnt`. The mandatory half-shift executes in
            // parallel with `tzcnt`, removing `+ 1` from the critical path.
            let (diff_lr, borrow) = left.overflowing_sub(right);
            let diff_rl = right.wrapping_sub(left);
            // SAFETY: unequal states give a nonzero difference below B/2, so
            // `tz <= Limb::BITS - 2 < Limb::BITS` and shifting `abs >> 1` by
            // `tz` equals `abs >> (tz + 1)` without overflow or mask overhead.
            let tz = unsafe { NonZeroUsize::new_unchecked(diff_rl) }.trailing_zeros();
            if borrow {
                right = left;
                left = diff_rl;
            } else {
                left = diff_lr;
            }
            // SAFETY: `tz < Limb::BITS` as proved above.
            left = unsafe { (left >> 1).unchecked_shr(tz) };
            if left == 0 || left == right {
                break;
            }
        }
        (left << 1) | 1
    }

    /// Shifts a two-limb value left by `shift` bits in place.
    pub const fn lshift_2(u: &mut [Limb; 2], shift: u32) {
        if shift == 0 {
            return;
        }
        if shift >= Limb::BITS {
            // SAFETY: branch guarantees shift >= Limb::BITS.
            let bit_shift = unsafe { shift.unchecked_sub(Limb::BITS) };
            if bit_shift >= Limb::BITS {
                *u = [0, 0];
            } else {
                // SAFETY: 0 <= bit_shift < Limb::BITS.
                u[1] = unsafe { u[0].unchecked_shl(bit_shift) };
                u[0] = 0;
            }
            return;
        }
        // SAFETY: 0 < shift < Limb::BITS.
        let carry_shift = unsafe { Limb::BITS.unchecked_sub(shift) };
        // SAFETY: both shift and carry_shift are strictly below Limb::BITS.
        unsafe {
            u[1] = u[1].unchecked_shl(shift) | u[0].unchecked_shr(carry_shift);
            u[0] = u[0].unchecked_shl(shift);
        }
    }
}

/// Resolves positive odd two-word operands when at least one fits a word.
/// The common shift is the factor removed from their original magnitudes.
fn gcd_2_scalar(u: [Limb; 2], v: [Limb; 2], common_shift: u32) -> [Limb; 2] {
    let odd = if (u[1] | v[1]) == 0 {
        Gcd::gcd_1(u[0], v[0])
    } else if u[1] == 0 {
        // SAFETY: normalization retained a positive odd magnitude. With a
        // zero high word, its low word is the positive scalar divisor.
        let divisor = unsafe { NonZeroUsize::new_unchecked(u[0]) };
        Gcd::gcd_odd_limb_2(v, divisor)
    } else {
        // SAFETY: the caller proves at least one high word is zero; u's
        // is nonzero here, so v is a positive odd one-word magnitude.
        let divisor = unsafe { NonZeroUsize::new_unchecked(v[0]) };
        Gcd::gcd_odd_limb_2(u, divisor)
    };
    let mut result = [odd, 0];
    Gcd::lshift_2(&mut result, common_shift);
    result
}

const fn trailing_zeros_2(u: [Limb; 2]) -> u32 {
    if u[0] != 0 {
        u[0].trailing_zeros()
    } else if u[1] != 0 {
        // SAFETY: a nonzero high limb has fewer than Limb::BITS trailing
        // zeros; their sum is below 2*Limb::BITS <= 128.
        unsafe { u[1].trailing_zeros().unchecked_add(Limb::BITS) }
    } else {
        // SAFETY: twice the supported limb width is at most 128.
        unsafe { Limb::BITS.unchecked_mul(2) }
    }
}

const fn rshift_2(u: &mut [Limb; 2], shift: u32) {
    if shift == 0 {
        return;
    }
    if shift >= Limb::BITS {
        // SAFETY: branch guarantees shift >= Limb::BITS.
        let bit_shift = unsafe { shift.unchecked_sub(Limb::BITS) };
        if bit_shift >= Limb::BITS {
            *u = [0, 0];
        } else {
            // SAFETY: 0 <= bit_shift < Limb::BITS.
            u[0] = unsafe { u[1].unchecked_shr(bit_shift) };
            u[1] = 0;
        }
        return;
    }
    // SAFETY: 0 < shift < Limb::BITS.
    let carry_shift = unsafe { Limb::BITS.unchecked_sub(shift) };
    // SAFETY: both shift and carry_shift are strictly below Limb::BITS.
    unsafe {
        u[0] = u[0].unchecked_shr(shift) | u[1].unchecked_shl(carry_shift);
        u[1] = u[1].unchecked_shr(shift);
    }
}
