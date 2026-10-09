//! Odd-scalar GCD through exact residues or radix-equivalent cancellation.

#![expect(
    unsafe_code,
    reason = "positive odd divisors bound cancellation carries, initialized input spans, and ordered terminal binary-GCD differences"
)]

use core::num::NonZeroUsize;

use core_anafis::Limb;

use crate::{arch::ArchKernels, div::Division};

use super::{Gcd, GcdDispatch};

impl Gcd {
    /// Reduces at least two initialized limbs against a positive odd divisor.
    ///
    /// Cancellation gives `A-Q*d=B^(len-1)*(last-carry)`, with `0<=carry<d`.
    /// Since B is invertible modulo d, `gcd(A,d)=gcd(abs(last-carry),d)`.
    /// Long inputs share exact blocked remainder kernels. Rejected tiers retain
    /// radix-inverse cancellation, whose result preserves the GCD.
    #[must_use]
    pub fn gcd_odd_limb<D: GcdDispatch>(numerator: &[Limb], denominator: NonZeroUsize) -> Limb {
        let divisor = denominator.get();
        debug_assert!(numerator.len() >= 2, "multi-limb scalar reduction");
        debug_assert_eq!(divisor & 1, 1, "positive odd divisor");
        if divisor == 1 {
            return 1;
        }
        let residue = odd_limb_residue::<D>(numerator, denominator);
        finish_odd_limb_gcd(residue, divisor)
    }

    /// Reduces a two-limb magnitude against a positive odd divisor without
    /// entering the blocked remainder dispatcher.
    ///
    /// One radix cancellation eliminates the low limb (`low + high*B - q*d =
    /// B*(high - carry)` with `0 <= carry < d`), leaving a single scalar
    /// difference whose GCD with `d` equals `gcd(numerator, d)`.
    #[must_use]
    pub fn gcd_odd_limb_2(numerator: [Limb; 2], denominator: NonZeroUsize) -> Limb {
        let divisor = denominator.get();
        debug_assert_eq!(divisor & 1, 1, "positive odd divisor");
        if divisor == 1 {
            return 1;
        }
        let inverse = Division::modular_inverse_limb(divisor);
        let (_, carry) = ArchKernels::mul_limb_lo_hi(numerator[0].wrapping_mul(inverse), divisor);
        let residue = reduce_cancel_diff(numerator[1].abs_diff(carry), divisor, inverse);
        finish_odd_limb_gcd(residue, divisor)
    }
}

/// Finishes `gcd(residue, divisor)` for `0 <= residue < divisor` and odd `divisor >= 3`.
#[inline]
const fn finish_odd_limb_gcd(mut residue: Limb, divisor: Limb) -> Limb {
    if residue == 0 {
        return divisor;
    }
    residue >>= residue.trailing_zeros();
    // SAFETY: 0<residue<divisor and both operands are odd. Their ordered
    // positive even difference permits the first binary step directly.
    let first_difference = unsafe { NonZeroUsize::new_unchecked(divisor.unchecked_sub(residue)) };
    let left = (first_difference.get() >> first_difference.trailing_zeros()) >> 1;
    Gcd::binary_gcd_odd(left, residue >> 1)
}

/// Reduces a cancellation difference into `[0, divisor)` preserving `gcd(., divisor)`.
#[inline]
const fn reduce_cancel_diff(mut difference: Limb, divisor: Limb, inverse: Limb) -> Limb {
    if difference >= divisor {
        // SAFETY: this branch proves the subtraction is nonnegative.
        let reduced = unsafe { difference.unchecked_sub(divisor) };
        if reduced < divisor {
            difference = reduced;
        } else {
            // difference-q*d=-high*B. The radix is a unit modulo d,
            // so this high word preserves the GCD and lies below d.
            (_, difference) =
                ArchKernels::mul_limb_lo_hi(difference.wrapping_mul(inverse), divisor);
        }
    }
    difference
}

/// Selects an exact blocked remainder or a GCD-equivalent radix cancellation.
fn odd_limb_residue<D: GcdDispatch>(numerator: &[Limb], denominator: NonZeroUsize) -> Limb {
    let divisor = denominator.get();
    if numerator.len() >= D::GCD_SCALAR_BLOCK_THRESHOLD
        && let Some(remainder) =
            // SAFETY: gcd_odd_limb resolved one, so this odd divisor is at least
            // three. Its input has at least two initialized limbs, independently
            // of a tuned threshold as small as one; this branch proves admission.
            unsafe { Division::blocked_limb_remainder::<D>(numerator, denominator) }
    {
        return remainder;
    }
    let inverse = Division::modular_inverse_limb(divisor);
    // SAFETY: at least two initialized limbs prove last_index>=1.
    // Both endpoints and the intervening initialized range exist.
    let (first, middle, last) = unsafe {
        let index = numerator.len().unchecked_sub(1);
        (
            *numerator.get_unchecked(0),
            numerator.get_unchecked(1..index),
            *numerator.get_unchecked(index),
        )
    };
    let (_, mut carry) = ArchKernels::mul_limb_lo_hi(first.wrapping_mul(inverse), divisor);
    for &limb in middle {
        let (difference, borrow) = limb.overflowing_sub(carry);
        let quotient = difference.wrapping_mul(inverse);
        let (_, high) = ArchKernels::mul_limb_lo_hi(quotient, divisor);
        // high=d-1 forces low<=B-d, whereas a borrow forces
        // difference>=B-d+1; these cannot occur together.
        // SAFETY: high+borrow<d<=Limb::MAX preserves the carry bound.
        carry = unsafe { high.unchecked_add(Limb::from(borrow)) };
    }
    reduce_cancel_diff(last.abs_diff(carry), divisor, inverse)
}
