//! Width, shared-prefix, and exact-quotient reductions before the GCD tower.

#![expect(
    unsafe_code,
    reason = "canonical widths, positive divisors, and bounded product carries prove unchecked access and arithmetic"
)]

use core::num::NonZeroUsize;

use core_anafis::Limb;

use crate::{arch::ArchKernels, div::Division, scratch::LimbSink};

use super::{Gcd, GcdDispatch};

impl Gcd {
    /// Resolves zero, unit, scalar, and two-limb reductions before the full tower.
    /// Wider pairs admit a shared high prefix or a certified native quotient.
    ///
    /// Returns `true` if `out` was populated with the exact GCD, or `false` if
    /// the caller must continue to Lehmer or half-GCD reduction.
    pub fn small_gcd_into<D: GcdDispatch>(
        left: &[Limb],
        right: &[Limb],
        out: &mut impl LimbSink,
    ) -> bool {
        if left.is_empty() {
            out.copy_from_limbs(right);
            return true;
        }
        if right.is_empty() {
            out.copy_from_limbs(left);
            return true;
        }
        // A unit operand determines gcd(1, x) before binary dispatch.
        if left == [1] || right == [1] {
            out.set_limb(1);
            return true;
        }
        let left_len = left.len();
        let right_len = right.len();
        // Equal native widths enter the register kernel. A scalar divisor
        // reduces its wider partner modulo its odd part before binary GCD.
        if left_len == right_len && left_len <= 2 {
            let [g0, g1] = Self::gcd_leaf_pair(left, right);
            if g1 == 0 {
                out.set_limb(g0);
            } else {
                out.copy_from_limbs(&[g0, g1]);
            }
            return true;
        }

        let diff_storage: [Limb; 2];
        let (large, small): (&[Limb], &[Limb]) = if right_len <= 2 && left_len >= right_len {
            (left, right)
        } else if left_len <= 2 {
            (right, left)
        } else {
            if left_len != right_len {
                return false;
            }
            // SAFETY: the equal lengths exceed two, so last>=2 exists in
            // both initialized spans under their immutable borrows.
            let (last, left_top, right_top) = unsafe {
                let last = left_len.unchecked_sub(1);
                (last, *left.get_unchecked(last), *right.get_unchecked(last))
            };
            if left_top != right_top {
                let (numerator, divisor, numerator_top, divisor_top, smaller) =
                    if left_top > right_top {
                        (left, right, left_top, right_top, right)
                    } else {
                        (right, left, right_top, left_top, left)
                    };
                if native_multiple(numerator, divisor, numerator_top, divisor_top) {
                    out.copy_from_limbs(smaller);
                    return true;
                }
                return false;
            }
            // Equal high parts give gcd(H*B^2+a, H*B^2+b) =
            // gcd(H*B^2+a, |a-b|); only the two low limbs differ.
            // SAFETY: last>=2 and both lengths exceed last, so 2..last
            // and both preceding low words are initialized and in bounds.
            let (first, second) = unsafe {
                // The top word is already equal; compare the middle prefix.
                if left.get_unchecked(2..last) != right.get_unchecked(2..last) {
                    return false;
                }
                (
                    (*left.get_unchecked(1), *left.get_unchecked(0)),
                    (*right.get_unchecked(1), *right.get_unchecked(0)),
                )
            };
            let (larger, smaller) = if first >= second {
                (first, second)
            } else {
                (second, first)
            };
            let (low, borrow) = larger.1.borrowing_sub(smaller.1, false);
            let (high, _) = larger.0.borrowing_sub(smaller.0, borrow);
            if low | high == 0 {
                out.copy_from_limbs(left);
                return true;
            }
            diff_storage = [low, high];
            let diff_slice = if high == 0 {
                &diff_storage[..1]
            } else {
                &diff_storage[..]
            };
            (left, diff_slice)
        };
        if let [scalar] = small {
            // SAFETY: both original inputs are nonzero, and `large` always
            // refers to an original input. Its low limb exists.
            let low = unsafe { *large.get_unchecked(0) };
            let y_tz = scalar.trailing_zeros();
            let common_twos = low.trailing_zeros().min(y_tz);
            if scalar.is_power_of_two() {
                // SAFETY: `common_twos <= y_tz < Limb::BITS`.
                out.set_limb(unsafe { 1_usize.unchecked_shl(common_twos) });
                return true;
            }
            // SAFETY: small is a nonzero single-limb operand; removing its
            // trailing zero bits leaves a positive odd native divisor.
            let divisor = unsafe { NonZeroUsize::new_unchecked(*scalar >> y_tz) };
            let g = Self::gcd_odd_limb::<D>(large, divisor);
            // SAFETY: `common_twos <= y_tz < Limb::BITS` and `g << common_twos` divides `*scalar`.
            out.set_limb(unsafe { g.unchecked_shl(common_twos) });
            return true;
        }

        // SAFETY: `small.len() == 1` returned above and `small.len() <= 2` holds
        // on every path here, so `small` is canonical of exact length 2 (`small[1] != 0`)
        // and `large.len() >= 2`. Register-only streaming remainder needs zero scratch.
        let divisor = unsafe { [*small.get_unchecked(0), *small.get_unchecked(1)] };
        let rem = Division::rem_2_limbs(large, divisor);
        let [g0, g1] = Self::gcd_2(divisor, rem);
        if g1 == 0 {
            out.set_limb(g0);
        } else {
            out.copy_from_limbs(&[g0, g1]);
        }
        true
    }
}

/// Certifies `numerator = q*divisor` without product storage for a native q.
/// Inputs have equal canonical widths above two limbs and
/// `numerator_top > divisor_top > 0`.
/// A leading quotient estimate selects a candidate; every word and the final
/// carry must match before `gcd(q*divisor,divisor)=divisor` determines the result.
fn native_multiple(
    numerator: &[Limb],
    divisor: &[Limb],
    numerator_top: Limb,
    divisor_top: Limb,
) -> bool {
    // SAFETY: the caller supplies positive, strictly ordered top words.
    let leading_gap = unsafe { numerator_top.unchecked_sub(divisor_top) };
    if leading_gap < divisor_top {
        return false;
    }
    // SAFETY: canonical nonzero top words give divisor_top>0. The high
    // numerator word is zero, below divisor_top, so the quotient fits a limb.
    let (quotient, _) = unsafe { ArchKernels::divrem_1_unchecked(numerator_top, 0, divisor_top) };
    let mut carry = 0;
    for (&expected, &input) in numerator.iter().zip(divisor) {
        let (word, next_carry) = input.carrying_mul(quotient, carry);
        if word != expected {
            return false;
        }
        carry = next_carry;
    }
    carry == 0
}
