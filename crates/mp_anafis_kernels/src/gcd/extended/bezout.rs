//! Extended Euclid and modular inversion.
//!
//! Recursive HGCD blocks and Lehmer batches reduce the operands in
//! [`Gcd::compute_extended_euclid_core`]. This module reconstructs coefficient magnitudes and
//! handles single-limb inputs.
//!
//! References:
//! - D. H. Lehmer, "Euclid's Algorithm for Large Numbers", The American Mathematical
//!   Monthly, Vol. 45, No. 4, pp. 227–233, Apr. 1938. DOI: 10.2307/2302609.

#![expect(
    unsafe_code,
    reason = "normalized coefficient and modulus shapes establish initialized limb access and nonzero scalar divisors"
)]

use core::cmp::Ordering;

use core_anafis::Limb;

use crate::{
    add::Addition,
    div::{DivScratch, Division},
    scratch::{LimbSink, ScratchBuffer},
};

use super::{Gcd, GcdDispatch};

impl Gcd {
    /// Computes the modular inverse of canonical `value` modulo nonzero
    /// canonical `modulus`, writing the canonical residue in `[0, modulus)` to
    /// `out` and returning `true` when invertible.
    ///
    /// Returns `false` without guaranteeing `out` when `gcd(value, modulus) != 1`.
    #[expect(
        clippy::too_many_lines,
        reason = "top-down modular inverse dispatch keeps unit, predecessor, scalar, close-prefix, and extended-Euclid paths in one readable flow"
    )]
    pub fn mod_inverse_into<D: GcdDispatch>(
        value: &[Limb],
        modulus: &[Limb],
        out: &mut impl LimbSink,
        scratch: &mut DivScratch,
    ) -> bool {
        debug_assert!(
            !modulus.is_empty(),
            "modular inversion requires a non-zero modulus"
        );
        if modulus == [1] {
            out.clear();
            return true;
        }
        if value.is_empty() {
            return false;
        }

        // The units 1 and -1 have themselves as inverses. The predecessor check
        // is limb-wise so the common `a = m - 1` case avoids extended-GCD state
        // and a temporary subtraction of the modulus.
        if value == [1] {
            out.set_limb(1);
            return true;
        }
        if is_modulus_predecessor(value, modulus) {
            out.copy_from_limbs(value);
            return true;
        }

        if let [scalar_modulus] = modulus {
            let numerator = if let [scalar] = value {
                *scalar
            } else {
                let mut unused = ScratchBuffer::new();
                Division::div_rem_1::<D, false>(value, *scalar_modulus, &mut unused)
            };
            let (gcd_val, coefficient, _, negative) =
                Self::extended_gcd_limb(numerator, *scalar_modulus);
            if gcd_val != 1 {
                return false;
            }
            debug_assert_ne!(coefficient, 0, "an inverse modulo m > 1 is nonzero");
            let residue = if negative {
                // SAFETY: the coprime surviving Euclidean coefficient
                // satisfies 0 < coefficient < scalar_modulus.
                unsafe { scalar_modulus.unchecked_sub(coefficient) }
            } else {
                coefficient
            };
            out.set_limb(residue);
            return true;
        }

        if let [scalar] = value {
            let mut unused = ScratchBuffer::new();
            let remainder = Division::div_rem_1::<D, false>(modulus, *scalar, &mut unused);
            let (gcd, native_cofactor, _, tail_negative) =
                Self::extended_gcd_limb(remainder, *scalar);
            if gcd != 1 {
                return false;
            }
            // For r*c-d*t=1, M-(M*c-1)/d=(M*(d-c)+1)/d. The opposite
            // row sign gives (M*c+1)/d directly; both inverses use addition.
            // SAFETY: zero and unit inputs were resolved, so scalar>1.
            // Coprimality gives 0<c<scalar, hence 0<scalar-c<scalar and
            // correction 1<scalar. The identities above prove divisibility.
            // The normalized multi-limb modulus exceeds the native scalar.
            unsafe {
                let factor = if tail_negative {
                    native_cofactor
                } else {
                    scalar.unchecked_sub(native_cofactor)
                };
                Self::reconstruct_limb_cofactor_into(modulus, factor, 1, *scalar, true, out);
            }
            return true;
        }

        if let Some((gcd, coefficient, _, positive, _)) =
            close_coefficients::<D, true>(value, modulus)
        {
            if gcd != 1 {
                return false;
            }
            if positive {
                out.copy_from_limbs(&coefficient);
            } else {
                let underflow = Addition::sub_limbs_into(modulus, &coefficient, out);
                debug_assert!(!underflow, "inverse residue must lie below modulus");
            }
            return true;
        }

        let reversed = value.len() < modulus.len();
        let (gcd, mut coefficient, mut negative) = if reversed {
            // Track the smaller cofactor family; reject noncoprime operands
            // before reconstructing the requested modulus-wide coefficient.
            Self::compute_extended_euclid_core::<D>(modulus, value, scratch, None)
        } else {
            Self::compute_extended_euclid_core::<D>(value, modulus, scratch, None)
        };
        if gcd.as_slice() != [1] {
            return false;
        }
        if reversed {
            // m*s - a*t = sign. The coefficient of a therefore has
            // opposite sign and magnitude (m*s - sign)/a, exactly.
            let mut product = ScratchBuffer::new();
            Self::assign_product::<D>(&mut product, modulus, &coefficient, scratch);
            if negative {
                Addition::add_assign_limbs(&mut product, &gcd);
            } else {
                Addition::sub_assign_limbs(&mut product, &gcd);
            }
            Division::div_exact_into::<D>(&product, value, &mut coefficient, scratch);
            negative = !negative;
        }

        // The terminal zero-row coefficient is m/gcd = m. The surviving
        // coefficient is strictly smaller: the final positive quotient
        // combines it with its predecessor to make that zero row. For
        // m > 1 and gcd = 1 it is also nonzero. No residue division is needed.
        debug_assert!(
            !coefficient.is_empty() && Addition::cmp_limbs(&coefficient, modulus) == Ordering::Less,
            "a coprime pair with modulus > 1 has a nonzero coefficient below the modulus"
        );
        if negative {
            let underflow = Addition::sub_limbs_into(modulus, &coefficient, out);
            debug_assert!(!underflow, "reduced coefficient must lie below modulus");
        } else {
            out.copy_from_limbs(&coefficient);
        }
        true
    }

    /// Computes the GCD and absolute Bézout magnitudes `(x, y)` into `gcd_out`,
    /// `x_out`, and `y_out`, returning `x_is_positive`.
    ///
    /// Satisfies `a * x - b * y = gcd` when the return value is `true`, and
    /// `b * y - a * x = gcd` when `false`.
    #[expect(
        clippy::too_many_lines,
        reason = "top-down extended GCD dispatch keeps zero, equal, scalar, close-prefix, and general Bézout reconstruction in one flow"
    )]
    pub fn extended_gcd_into<D: GcdDispatch>(
        a: &[Limb],
        b: &[Limb],
        gcd_out: &mut impl LimbSink,
        x_out: &mut impl LimbSink,
        y_out: &mut impl LimbSink,
        scratch: &mut DivScratch,
    ) -> bool {
        if a.is_empty() {
            gcd_out.copy_from_limbs(b);
            x_out.clear();
            y_out.set_limb(1);
            return false;
        }
        if b.is_empty() || Addition::cmp_limbs(a, b) == Ordering::Equal {
            gcd_out.copy_from_limbs(a);
            x_out.set_limb(1);
            y_out.clear();
            return true;
        }

        if let ([left], [right]) = (a, b) {
            let (gcd_val, s_val, t_val, negative) = Self::extended_gcd_limb(*left, *right);
            gcd_out.set_limb(gcd_val);
            x_out.set_limb(s_val);
            y_out.set_limb(t_val);
            return !negative;
        }

        if let Some((gcd, x_magnitude, scalar, x_is_positive, add_scalar)) =
            close_coefficients::<D, false>(a, b)
        {
            gcd_out.set_limb(gcd);
            x_out.copy_from_limbs(&x_magnitude);
            let mut y_buf = x_magnitude;
            if scalar != 0 {
                if add_scalar {
                    Addition::add_assign_limbs(&mut y_buf, &[scalar]);
                } else {
                    Addition::sub_assign_limbs(&mut y_buf, &[scalar]);
                }
            }
            y_out.copy_from_limbs(&y_buf);
            return x_is_positive;
        }

        // The second operand bounds the growing coefficients. Tracking the
        // longer operand's coefficient therefore minimizes their maximum width;
        // swapping the two final magnitudes restores the public operand order.
        let reversed = a.len() < b.len();
        let (head, tail) = if reversed { (b, a) } else { (a, b) };
        if let [scalar] = tail {
            let mut unused = ScratchBuffer::new();
            let remainder = Division::div_rem_1::<D, false>(head, *scalar, &mut unused);
            let (g, coefficient, _, tail_negative) = Self::extended_gcd_limb(remainder, *scalar);
            gcd_out.set_limb(g);
            if reversed {
                y_out.set_limb(coefficient);
                if coefficient == 0 {
                    x_out.set_limb(1);
                } else {
                    // SAFETY: multi-limb head exceeds scalar, 0 < coefficient, g < scalar,
                    // and scalar Euclid proves head*coefficient +/- g is divisible by scalar.
                    unsafe {
                        Self::reconstruct_limb_cofactor_into(
                            head,
                            coefficient,
                            g,
                            *scalar,
                            tail_negative,
                            x_out,
                        );
                    }
                }
            } else {
                x_out.set_limb(coefficient);
                if coefficient == 0 {
                    y_out.set_limb(1);
                } else {
                    // SAFETY: multi-limb head exceeds scalar, 0 < coefficient, g < scalar,
                    // and scalar Euclid proves head*coefficient +/- g is divisible by scalar.
                    unsafe {
                        Self::reconstruct_limb_cofactor_into(
                            head,
                            coefficient,
                            g,
                            *scalar,
                            tail_negative,
                            y_out,
                        );
                    }
                }
            }
            return tail_negative == reversed;
        }

        let (gcd, final_s, negative) =
            Self::compute_extended_euclid_core::<D>(head, tail, scratch, None);
        gcd_out.copy_from_limbs(&gcd);
        if final_s.is_empty() {
            // The zero coefficient of head gives gcd=tail, so the
            // surviving coefficient of tail is exactly one.
            if reversed {
                x_out.set_limb(1);
                y_out.clear();
            } else {
                x_out.clear();
                y_out.set_limb(1);
            }
            return negative == reversed;
        }

        let mut product = ScratchBuffer::new();
        Self::assign_product::<D>(&mut product, head, &final_s, scratch);
        if negative {
            Addition::add_assign_limbs(&mut product, &gcd);
        } else {
            Addition::sub_assign_limbs(&mut product, &gcd);
        }
        if reversed {
            y_out.copy_from_limbs(&final_s);
            Division::div_exact_into::<D>(&product, tail, x_out, scratch);
        } else {
            x_out.copy_from_limbs(&final_s);
            Division::div_exact_into::<D>(&product, tail, y_out, scratch);
        }
        negative == reversed
    }
}

/// Reduces a shared-high-limb pair through its nonzero limb difference.
/// Returns `(g, |x|, s, x_positive, add_s)`, where `|y| = |x| +/- s`.
/// An inverse caller rejects g > 1 before constructing either cofactor;
/// the unused magnitude and scalar are then zero.
fn close_coefficients<D: GcdDispatch, const INVERSE: bool>(
    left: &[Limb],
    right: &[Limb],
) -> Option<(Limb, ScratchBuffer, Limb, bool, bool)> {
    if left.len() != right.len() || left.len() < 2 {
        return None;
    }
    // SAFETY: both initialized slices contain at least two limbs; their
    // high suffixes and low limbs exist independently of pointer width.
    let (low_a, low_b) = unsafe {
        if left.get_unchecked(1..) != right.get_unchecked(1..) {
            return None;
        }
        (*left.get_unchecked(0), *right.get_unchecked(0))
    };
    let difference = low_a.abs_diff(low_b);
    if difference == 0 {
        return None;
    }
    let add_scalar = low_a > low_b;
    if difference == 2 {
        // Even b gives gcd=2 and a-b=+/-2. For odd b=2k+1,
        // b-2k=1 gives |x|=k and |y|=k+/-1 directly.
        // The parity bit determines the GCD without remainder or Euclid steps.
        if low_b & 1 == 0 {
            let mut coefficient = ScratchBuffer::new();
            if !INVERSE {
                coefficient.set_limb(1);
            }
            return Some((2, coefficient, 0, add_scalar, add_scalar));
        }
        let mut coefficient = ScratchBuffer::new();
        // SAFETY: b has at least two normalized limbs. A one-bit shift
        // gives k=floor(b/2), and the odd branch proves b=2k+1.
        unsafe {
            Gcd::reconstruct_shifted_cofactor_into(right, 1, false, &mut coefficient);
        }
        return Some((1, coefficient, 1, !add_scalar, add_scalar));
    }
    let mut unused = ScratchBuffer::new();
    let remainder = Division::div_rem_1::<D, false>(right, difference, &mut unused);
    let (gcd, scalar, _, negative) = Gcd::extended_gcd_limb(remainder, difference);
    let positive = negative == add_scalar;
    if INVERSE && gcd != 1 {
        return Some((gcd, ScratchBuffer::new(), 0, positive, add_scalar));
    }

    // For d=|a-b|, scalar Euclid gives b*s-d*K=sign*g.
    // K=(b*s-sign*g)/d is exact. If a=b+d then |x|=K,
    // |y|=K+s; if a=b-d then |x|=K, |y|=K-s and x changes sign.
    // Since b >= B > d and g divides the positive b-d, K >= s; no signed
    // multiprecision intermediate or full-width Euclidean state is required.
    let mut coefficient = ScratchBuffer::new();
    if scalar == 0 {
        // The first remainder is zero: g=d and the d coefficient is one.
        coefficient.set_limb(1);
    } else {
        // SAFETY: b has at least two normalized limbs and exceeds the native
        // nonzero difference. The surviving scalar and gcd lie in
        // 1..difference; b*scalar +/- gcd is exact by the Bezout identity above.
        unsafe {
            Gcd::reconstruct_limb_cofactor_into(
                right,
                scalar,
                gcd,
                difference,
                negative,
                &mut coefficient,
            );
        }
    }
    Some((gcd, coefficient, scalar, positive, add_scalar))
}

/// Returns whether `value + 1 == modulus` without constructing `value + 1`.
///
/// The equal-length case propagates one carry through the value. The only
/// valid length-changing case is `modulus = B^n` and `value = B^n - 1`, where
/// `B = 2^LIMB_BITS`; normalized representations make those limb tests
/// sufficient on every supported pointer width.
fn is_modulus_predecessor(value_limbs: &[Limb], modulus_limbs: &[Limb]) -> bool {
    debug_assert!(
        !value_limbs.is_empty() && !modulus_limbs.is_empty(),
        "inversion resolves zero operands"
    );

    if value_limbs.len() == modulus_limbs.len() {
        let mut carry = true;
        for (&value_limb, &modulus_limb) in value_limbs.iter().zip(modulus_limbs) {
            let (sum, next_carry) = value_limb.carrying_add(0, carry);
            if sum != modulus_limb {
                return false;
            }
            carry = next_carry;
        }
        return !carry;
    }

    // SAFETY: a materialized Limb slice occupies at most isize::MAX bytes
    // with at least two bytes per element; one additional limb fits usize.
    let extended_width = unsafe { value_limbs.len().unchecked_add(1) };
    if modulus_limbs.len() != extended_width {
        return false;
    }
    // SAFETY: the length equality proves `modulus_limbs` has one more limb
    // than `value_limbs`, hence it is nonempty and this last index exists.
    if unsafe { *modulus_limbs.get_unchecked(value_limbs.len()) } != 1 {
        return false;
    }

    modulus_limbs
        .iter()
        .take(value_limbs.len())
        .all(|&limb| limb == 0)
        && value_limbs.iter().all(|&limb| limb == Limb::MAX)
}
