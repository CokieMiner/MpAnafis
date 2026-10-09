//! Register-only Jacobi reduction for one- and two-limb operands.
//!
//! Quotient signs follow Möller, "Efficient computation of the Jacobi symbol",
//! Algorithms 2–3: <https://arxiv.org/abs/1907.07795>.

#![expect(
    unsafe_code,
    reason = "normalized operands, positive scalar divisors, and bounded sign states establish conversions, shifts, and table indices"
)]

use core::{
    mem::swap,
    num::{NonZero, NonZeroUsize},
    ops::{Div, Rem},
};

use core_anafis::{DoubleLimb, Limb};

use crate::div::Division;

use super::Gcd;

impl Gcd {
    /// Computes a Jacobi symbol through register-only Lehmer batches.
    /// The denominator is positive and odd; either high limb may be zero.
    /// A zero low numerator limb removes a square radix factor before reduction.
    /// Otherwise leading-limb matrices reduce the pair, with quotient residues
    /// updating the sign state used by the general Euclidean algorithm.
    #[must_use]
    pub fn jacobi_2(first: [Limb; 2], second: [Limb; 2], negative: bool) -> i8 {
        debug_assert!(second[0] & 1 != 0, "positive odd denominator");
        // SAFETY: each native limb fits DoubleLimb; shifting a high limb
        // by Limb::BITS and combining the low limb fills exactly two limbs.
        let (mut numerator, mut denominator) = unsafe {
            (
                DoubleLimb::try_from(first[0]).unwrap_unchecked()
                    | (DoubleLimb::try_from(first[1]).unwrap_unchecked() << Limb::BITS),
                DoubleLimb::try_from(second[0]).unwrap_unchecked()
                    | (DoubleLimb::try_from(second[1]).unwrap_unchecked() << Limb::BITS),
            )
        };
        if denominator == 1 {
            return if negative { -1 } else { 1 };
        }
        if numerator == 0 {
            return 0;
        }
        if first[0] == 0 {
            // B=2^w is a square on every supported even limb width, so
            // (B*first[1]|denominator)=(first[1]|denominator).
            if second[1] == 0 {
                return Self::jacobi_limb(first[1], second[0], negative);
            }
            let twos = first[1].trailing_zeros();
            let odd = first[1] >> twos;
            let sign = negative ^ (twos & 1 != 0 && matches!(second[0] & 7, 3 | 5));
            if odd == 1 {
                return if sign { -1 } else { 1 };
            }
            let residue = Division::modexact_1_odd(&second, odd);
            // Reciprocity exchanges the odd operands; the exact residue
            // then contributes (-1|odd), since its radix power is a square.
            return Self::jacobi_limb(
                residue,
                odd,
                sign ^ (odd & second[0] & 2 != 0) ^ (odd & 2 != 0),
            );
        }
        let mut state = (first[0] & 3) | ((second[0] & 3) << 2) | (Limb::from(negative) << 4) | 32;
        // SAFETY: a native limb's maximum fits the twice-wide type exactly.
        let mask = unsafe { DoubleLimb::try_from(Limb::MAX).unwrap_unchecked() };
        while denominator != 0 && (numerator | denominator) > mask {
            if numerator < denominator {
                swap(&mut numerator, &mut denominator);
                state = ((state & 3) << 2) | ((state >> 2) & 3) | ((state ^ 32) & 0x30);
            }
            if denominator <= mask {
                // SAFETY: the loop proves a positive denominator. The exact
                // quotient may span two limbs; its low two bits suffice.
                let divisor = unsafe { NonZero::<DoubleLimb>::new_unchecked(denominator) };
                let quotient = Div::div(numerator, divisor);
                let remainder = Rem::rem(numerator, divisor);
                // SAFETY: masking bounds the infallible quotient conversion;
                // six state bits and two quotient bits bound the table index.
                state = unsafe {
                    usize::from(*Self::JACOBI_QUOTIENT.get_unchecked(
                        (state << 2) | Limb::try_from(quotient & 3).unwrap_unchecked(),
                    ))
                };
                numerator = denominator;
                denominator = remainder;
                break;
            }
            (numerator, denominator, state) = jacobi_2_step(numerator, denominator, state);
        }
        if denominator == 0 && numerator > mask {
            return 0;
        }
        // SAFETY: either both operands fit one limb or their terminal GCD
        // fits one limb. The other zero-GCD-width case returned above.
        let (mut native_numerator, mut native_denominator) = unsafe {
            (
                Limb::try_from(numerator).unwrap_unchecked(),
                Limb::try_from(denominator).unwrap_unchecked(),
            )
        };
        if (state & 32 == 0 && native_numerator & 1 != 0)
            || (state & 32 != 0 && native_denominator & 1 == 0)
        {
            swap(&mut native_numerator, &mut native_denominator);
        }
        Self::jacobi_limb(native_numerator, native_denominator, state & 16 != 0)
    }

    /// Computes `(numerator | denominator)` in registers, with an accumulated
    /// sign, for an odd positive `denominator`.
    ///
    /// Operands separated by the scalar division gap start with one remainder:
    /// a much larger numerator is reduced modulo the denominator, while a much
    /// smaller one exchanges places by reciprocity before that reduction.
    #[must_use]
    pub fn jacobi_limb(mut numerator: Limb, mut denominator: Limb, negative: bool) -> i8 {
        debug_assert!(denominator & 1 != 0, "binary Jacobi has an odd denominator");
        // SAFETY: the caller supplies an odd denominator, hence a positive
        // limb. The type exposes that invariant to the initial remainder path.
        let divisor = unsafe { NonZeroUsize::new_unchecked(denominator) };
        let mut sign = Limb::from(negative);
        if let Some(high) = numerator.checked_shr(Self::BINARY_EUCLID_DIVISION_SHIFT)
            && high > denominator
        {
            numerator = Rem::rem(numerator, divisor);
        } else if numerator != 0
            && denominator
                .checked_shr(Self::BINARY_EUCLID_DIVISION_SHIFT)
                .is_some_and(|high| high > numerator)
        {
            let twos = numerator.trailing_zeros();
            let odd = numerator >> twos;
            sign ^= Limb::from(
                (twos & 1 != 0 && matches!(denominator & 7, 3 | 5)) ^ (odd & denominator & 2 != 0),
            );
            // SAFETY: the odd part of a nonzero numerator is positive.
            numerator = Rem::rem(denominator, unsafe { NonZeroUsize::new_unchecked(odd) });
            denominator = odd;
        }
        if denominator == 1 {
            return if sign & 1 != 0 { -1 } else { 1 };
        }
        if numerator == 0 {
            return 0;
        }
        let initial_twos = numerator.trailing_zeros();
        numerator >>= initial_twos;
        denominator >>= 1;
        sign ^= Limb::from(initial_twos & 1 != 0) & (denominator ^ (denominator >> 1));
        numerator >>= 1;
        // Encode positive odd a,b as (a-1)/2,(b-1)/2. Both fit below B/2.
        // Subtraction identifies their order and the absolute difference. The
        // omitted low ones cancel; v_2(a-b)=1+v_2(encoded_a-encoded_b).
        while numerator != 0 {
            let (difference, exchange_needed) = numerator.overflowing_sub(denominator);
            let rev_difference = denominator.wrapping_sub(numerator);
            let Some(nonzero_diff) = NonZeroUsize::new(difference) else {
                return 0;
            };
            // v_2(t) == v_2(-t): count trailing zeros in parallel with the
            // branchless magnitude selection and the mandatory >> 1 shift.
            // |t| < B/2 bounds tz <= Limb::BITS - 2 < Limb::BITS, eliminating
            // `+ 1` from the loop-carried dependency chain (`(tz + 1) & 1 == (tz & 1 == 0)`).
            let tz = nonzero_diff.trailing_zeros();
            let exchange = 0_usize.wrapping_sub(Limb::from(exchange_needed));
            sign ^= exchange & numerator & denominator;
            let (next_denom, magnitude) = if exchange_needed {
                (numerator, rev_difference)
            } else {
                (denominator, difference)
            };
            denominator = next_denom;
            // SAFETY: `tz <= Limb::BITS - 2 < Limb::BITS`.
            numerator = unsafe { (magnitude >> 1).unchecked_shr(tz) };
            sign ^= Limb::from(tz & 1 == 0) & (denominator ^ (denominator >> 1));
        }
        if sign & 1 != 0 { -1 } else { 1 }
    }
}

/// Reduces an ordered two-limb pair through a certified quotient prefix.
/// Requires `numerator>=denominator>Limb::MAX` and a six-bit sign state.
fn jacobi_2_step(
    numerator: DoubleLimb,
    denominator: DoubleLimb,
    state: Limb,
) -> (DoubleLimb, DoubleLimb, Limb) {
    // SAFETY: numerator>=denominator>=B gives at most w-1 leading zeros
    // in the 2w-bit numerator. Shifting both values by w-leading_zeros
    // therefore produces their common normalized high limbs, each below B.
    let (upper_a, upper_b) = unsafe {
        let shift = Limb::BITS.unchecked_sub(numerator.leading_zeros());
        (
            Limb::try_from(numerator >> shift).unwrap_unchecked(),
            Limb::try_from(denominator >> shift).unwrap_unchecked(),
        )
    };
    let mut candidate = state;
    let (u0, v0, u1, v1, even) = Gcd::lehmer_simulate::<false>(upper_a, upper_b, |quotient| {
        // SAFETY: transitions retain six state bits; the quotient's
        // low two bits bound the table index below 256.
        candidate = unsafe {
            usize::from(*Gcd::JACOBI_QUOTIENT.get_unchecked((candidate << 2) | (quotient & 3)))
        };
    });
    if u0 == 1 && v0 == 0 && u1 == 0 && v1 == 1 {
        // With numerator<B^2 and denominator>=B, the exact quotient fits
        // one limb. One remainder handles arbitrarily separated operands.
        let (quotient, remainder) = Gcd::div_rem_wide(numerator, denominator);
        // SAFETY: six state bits and two masked quotient bits bound the
        // table index; the low quotient conversion is below four.
        return unsafe {
            (
                denominator,
                remainder,
                usize::from(
                    *Gcd::JACOBI_QUOTIENT.get_unchecked(
                        (state << 2) | Limb::try_from(quotient & 3).unwrap_unchecked(),
                    ),
                ),
            )
        };
    }
    // Accepted simulation keeps each leading remainder at least its
    // adverse coefficient. For A=a*2^k+x and B=b*2^k+y, x,y<2^k,
    // each full matrix difference is therefore positive and no greater
    // than an original operand. Its scalar products may exceed B^2;
    // subtraction in Z/(B^2) reconstructs the exact reduced pair.
    // SAFETY: every native coefficient widens without truncation.
    let (diagonal_first, cross_first, cross_second, diagonal_second) = unsafe {
        (
            DoubleLimb::try_from(u0).unwrap_unchecked(),
            DoubleLimb::try_from(v0).unwrap_unchecked(),
            DoubleLimb::try_from(u1).unwrap_unchecked(),
            DoubleLimb::try_from(v1).unwrap_unchecked(),
        )
    };
    let first = numerator
        .wrapping_mul(diagonal_first)
        .wrapping_sub(denominator.wrapping_mul(cross_first));
    let second = denominator
        .wrapping_mul(diagonal_second)
        .wrapping_sub(numerator.wrapping_mul(cross_second));
    if even {
        (first, second, candidate)
    } else {
        (first.wrapping_neg(), second.wrapping_neg(), candidate)
    }
}
