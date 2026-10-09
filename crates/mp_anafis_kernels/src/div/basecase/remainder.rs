//! Exact scalar remainders from radix polynomials and independent residue chains.

#![expect(
    unsafe_code,
    reason = "admitted radix coefficients bound exact polynomial sums, initialized segment spans, and positive native divisors"
)]

use core::num::NonZeroUsize;

use core_anafis::{DoubleLimb, LIMB_BITS, Limb};

use crate::arch::ArchKernels;

use super::{DivDispatch, Division};

/// Radix deficit bound leaving one guard bit in `N^5` for `d=B-N`.
/// Each power is below d; `sum(N..N^5)<2*N^5<=B` for N>=2.
/// N=1 gives five unit coefficients, which also fit every native radix.
pub const RADIX_POWER_DEFICIT_LIMIT: Limb = 1 << ((Limb::BITS - 1).div_euclid(5));

/// Positive divisor and five radix powers whose sum does not exceed B.
struct NativeRadixPowers {
    divisor: NonZeroUsize,
    weights: [Limb; 5],
}

/// Positive divisor and its exact residues `B, B^2, B^3` modulo d.
struct NativeRadixResidues {
    divisor: NonZeroUsize,
    weights: [Limb; 3],
}

/// Admitted polynomial or segment weights, or rejection of both kernels.
enum NativeRadixPlan {
    Polynomial(NativeRadixPowers),
    General(NativeRadixResidues),
    Rejected,
}

impl Division {
    /// Computes the exact two-limb remainder `numerator mod (d1*B + d0)` in
    /// registers without allocating scratch or copying `numerator`.
    ///
    /// Requires `numerator.len() >= 2` and `divisor[1] != 0`.
    #[must_use]
    pub fn rem_2_limbs(numerator: &[Limb], divisor: [Limb; 2]) -> [Limb; 2] {
        let len = numerator.len();
        let [d0, d1] = divisor;
        debug_assert!(
            len >= 2 && d1 != 0,
            "two-limb remainder requires at least two dividend limbs and nonzero high divisor limb"
        );
        // SAFETY: caller proves d1 != 0, so shift < Limb::BITS.
        let shift = unsafe { NonZeroUsize::new_unchecked(d1) }.leading_zeros();
        // SAFETY: len >= 2 bounds both leading dividend reads.
        let (u_hi, u_mid) = unsafe {
            (
                *numerator.get_unchecked(len.unchecked_sub(1)),
                *numerator.get_unchecked(len.unchecked_sub(2)),
            )
        };
        // SAFETY: len >= 2 proves len - 2 fits usize.
        let low_prefix = unsafe { numerator.get_unchecked(..len.unchecked_sub(2)) };

        if shift == 0 {
            let dinv = Self::invert_pi1(d1, d0);
            let (mut r1, mut r0) = (u_hi, u_mid);
            if r1 > d1 || (r1 == d1 && r0 >= d0) {
                let (next_r0, borrow) = r0.borrowing_sub(d0, false);
                let (next_r1, _) = r1.borrowing_sub(d1, borrow);
                r0 = next_r0;
                r1 = next_r1;
            }
            for &limb in low_prefix.iter().rev() {
                (_, r1, r0) = Self::udiv_qr_3by2(r1, r0, limb, d1, d0, dinv);
            }
            return [r0, r1];
        }

        // SAFETY: shift > 0 and d1 != 0 prove 0 < shift < Limb::BITS.
        let comp = unsafe { Limb::BITS.unchecked_sub(shift) };
        // SAFETY: both shift and comp are strictly below Limb::BITS.
        let (dn1, dn0, mut r2, mut r1) = unsafe {
            (
                d1.unchecked_shl(shift) | d0.unchecked_shr(comp),
                d0.unchecked_shl(shift),
                u_hi.unchecked_shr(comp),
                u_hi.unchecked_shl(shift) | u_mid.unchecked_shr(comp),
            )
        };
        let dinv = Self::invert_pi1(dn1, dn0);
        let mut prev = u_mid;
        for &cur in low_prefix.iter().rev() {
            // SAFETY: both shift and comp are strictly below Limb::BITS.
            let shifted = unsafe { prev.unchecked_shl(shift) | cur.unchecked_shr(comp) };
            (_, r2, r1) = Self::udiv_qr_3by2(r2, r1, shifted, dn1, dn0, dinv);
            prev = cur;
        }
        // SAFETY: shift < Limb::BITS.
        let last_shifted = unsafe { prev.unchecked_shl(shift) };
        (_, r2, r1) = Self::udiv_qr_3by2(r2, r1, last_shifted, dn1, dn0, dinv);
        // SAFETY: both shift and comp are strictly below Limb::BITS.
        unsafe {
            [
                r1.unchecked_shr(shift) | r2.unchecked_shl(comp),
                r2.unchecked_shr(shift),
            ]
        }
    }

    /// Returns the exact remainder when a blocked scalar kernel is admitted.
    ///
    /// Small odd divisors use half-word columns. Admitted radix powers reduce
    /// four words per polynomial; other sufficiently long inputs use four
    /// independent residue chains. Rejection selects the caller's fallback.
    ///
    /// # Safety
    ///
    /// `denominator > 1` and `numerator.len() >= max(2, D::SCALAR_BLOCK_REMAINDER_THRESHOLD)`.
    /// No normalization is required. Dispatch establishes each leaf's span
    /// and coefficient bounds before its infallible arithmetic.
    #[must_use]
    pub unsafe fn blocked_limb_remainder<D: DivDispatch>(
        numerator: &[Limb],
        denominator: NonZeroUsize,
    ) -> Option<Limb> {
        let divisor = denominator.get();
        let threshold = D::SCALAR_BLOCK_REMAINDER_THRESHOLD.max(2);
        debug_assert!(
            divisor > 1 && numerator.len() >= threshold,
            "blocked remainders require an admitted width and divisor above one"
        );
        // B^(1/4)-1 bounds exact reciprocal coefficient generation.
        let half_mask = Limb::MAX >> (LIMB_BITS >> 1);
        let half_limit = (half_mask >> (LIMB_BITS >> 2)).min(half_mask >> 5);
        if divisor & 1 != 0 && divisor <= half_limit {
            return Some(Self::half_limb_remainder(numerator, denominator));
        }
        let general_admitted = numerator.len() >> 2 >= threshold;
        match native_radix_plan(denominator, general_admitted) {
            NativeRadixPlan::Polynomial(powers) => Some(four_limb_residue(numerator, &powers)),
            NativeRadixPlan::General(powers) => Some(four_chain_residue(numerator, &powers)),
            NativeRadixPlan::Rejected => None,
        }
    }
}

/// Admits coefficients whose complete polynomial fits two native words.
/// For d<=B/4, `r1=B-floor(B/d)*d` gives `sum(r1..r5)<=B-4`.
/// Larger divisors are admitted when their actual coefficient sum fits.
/// Nonnegative partial sums above B reject the polynomial permanently.
/// An admitted segment kernel needs only the first three radix powers.
#[expect(
    clippy::as_conversions,
    reason = "native limbs embed exactly in DoubleLimb on every supported pointer width"
)]
fn native_radix_plan(denominator: NonZeroUsize, general_admitted: bool) -> NativeRadixPlan {
    let divisor = denominator.get();
    if !divisor < RADIX_POWER_DEFICIT_LIMIT {
        // B=d+N gives B^j mod d=N^j while N^j<d. The admitted deficit
        // gives N^5<=B/2<d, and the coefficient sum is at most B.
        // SAFETY: !divisor<limit<=2^12 proves !divisor+1 fits every native
        // limb and equals N. All four products are at most N^5<=B/2.
        // Reusing N^2 forms N^3 and N^4 independently, then N^5=N^3*N^2.
        let weights = unsafe {
            let radix = (!divisor).unchecked_add(1);
            let square = radix.unchecked_mul(radix);
            let cube = square.unchecked_mul(radix);
            let fourth = square.unchecked_mul(square);
            let fifth = cube.unchecked_mul(square);
            [radix, square, cube, fourth, fifth]
        };
        return NativeRadixPlan::Polynomial(NativeRadixPowers {
            divisor: denominator,
            weights,
        });
    }
    let mut weights = [0; 5];
    let mut power = 1;
    let mut sum: DoubleLimb = 0;
    let bound = DoubleLimb::from(1_u8) << LIMB_BITS;
    for (index, next) in weights.iter_mut().enumerate() {
        if sum > bound && (!general_admitted || index >= 3) {
            break;
        }
        // SAFETY: divisor>1 initially bounds power=1. Each remainder
        // restores power<divisor, so (power*B)/divisor fits one limb.
        power = unsafe { ArchKernels::divrem_1_unchecked(0, power, divisor).1 };
        *next = power;
        // SAFETY: five coefficients below B sum to less than 5*B<B^2
        // on every supported pointer width, independent of admission.
        sum = unsafe { sum.unchecked_add(power as DoubleLimb) };
    }
    if sum <= bound {
        NativeRadixPlan::Polynomial(NativeRadixPowers {
            divisor: denominator,
            weights,
        })
    } else if general_admitted {
        let [radix, square, cube, _, _] = weights;
        NativeRadixPlan::General(NativeRadixResidues {
            divisor: denominator,
            weights: [radix, square, cube],
        })
    } else {
        NativeRadixPlan::Rejected
    }
}

/// Reduces four digits per step using admitted `B^j mod d` coefficients.
/// `sum(weights)<=B` bounds the complete polynomial by `(B-1)*(B+1)=B^2-1`.
// Isolates the coefficient and accumulator registers from scalar dispatch
// and terminal binary-GCD state.
#[inline(never)]
#[expect(
    clippy::as_conversions,
    reason = "native limbs embed exactly in DoubleLimb; low-word extraction is modulo B and each bounded high word fits Limb"
)]
#[cfg_attr(
    not(target_pointer_width = "16"),
    expect(
        clippy::cast_possible_truncation,
        reason = "low-word extraction is modulo B and each bounded high word fits Limb"
    )
)]
fn four_limb_residue(numerator: &[Limb], powers: &NativeRadixPowers) -> Limb {
    let divisor = powers.divisor.get();
    let [radix, _, _, _, _] = powers.weights;
    let (chunks, remainder) = numerator.as_chunks::<4>();
    let mut head = remainder.iter();
    let mut residue = head.next().copied().map_or(0, |value| value as DoubleLimb);
    for (&digit, &coefficient) in head.zip(&powers.weights) {
        // SAFETY: the head has at most three digits. Its coefficients are a
        // subset of the admitted weights, so its nonnegative sum fits B^2-1.
        residue = unsafe {
            residue.unchecked_add((digit as DoubleLimb).unchecked_mul(coefficient as DoubleLimb))
        };
    }
    for &[a0, a1, a2, a3] in chunks.iter().rev() {
        let digits = [a1, a2, a3, residue as Limb, (residue >> LIMB_BITS) as Limb];
        residue = a0 as DoubleLimb;
        for (digit, coefficient) in digits.into_iter().zip(powers.weights) {
            // SAFETY: the complete nonnegative polynomial is at most B^2-1.
            // Each native product and every partial sum therefore fits.
            residue = unsafe {
                residue
                    .unchecked_add((digit as DoubleLimb).unchecked_mul(coefficient as DoubleLimb))
            };
        }
    }
    // Replace the high word's factor B with r1. Since r1<d, the folded value
    // is at most (B-1)*(d-1)+(B-1)=d*(B-1), below d*B.
    // SAFETY: both digits are below B, so the product and sum fit DoubleLimb.
    let folded = unsafe {
        (residue as Limb as DoubleLimb)
            .unchecked_add((residue >> LIMB_BITS).unchecked_mul(radix as DoubleLimb))
    };
    // SAFETY: d>1 is positive and folded<d*B bounds its high word below d.
    // The quotient therefore fits one native limb.
    unsafe {
        ArchKernels::divrem_1_unchecked(folded as Limb, (folded >> LIMB_BITS) as Limb, divisor).1
    }
}

/// Reduces four contiguous segments with one full product per input word.
/// Each two-word state obeys `R=h*B+l`, with `0<=h,l<B`.
/// Replacing `B^2` by its residue gives `R*B+a=l*B+h*r2+a` modulo d.
// The boundary separates the four residue states and segment pointers from
// coefficient preparation and terminal binary-GCD state.
#[inline(never)]
fn four_chain_residue(numerator: &[Limb], powers: &NativeRadixResidues) -> Limb {
    let divisor = powers.divisor.get();
    let [radix, square, _] = powers.weights;
    let width = numerator.len() >> 2;
    // SAFETY: dispatch supplies n>=8 initialized words. For n=4*width+r,
    // with r in 0..=3, each disjoint segment contains at least two words.
    let (
        (low_prefix, low_top),
        (middle_low_prefix, middle_low_top),
        (middle_high_prefix, middle_high_top),
        (high_prefix, high_top),
    ) = unsafe {
        let (low, upper_three) = numerator.split_at_unchecked(width);
        let (middle_low, upper_two) = upper_three.split_at_unchecked(width);
        let (middle_high, high) = upper_two.split_at_unchecked(width);
        (
            low.split_last_chunk::<2>().unwrap_unchecked(),
            middle_low.split_last_chunk::<2>().unwrap_unchecked(),
            middle_high.split_last_chunk::<2>().unwrap_unchecked(),
            high.split_last_chunk::<2>().unwrap_unchecked(),
        )
    };
    // SAFETY: the high segment exceeds the low by r in 0..=3 words.
    // Removing its low r-word prefix leaves equal iteration lengths.
    let (extra, matched_high) = unsafe {
        let count = high_prefix.len().unchecked_sub(low_prefix.len());
        high_prefix.split_at_unchecked(count)
    };
    let mut states = [*low_top, *middle_low_top, *middle_high_top, *high_top];
    let step = |state: &mut [Limb; 2], word: Limb| {
        let [low, high] = *state;
        // high*r2+word<=d*(B-1)<d*B, so the product absorbs the input
        // before the only potentially overflowing high-digit addition.
        let (next_low, product_high) = high.carrying_mul_add(square, 0, word);
        let (next_high, guard) = product_high.overflowing_add(low);
        // The exact sum is below B^2+B*d<2*B^2. Replace its possible
        // extra B^2 by r2 immediately, retaining only two native digits.
        let (sum, overflow) = next_low.overflowing_add(if guard { square } else { 0 });
        // sum_exact<B+d. If it exceeds B, subtract d to restore a native
        // digit; this changes the complete value only by a multiple of d.
        let reduced = sum.wrapping_sub(if overflow { divisor } else { 0 });
        *state = [reduced, next_high];
    };
    for index in (0..low_prefix.len()).rev() {
        // SAFETY: each prefix contains width-2 initialized words. Removing
        // the high segment's extra words gives the same length there.
        // This shared index therefore lies inside all four read-only spans.
        let words = unsafe {
            [
                *low_prefix.get_unchecked(index),
                *middle_low_prefix.get_unchecked(index),
                *middle_high_prefix.get_unchecked(index),
                *matched_high.get_unchecked(index),
            ]
        };
        for (state, word) in states.iter_mut().zip(words) {
            step(state, word);
        }
    }
    for &word in extra.iter().rev() {
        step(&mut states[3], word);
    }
    let residues = states.map(|[low, high]| {
        let (folded_low, folded_high) = high.carrying_mul_add(radix, 0, low);
        // SAFETY: low+high*r1<=d*(B-1)<d*B and d>1 establish the
        // positive-divisor and quotient-fit contracts.
        unsafe { ArchKernels::divrem_1_unchecked(folded_low, folded_high, divisor).1 }
    });
    combine_residues(residues, width, powers)
}

/// Combines the four segment values with `P=B^width mod d` by Horner evaluation.
fn combine_residues(residues: [Limb; 4], width: usize, powers: &NativeRadixResidues) -> Limb {
    let divisor = powers.divisor.get();
    let product_mod = |left, right| {
        let (low, high) = ArchKernels::mul_limb_lo_hi(left, right);
        // SAFETY: all call sites multiply residues below d. Their product
        // is below d^2<=d*B, so its high word is below the positive divisor.
        unsafe { ArchKernels::divrem_1_unchecked(low, high, divisor).1 }
    };
    let [radix, square, cube] = powers.weights;
    // SAFETY: width>=2 gives bit_length(width)>=2, bounded by Limb::BITS.
    // Removing its first two bits leaves a nonnegative count below Limb::BITS.
    let following = unsafe {
        Limb::BITS
            .unchecked_sub(width.leading_zeros())
            .unchecked_sub(2)
    };
    // The leading two exponent bits are 10 or 11. Their prepared powers
    // replace the first square and its possible radix multiplication.
    let mut power = if (width >> following) & 1 == 0 {
        square
    } else {
        cube
    };
    for bit in (0..following).rev() {
        power = product_mod(power, power);
        if (width >> bit) & 1 != 0 {
            power = product_mod(power, radix);
        }
    }
    let [low, middle_low, middle_high, mut result] = residues;
    for lower in [middle_high, middle_low, low] {
        let multiplied = product_mod(result, power);
        let (sum, overflow) = multiplied.overflowing_add(lower);
        // Both addends are below d, so their exact sum is below 2*d.
        // An overflow or sum>=d requires exactly one modular subtraction.
        result = if overflow || sum >= divisor {
            sum.wrapping_sub(divisor)
        } else {
            sum
        };
    }
    result
}
