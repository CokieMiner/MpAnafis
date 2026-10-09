//! Scalar residues in sixteen independent native-word columns.
//!
//! For B=2^w and S=sqrt(B), each word is `lo+S*hi`. Columns advance
//! by B^16; four binary reconstruction stages restore their word positions.

#![expect(
    unsafe_code,
    reason = "bounded odd divisors prove exact reciprocal quotients, u16 coefficients, initialized power tables, and native-width residue sums"
)]

use core::{
    mem::MaybeUninit,
    num::NonZeroUsize,
    ops::{Div, Rem},
};

use core_anafis::{LIMB_BITS, Limb};

use crate::arch::ArchKernels;

use super::Division;

/// S modulo d and `[B^(2^i), S*B^(2^i)]` modulo d for i=0..4.
struct HalfRadixPowers {
    half: u16,
    words: [[u16; 2]; 5],
}

impl Division {
    /// Reduces at least two limbs against odd `3<=d<B^(1/4)`.
    ///
    /// The admitted divisor also satisfies `d<=((sqrt(B)-1)>>5)`.
    /// For p<d, `mu=ceil(B/d)` gives `floor(p*mu/S)=floor(p*S/d)`:
    /// the positive error is below d/S<1/d, less than the next quotient gap.
    #[must_use]
    pub fn half_limb_remainder(numerator: &[Limb], denominator: NonZeroUsize) -> Limb {
        let divisor = denominator.get();
        let half_bits = LIMB_BITS >> 1;
        let mask = Limb::MAX >> half_bits;
        debug_assert!(
            numerator.len() >= 2
                && divisor >= 3
                && divisor & 1 != 0
                && divisor <= (mask >> (LIMB_BITS >> 2)).min(mask >> 5),
            "half-radix reduction requires two limbs and a bounded odd divisor"
        );
        // SAFETY: d>=3 bounds floor((B-1)/d)+1 below B. Odd d does not
        // divide B, so this is exactly ceil(B/d).
        let reciprocal = unsafe { Div::div(Limb::MAX, denominator).unchecked_add(1) };
        // SAFETY: the half-radix quotient is below S and its product with d
        // fits B. Its residue is below d<B^(1/4)<=2^16.
        let half = unsafe {
            u16::try_from(
                (reciprocal >> half_bits)
                    .unchecked_mul(divisor)
                    .wrapping_neg()
                    & mask,
            )
            .unwrap_unchecked()
        };
        // ceil(B/d)*d=B+d-(B mod d). Its modular low word is in 1..d.
        // SAFETY: subtraction leaves B mod d, below d<B^(1/4)<=2^16.
        let word = unsafe {
            u16::try_from(divisor.unchecked_sub(reciprocal.wrapping_mul(divisor)))
                .unwrap_unchecked()
        };
        // SAFETY: word<d gives word*reciprocal<B. Shifting gives the exact
        // quotient below S; its product with d fits B and its residue fits u16.
        let word_high = unsafe {
            u16::try_from(
                (Limb::from(word).unchecked_mul(reciprocal) >> half_bits)
                    .unchecked_mul(divisor)
                    .wrapping_neg()
                    & mask,
            )
            .unwrap_unchecked()
        };
        let word_pair = [word, word_high];
        if numerator.len() < 16 {
            return Rem::rem(half_prefix_residue(numerator, half, word_pair), denominator);
        }
        let powers = HalfRadixPowers {
            half,
            words: dyadic_word_powers(divisor, reciprocal, word_pair),
        };
        Rem::rem(half_limb_banks(numerator, &powers), denominator)
    }
}

/// Generates the pairs for B, B^2, B^4, B^8, and B^16 modulo d.
/// For x<d^2, d^3<B gives `high(x*ceil(B/d))=floor(x/d)` exactly.
fn dyadic_word_powers(divisor: Limb, reciprocal: Limb, word: [u16; 2]) -> [[u16; 2]; 5] {
    let half_bits = LIMB_BITS >> 1;
    let mask = Limb::MAX >> half_bits;
    let mut storage = [MaybeUninit::<[u16; 2]>::uninit(); 5];
    let [first, trailing @ ..] = &mut storage;
    let _ = first.write(word);
    let mut power = word[0];
    for out in trailing {
        // SAFETY: power<d gives square<d^2<B. The reciprocal's positive
        // error is below d^2/B<1/d, so the high product is the exact quotient.
        // Its product with d is at most square; the residue fits u16.
        power = unsafe {
            let value = Limb::from(power);
            let square = value.unchecked_mul(value);
            let quotient = ArchKernels::mul_limb_lo_hi(square, reciprocal).1;
            u16::try_from(square.unchecked_sub(quotient.unchecked_mul(divisor))).unwrap_unchecked()
        };
        // SAFETY: power<d bounds its reciprocal product below B. The exact
        // half-radix quotient is below S and its product with d fits B.
        // The resulting next power is below d<B^(1/4)<=2^16.
        let next = unsafe {
            u16::try_from(
                (Limb::from(power).unchecked_mul(reciprocal) >> half_bits)
                    .unchecked_mul(divisor)
                    .wrapping_neg()
                    & mask,
            )
            .unwrap_unchecked()
        };
        let _ = out.write([power, next]);
    }
    // SAFETY: the first write and four loop writes initialize every pair.
    // The native pair array has the same size and alignment and no drop state.
    unsafe { storage.as_ptr().cast::<[[u16; 2]; 5]>().read() }
}

/// Advances sixteen word columns with three products per input word.
/// Every state is at most `(S-1)*(3*d-2)<B`; only the final tree combines columns.
// The boundary keeps coefficient construction outside the streaming kernel
// and preserves the u16 widths of all loaded coefficients.
#[inline(never)]
fn half_limb_banks(numerator: &[Limb], powers: &HalfRadixPowers) -> Limb {
    let half_bits = LIMB_BITS >> 1;
    let mask = Limb::MAX >> half_bits;
    let half = Limb::from(powers.half);
    let [step_low, step_high] = powers.words[4].map(Limb::from);
    let (blocks, prefix) = numerator.as_chunks::<16>();
    // SAFETY: the driver calls this kernel only for at least sixteen limbs,
    // so there is one complete initialized block.
    let (initial, remaining) = unsafe { blocks.split_last().unwrap_unchecked() };
    let prefix_residue = half_prefix_residue(prefix, powers.half, powers.words[0]);
    let mut states = initial.map(|word| {
        // SAFETY: both digits are below S and half<d. Their sum is at most
        // (S-1)*d<B, and initializes one complete column.
        unsafe { (word & mask).unchecked_add((word >> half_bits).unchecked_mul(half)) }
    });
    if !prefix.is_empty() {
        let [first, ..] = &mut states;
        // SAFETY: prefix_residue<B. Two feedback digits with coefficients
        // below d and one initialized word total at most (S-1)*(3*d-2)<B.
        *first = unsafe {
            first.unchecked_add(
                (prefix_residue & mask)
                    .unchecked_mul(step_low)
                    .unchecked_add((prefix_residue >> half_bits).unchecked_mul(step_high)),
            )
        };
    }
    for block in remaining.iter().rev() {
        for (state, &word) in states.iter_mut().zip(block) {
            // SAFETY: both input digits and both feedback digits are below S.
            // The unit low digit and three coefficients below d bound the
            // complete nonnegative sum by (S-1)*(3*d-2)<B.
            *state = unsafe {
                let input = (word & mask).unchecked_add((word >> half_bits).unchecked_mul(half));
                let feedback = (*state & mask)
                    .unchecked_mul(step_low)
                    .unchecked_add((*state >> half_bits).unchecked_mul(step_high));
                input.unchecked_add(feedback)
            };
        }
    }
    // SAFETY: sixteen initialized columns form exactly eight adjacent pairs.
    let pairs_16 = unsafe {
        states
            .as_chunks::<2>()
            .0
            .first_chunk::<8>()
            .unwrap_unchecked()
    };
    let eight = fold_half_pairs(pairs_16, powers.words[0]);
    // SAFETY: eight initialized pair residues form exactly four pairs.
    let pairs_8 = unsafe {
        eight
            .as_chunks::<2>()
            .0
            .first_chunk::<4>()
            .unwrap_unchecked()
    };
    let four = fold_half_pairs(pairs_8, powers.words[1]);
    // SAFETY: four initialized four-word residues form exactly two pairs.
    let pairs_4 = unsafe {
        four.as_chunks::<2>()
            .0
            .first_chunk::<2>()
            .unwrap_unchecked()
    };
    let two = fold_half_pairs(pairs_4, powers.words[2]);
    let [residue] = fold_half_pairs(&[two], powers.words[3]);
    residue
}

/// Reduces a word prefix in base B without intermediate divisions.
#[inline]
fn half_prefix_residue(words: &[Limb], half: u16, word_pair: [u16; 2]) -> Limb {
    let half_bits = LIMB_BITS >> 1;
    let mask = Limb::MAX >> half_bits;
    let half_weight = Limb::from(half);
    let [low_weight, high_weight] = word_pair.map(Limb::from);
    let mut residue = 0_usize;
    for &word in words.iter().rev() {
        // SAFETY: the previous residue is below B, so each of its half digits
        // is below S. The word's unit low digit and three coefficients below d
        // give a sum at most (S-1)*(3*d-2)<B, preserving the invariant.
        residue = unsafe {
            let input = (word & mask).unchecked_add((word >> half_bits).unchecked_mul(half_weight));
            let feedback = (residue & mask)
                .unchecked_mul(low_weight)
                .unchecked_add((residue >> half_bits).unchecked_mul(high_weight));
            input.unchecked_add(feedback)
        };
    }
    residue
}

/// Combines adjacent residues using one dyadic word shift.
// Inlining exposes every fixed pair to the reconstruction stage.
#[inline]
fn fold_half_pairs<const N: usize>(pairs: &[[Limb; 2]; N], weights: [u16; 2]) -> [Limb; N] {
    let half_bits = LIMB_BITS >> 1;
    let mask = Limb::MAX >> half_bits;
    let [low_weight, high_weight] = weights.map(Limb::from);
    pairs.map(|[lower, upper]| {
        // SAFETY: each stage adds two products below (S-1)*(d-1) to its
        // lower residue. Four stages raise the bound from (S-1)*(3*d-2)
        // to (S-1)*(11*d-10)<B. For d<B^(1/4) and all supported widths,
        // 11*d-10<sqrt(B); every partial sum and product fits Limb.
        unsafe {
            let low = (upper & mask).unchecked_mul(low_weight);
            let high = (upper >> half_bits).unchecked_mul(high_weight);
            lower.unchecked_add(low.unchecked_add(high))
        }
    })
}
