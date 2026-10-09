//! Jacobi symbols from recursive HGCD, Lehmer batches and a binary scalar tail.
//!
//! Quotient signs follow Möller, "Efficient computation of the Jacobi symbol",
//! Algorithms 2–3: <https://arxiv.org/abs/1907.07795>. Two low bits per operand
//! suffice even when a remainder is even; no powers of two are removed from
//! the full-width operands between accepted Euclidean batches.

#![expect(
    unsafe_code,
    reason = "normalized operands and bounded sign states establish limb and table indices; scalar Jacobi divisors remain odd and positive"
)]

use core::{cmp::Ordering, mem::swap};

use core_anafis::Limb;

use crate::{
    add::Addition,
    div::{DivScratch, Division},
    scratch::{LimbSink, ScratchBuffer},
};

use super::{Gcd, GcdDispatch, HgcdFramePool, HgcdWorkspace};

impl Gcd {
    /// Computes the Jacobi symbol `(first | other)` for canonical unsigned
    /// `first` and positive odd `other`.
    ///
    /// The result is zero for noncoprime operands, otherwise `1` or `-1`.
    /// A positive symbol need not imply a quadratic residue for composite moduli.
    #[must_use]
    pub fn jacobi_symbol<D: GcdDispatch>(first: &[Limb], other: &[Limb]) -> i8 {
        debug_assert!(
            !other.is_empty() && other.first().is_some_and(|&low| low & 1 != 0),
            "Jacobi modulus must be nonzero and odd"
        );
        if other == [1] {
            return 1;
        }
        if first.is_empty() {
            return 0;
        }
        // SAFETY: both operands are normalized and nonzero.
        let (first_low, second_low) = unsafe { (*first.get_unchecked(0), *other.get_unchecked(0)) };
        if other.len() == 1 {
            if first.len() == 1 {
                return Self::jacobi_limb(first_low, second_low, false);
            }
            // The residue r satisfies r*B^k = -A (mod d). Every supported
            // limb width is even, so B is a square coprime to odd d. Thus
            // (A|d) = (-1|d)*(r|d); (-1|d) is negative for d = 3 (mod 4).
            let residue = Division::modexact_1_odd(first, second_low);
            return Self::jacobi_limb(residue, second_low, second_low & 2 != 0);
        }
        let scalar = if first.len() == 1 {
            Some((first_low, false))
        } else {
            // SAFETY: both nonzero operands have more than one limb here.
            // Equal high suffixes make a-b exactly the signed difference of
            // their low limbs, without a full-width subtraction or copy.
            let equal_high = unsafe { first.get_unchecked(1..) == other.get_unchecked(1..) };
            equal_high.then_some((
                first_low.abs_diff(second_low),
                first_low < second_low && second_low & 2 != 0,
            ))
        };
        if let Some((difference, minus_sign)) = scalar {
            if difference == 0 {
                return 0;
            }
            // (a|b) = (a-b|b); a negative difference contributes (-1|b).
            // Strip powers of two and exchange the remaining odd scalar
            // using reciprocity before reducing the original denominator.
            let twos = difference.trailing_zeros();
            let denominator = difference >> twos;
            // (2|b) is negative for b = 3,5 (mod 8); exchanging two odd
            // operands changes the sign only when both are 3 (mod 4).
            let negative = minus_sign
                ^ (twos & 1 != 0 && matches!(second_low & 7, 3 | 5))
                ^ (denominator & second_low & 2 != 0);
            if denominator == 1 {
                return if negative { -1 } else { 1 };
            }
            // The exact residue represents the negated numerator times a
            // square unit. Fold (-1|denominator) into the reciprocity sign.
            let residue = Division::modexact_1_odd(other, denominator);
            return Self::jacobi_limb(residue, denominator, negative ^ (denominator & 2 != 0));
        }

        if let ([low_a, high_a], [low_b, high_b]) = (first, other) {
            return Self::jacobi_2([*low_a, *high_a], [*low_b, *high_b], false);
        }

        jacobi_wide::<D>(first, other, first_low, second_low)
    }
}

/// Reduces nonzero operands after the scalar and two-limb paths return.
///
/// Outlined so 1-limb, 2-limb, and shared-prefix calls to [`Gcd::jacobi_symbol`]
/// keep a zero-allocation register-only stack frame without reserving
/// [`DivScratch`] or multi-limb buffers.
#[inline(never)]
#[expect(
    clippy::too_many_lines,
    reason = "the prepared operand pair and transactional sign state remain live through simulated and exact reductions"
)]
fn jacobi_wide<D: GcdDispatch>(
    first: &[Limb],
    other: &[Limb],
    first_low: Limb,
    second_low: Limb,
) -> i8 {
    // In one interval [2^k,2^(k+1)), |a-b|<min(a,b). Subtracting
    // first reduces the width and preserves (a|b), apart from (-1|b)
    // when a<b. A zero low limb instead permits a whole-limb shift.
    // SAFETY: both nonzero normalized operands have initialized top limbs.
    let (first_top, second_top) = unsafe {
        (
            *first.last().unwrap_unchecked(),
            *other.last().unwrap_unchecked(),
        )
    };
    let mut initial_negative = false;
    let mut reduced = ScratchBuffer::new();
    let mut has_reduced = false;
    if first_low != 0
        && first.len() == other.len()
        && first_top.leading_zeros() == second_top.leading_zeros()
    {
        has_reduced = true;
        if Addition::cmp_limbs(first, other) == Ordering::Greater {
            let _ = Addition::sub_limbs_into(first, other, &mut reduced);
        } else {
            initial_negative = second_low & 2 != 0;
            let _ = Addition::sub_limbs_into(other, first, &mut reduced);
        }
    }
    let before_strip = if has_reduced {
        reduced.as_slice()
    } else {
        first
    };
    // Equality returned through the shared-prefix path. Thus this input
    // is nonzero and removing its 2-adic valuation leaves a positive odd numerator.
    // Every supported Limb::BITS (16, 32, 64) is even, so the total shift parity
    // equals `bit_shift & 1` without multiplying whole_limbs * LIMB_BITS.
    let (whole_limbs, bit_shift) = Addition::trailing_zero_parts(before_strip);
    initial_negative ^= bit_shift & 1 != 0 && matches!(second_low & 7, 3 | 5);
    let mut stripped = ScratchBuffer::new();
    let odd_input: &[Limb] = if whole_limbs != 0 || bit_shift != 0 {
        Gcd::copy_rshifted(before_strip, whole_limbs, bit_shift, &mut stripped);
        has_reduced = true;
        swap(&mut reduced, &mut stripped);
        reduced.as_slice()
    } else if has_reduced {
        reduced.as_slice()
    } else {
        first
    };
    // SAFETY: subtraction and removal of powers of two retain a normalized
    // nonzero magnitude, so the initialized low limb exists.
    let numerator_low = unsafe { *odd_input.get_unchecked(0) };
    if let [denominator] = odd_input {
        let negative = initial_negative ^ (denominator & second_low & 2 != 0);
        if *denominator == 1 {
            return if negative { -1 } else { 1 };
        }
        let residue = Division::modexact_1_odd(other, *denominator);
        return Gcd::jacobi_limb(residue, *denominator, negative ^ (denominator & 2 != 0));
    }

    // Both operands are odd here. If a is shorter, reciprocity gives
    // (a|b) = (-1)^((a-1)(b-1)/4)*(b mod a|a). Only the remainder is
    // required for this first reduction, regardless of quotient width.
    let exchange = odd_input.len() < other.len();
    let (input, modulus, modulus_low) = if exchange {
        (other, odd_input, numerator_low)
    } else {
        (odd_input, other, second_low)
    };
    let start_negative = initial_negative ^ (exchange && numerator_low & second_low & 2 != 0);
    let mut scratch = DivScratch::default();
    let (mut a, mut b) = if input.len() > modulus.len() {
        let mut remainder = stripped;
        remainder.clear();
        Division::rem_into::<D>(input, modulus, &mut remainder, &mut scratch);
        if remainder.is_empty() {
            return 0;
        }
        if remainder.as_slice() == [1] {
            return if start_negative { -1 } else { 1 };
        }
        let denominator = if exchange {
            if has_reduced {
                reduced
            } else {
                let mut buf = ScratchBuffer::new();
                buf.copy_from_limbs(first);
                buf
            }
        } else {
            let mut buf = ScratchBuffer::new();
            buf.copy_from_limbs(other);
            buf
        };
        (remainder, denominator)
    } else {
        // Equal widths imply `!exchange`, so `input == odd_input` and `modulus == other`.
        let mut a_buf = if has_reduced {
            reduced
        } else {
            let mut buf = ScratchBuffer::new();
            buf.copy_from_limbs(first);
            buf
        };
        // SAFETY: `a_buf` is canonical and nonzero (zero/1-limb returned above).
        let a_top = unsafe { *a_buf.last().unwrap_unchecked() };
        if a_top.leading_zeros() < second_top.leading_zeros()
            && Gcd::fast_small_div_step(&mut a_buf, other).is_some()
        {
            if a_buf.is_empty() {
                return 0;
            }
            if a_buf.as_slice() == [1] {
                return if start_negative { -1 } else { 1 };
            }
        }
        let mut b_buf = ScratchBuffer::new();
        b_buf.copy_from_limbs(other);
        (a_buf, b_buf)
    };
    if let [low_b, high_b] = b.as_slice() {
        let numerator_pair = match a.as_slice() {
            [low_a] => Some([*low_a, 0]),
            [low_a, high_a] => Some([*low_a, *high_a]),
            _ => None,
        };
        if let Some(pair) = numerator_pair {
            return Gcd::jacobi_2(pair, [*low_b, *high_b], start_negative);
        }
    }
    // SAFETY: the original zero case and zero initial remainder returned.
    let reduced_low = unsafe { *a.get_unchecked(0) };
    let state =
        (reduced_low & 3) | ((modulus_low & 3) << 2) | (Limb::from(start_negative) << 4) | 32;
    let min_len = a.len().min(b.len());
    // Skip thread-local HGCD workspace acquisition entirely below the crossover.
    if min_len >= D::HGCD_CROSSOVER_THRESHOLD {
        let operand_len = a.len().max(b.len());
        HgcdWorkspace::with_thread_local(operand_len, |workspace| {
            let HgcdWorkspace { pool, locals } = workspace;
            let result = jacobi_reduction_loop::<D>(
                &mut a,
                &mut b,
                &mut locals.next_u,
                &mut locals.next_v,
                &mut locals.rem,
                &mut locals.scratch,
                Some(pool),
                state,
            );
            locals.next_u.clear();
            locals.next_v.clear();
            locals.rem.clear();
            result
        })
    } else {
        let mut next_a = ScratchBuffer::new();
        let mut next_b = ScratchBuffer::new();
        let mut quotient = ScratchBuffer::new();
        jacobi_reduction_loop::<D>(
            &mut a,
            &mut b,
            &mut next_a,
            &mut next_b,
            &mut quotient,
            &mut scratch,
            None,
            state,
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "reusable operand, quotient, and optional HGCD workspace buffers avoid reallocations across Jacobi iterations"
)]
fn jacobi_reduction_loop<D: GcdDispatch>(
    a: &mut ScratchBuffer,
    b: &mut ScratchBuffer,
    next_a: &mut ScratchBuffer,
    next_b: &mut ScratchBuffer,
    quotient: &mut ScratchBuffer,
    scratch: &mut DivScratch,
    mut pool: Option<&mut HgcdFramePool>,
    mut state: Limb,
) -> i8 {
    let branchless = a.len().max(b.len()) >= D::LEHMER_BRANCHLESS_THRESHOLD;
    while !b.is_empty() {
        if a.len() == 1 && b.len() == 1 {
            // SAFETY: the length checks prove both low limbs exist.
            let (mut numerator, mut denominator) =
                unsafe { (*a.get_unchecked(0), *b.get_unchecked(0)) };
            // Choose the odd denominator prescribed by the state.
            // At least one operand is odd throughout Euclidean reduction.
            if (state & 32 == 0 && numerator & 1 != 0) || (state & 32 != 0 && denominator & 1 == 0)
            {
                swap(&mut numerator, &mut denominator);
            }
            return Gcd::jacobi_limb(numerator, denominator, state & 16 != 0);
        }
        match Addition::cmp_limbs(a, b) {
            Ordering::Equal => return 0,
            Ordering::Less => {
                swap(a, b);
                // Relabel the residues and divisor index together. This
                // exchange changes the encoding, not the Jacobi symbol.
                state = ((state & 3) << 2) | ((state >> 2) & 3) | ((state ^ 32) & 0x30);
            }
            Ordering::Greater => {}
        }
        if b.len() >= D::HGCD_CROSSOVER_THRESHOLD
            && let Some(frame_pool) = pool.as_deref_mut()
            && Gcd::hgcd_step::<D, true>(a, b, scratch, frame_pool, &mut state)
        {
            continue;
        }
        let scalar_quotient = if b.len() >= Gcd::LEHMER_MIN_LIMBS {
            let mut candidate = state;
            let (u0, v0, u1, v1, even) =
                Gcd::simulate_step::<D, true>(a, b, None, branchless, |q| {
                    let index = (candidate << 2) | (q & 3);
                    // SAFETY: construction, exchange and table outputs
                    // preserve six state bits. Two masked quotient bits
                    // bound index below the initialized 256-entry table.
                    candidate = usize::from(unsafe { *Gcd::JACOBI_QUOTIENT.get_unchecked(index) });
                });
            let identity = u0 == 1 && v0 == 0 && u1 == 0 && v1 == 1;
            if !identity
                && Gcd::lehmer_update_dispatched::<D>(
                    a, b, next_a, next_b, u0, v0, u1, v1, even, None,
                )
            {
                // A rejected full-width application commits neither its
                // operands nor its speculative quotient-sign transitions.
                state = candidate;
                continue;
            }
            Gcd::fast_small_div_step(a, b)
        } else {
            None
        };
        let quotient_low = scalar_quotient.unwrap_or_else(|| {
            Division::div_rem_into::<D>(a, b, quotient, next_a, scratch);
            swap(a, next_a);
            // SAFETY: the ordered dividend exceeded its positive divisor,
            // so the exact quotient has an initialized low limb.
            unsafe { *quotient.get_unchecked(0) }
        });
        let index = (state << 2) | (quotient_low & 3);
        // SAFETY: construction, exchange and table outputs retain six
        // state bits; the masked quotient bounds index below 256.
        state = usize::from(unsafe { *Gcd::JACOBI_QUOTIENT.get_unchecked(index) });
        swap(a, b);
    }
    if a.as_slice() != [1] {
        0
    } else if state & 16 == 0 {
        1
    } else {
        -1
    }
}
