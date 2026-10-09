//! Single-limb division with a reciprocal shared by descending quotient digits.
//!
//! The leading quotient digit for a normalized divisor is zero or one. Removing it
//! before reciprocal construction avoids a complete 2/1 step. A single
//! short remaining span uses direct division without preparing an inverse.

#![expect(
    unsafe_code,
    reason = "nonzero divisors and initialized pointer spans establish quotient-fit, overlap, and output bounds"
)]

use core::{
    num::NonZeroUsize,
    ptr::{copy, null_mut},
    slice::from_raw_parts,
};

use core_anafis::Limb;

use crate::{arch::ArchKernels, scratch::LimbSink};

use super::{
    DIVISION_SINGLE_NORMALIZED_PREINVERSE, DIVISION_SINGLE_UNNORMALIZED_PREINVERSE, DivDispatch,
    Division, RADIX_POWER_DEFICIT_LIMIT,
};

impl Division {
    /// Divides initialized numerator limbs by a nonzero limb.
    ///
    /// Returns the remainder and, with `WRITE_QUOTIENT`, writes the canonical
    /// quotient. A reciprocal is prepared when the remaining quotient span
    /// reaches the configured cutoff for the divisor's normalization state.
    pub fn div_rem_1<D: DivDispatch, const WRITE_QUOTIENT: bool>(
        num_limbs: &[Limb],
        den_v: Limb,
        quotient_out: &mut impl LimbSink,
    ) -> Limb {
        debug_assert_ne!(den_v, 0, "single-limb division requires a nonzero divisor");
        if WRITE_QUOTIENT {
            let output = quotient_out.prepare_write(num_limbs.len());
            // SAFETY: the source is initialized and the disjoint destination
            // reserves num_limbs.len() aligned limbs. The kernel initializes
            // every quotient limb before commit_len exposes them.
            let rem = unsafe {
                div_rem_1_raw::<D, true>(
                    num_limbs.as_ptr(),
                    num_limbs.len(),
                    den_v,
                    output.as_mut_ptr().cast::<Limb>(),
                )
            };
            // SAFETY: the raw kernel initialized the entire prepared span.
            unsafe {
                quotient_out.commit_len(num_limbs.len());
            }
            quotient_out.normalize();
            return rem;
        }
        // SAFETY: the input is initialized and den_v is nonzero. The false
        // specialization never dereferences its null output pointer.
        unsafe { div_rem_1_raw::<D, false>(num_limbs.as_ptr(), num_limbs.len(), den_v, null_mut()) }
    }

    /// Divides a magnitude in its existing storage by a nonzero limb.
    pub fn div_rem_1_assign<D: DivDispatch>(value: &mut impl LimbSink, divisor: Limb) -> Limb {
        debug_assert_ne!(
            divisor, 0,
            "single-limb assignment requires a nonzero divisor"
        );
        let limbs = value.as_limbs_mut();
        let pointer = limbs.as_mut_ptr();
        // SAFETY: the exclusive slice contains len initialized limbs. Input
        // and output coincide exactly; each source is consumed before writing
        // its output. Power-of-two shifts consume the next limb before changing
        // the lower one, preserving all later reads.
        let rem = unsafe { div_rem_1_raw::<D, true>(pointer, limbs.len(), divisor, pointer) };
        value.normalize();
        rem
    }
}

/// Divides initialized numerator limbs, optionally overwriting their storage.
///
/// # Safety
/// `num` covers `len` initialized aligned limbs; `divisor` is nonzero.
/// When writing, `quotient` covers `len` writable aligned limbs and either
/// equals `num` or is disjoint from it. Otherwise `quotient` is not accessed.
#[expect(
    clippy::too_many_lines,
    reason = "single-limb dispatch, unswitched normalized/shifted reciprocal loops, and leading-digit peeling share one pointer contract"
)]
unsafe fn div_rem_1_raw<D: DivDispatch, const WRITE_QUOTIENT: bool>(
    num: *const Limb,
    len: usize,
    divisor: Limb,
    quotient: *mut Limb,
) -> Limb {
    if len == 0 {
        return 0;
    }
    if divisor.is_power_of_two() {
        // SAFETY: the empty span was resolved. The raw input/output
        // contracts are unchanged, and this branch proves the divisor class.
        return unsafe { div_rem_power_of_two_raw::<WRITE_QUOTIENT>(num, len, divisor, quotient) };
    }

    let block_threshold = D::SCALAR_BLOCK_REMAINDER_THRESHOLD.max(2);
    // Short normalized divisors retain scalar division unless native powers
    // admit their radix coefficients without division-based preparation.
    if !WRITE_QUOTIENT
        && len >= block_threshold
        && (divisor <= Limb::MAX >> 1
            || len >> 2 >= block_threshold
            || !divisor < RADIX_POWER_DEFICIT_LIMIT)
    {
        // SAFETY: the raw input contract supplies len initialized aligned
        // limbs for this read-only borrow. The positive divisor is not a power
        // of two, so it exceeds one; the branch proves the admitted span.
        // No output is accessed by the remainder-only specialization.
        if let Some(remainder) = unsafe {
            Division::blocked_limb_remainder::<D>(
                from_raw_parts(num, len),
                NonZeroUsize::new_unchecked(divisor),
            )
        } {
            return remainder;
        }
    }

    // SAFETY: len > 0 bounds the high input read and subtraction.
    let (last, top) = unsafe {
        let last = len.unchecked_sub(1);
        (last, num.add(last).read())
    };
    let shift = divisor.leading_zeros();
    let mut remaining = len;
    let mut remainder = 0;
    if top < divisor {
        remainder = top;
        remaining = last;
        if WRITE_QUOTIENT {
            // SAFETY: last < len; the high input was consumed above.
            unsafe {
                quotient.add(last).write(0);
            }
        }
    } else if shift == 0 {
        // D >= B/2 and top >= D imply top/D == 1.
        // SAFETY: this branch proves top >= divisor.
        remainder = unsafe { top.unchecked_sub(divisor) };
        remaining = last;
        if WRITE_QUOTIENT {
            // SAFETY: last < len; the high input was consumed above.
            unsafe {
                quotient.add(last).write(1);
            }
        }
    }
    if remaining == 0 {
        return remainder;
    }
    let preinverse_cutoff = if shift == 0 {
        DIVISION_SINGLE_NORMALIZED_PREINVERSE
    } else {
        DIVISION_SINGLE_UNNORMALIZED_PREINVERSE
    };
    if remaining < preinverse_cutoff {
        for index in (0..remaining).rev() {
            // SAFETY: index < remaining <= len; remainder < divisor bounds quotient.
            unsafe {
                let (digit, rem) =
                    ArchKernels::divrem_1_unchecked(num.add(index).read(), remainder, divisor);
                remainder = rem;
                if WRITE_QUOTIENT {
                    quotient.add(index).write(digit);
                }
            }
        }
        return remainder;
    }
    let normalized = divisor << shift;
    // SAFETY: normalized >= B/2 implies !normalized < normalized.
    let (reciprocal, _) =
        unsafe { ArchKernels::divrem_1_unchecked(Limb::MAX, !normalized, normalized) };
    if shift == 0 {
        for i in (0..remaining).rev() {
            // SAFETY: i < remaining <= len; input is consumed before any overlapping write.
            unsafe {
                let (digit, next) = Division::divrem_2by1_reciprocal(
                    remainder,
                    num.add(i).read(),
                    normalized,
                    reciprocal,
                );
                remainder = next;
                if WRITE_QUOTIENT {
                    quotient.add(i).write(digit);
                }
            }
        }
        return remainder;
    }
    // SAFETY: nonzero divisor with shift != 0 gives 0 < shift < Limb::BITS.
    let complement = unsafe { Limb::BITS.unchecked_sub(shift) };
    remainder <<= shift;
    for i in (0..remaining).rev() {
        // SAFETY: i < remaining <= len; input is consumed before any overlapping write.
        unsafe {
            let limb = num.add(i).read();
            let (digit, next) = Division::divrem_2by1_reciprocal(
                remainder | (limb >> complement),
                limb << shift,
                normalized,
                reciprocal,
            );
            remainder = next;
            if WRITE_QUOTIENT {
                quotient.add(i).write(digit);
            }
        }
    }
    remainder >> shift
}

impl Division {
    /// Divides `(u1*B + u0)` by a normalized limb using
    /// `v = floor((B²-1)/d)-B`, with `B = 2^LIMB_BITS` and `u1 < d`.
    ///
    /// Adding one to the reciprocal estimate places it within one of the exact
    /// quotient. The low reciprocal product distinguishes a negative residue
    /// from its limb-radix wrap; one final upward correction leaves `0 <= r < d`.
    ///
    /// Reference: Möller–Granlund, "Improved Division by Invariant Integers",
    /// Section II, Equation (3), DOI: 10.1109/TC.2010.143.
    #[expect(
        clippy::inline_always,
        reason = "Inlining preserves the scalar division recurrence and exposes multiplier scheduling to the loop"
    )]
    #[inline(always)]
    #[must_use]
    pub fn divrem_2by1_reciprocal(u1: Limb, u0: Limb, d: Limb, v: Limb) -> (Limb, Limb) {
        debug_assert!(u1 < d, "the quotient must fit a limb");
        debug_assert!(d >> (Limb::BITS - 1) != 0, "normalized divisor");
        // e:l = (B+v)*u1+u0, q_hat=e+1. Algorithm 4 bounds q_hat-q to
        // {-1,0,1} and proves r>l detects the downward correction from
        // r=(u0-q_hat*d) mod B. q_hat may equal B: its modular encoding zero
        // becomes B-1 on the required decrement. One final correction suffices.
        let (low, high) = ArchKernels::mul_limb_lo_hi(v, u1);
        let (bound, carry) = low.overflowing_add(u0);
        // K = B + v = floor((B^2 - 1)/d) >= B and u1 < d give u1*K + u0 < B^2.
        let (estimate, overflow) = u1.carrying_add(high, carry);
        debug_assert!(!overflow, "u1*K + u0 < B^2 keeps estimate in Limb");
        // The estimate plus one may equal B, encoded as zero modulo B.
        let mut quotient = estimate.wrapping_add(1);
        let mut remainder = u0.wrapping_sub(quotient.wrapping_mul(d));
        if remainder > bound {
            quotient = quotient.wrapping_sub(1);
            remainder = remainder.wrapping_add(d);
        }
        if remainder >= d {
            // SAFETY: the corrected estimate is at most floor(U/d). This
            // residue proves it is smaller; u1<d bounds the exact quotient
            // below B. The branch also proves remainder >= d.
            unsafe {
                quotient = quotient.unchecked_add(1);
                remainder = remainder.unchecked_sub(d);
            }
        }
        (quotient, remainder)
    }
}

/// Splits an exact binary shift into quotient limbs and the low-bit residue.
///
/// # Safety
/// `len>0`, `divisor` is a nonzero power of two, and `num` covers len
/// initialized aligned limbs. When writing, `quotient` covers len writable
/// aligned limbs and either equals num or is disjoint. Otherwise it is unused.
unsafe fn div_rem_power_of_two_raw<const WRITE_QUOTIENT: bool>(
    num: *const Limb,
    len: usize,
    divisor: Limb,
    quotient: *mut Limb,
) -> Limb {
    let shift = divisor.trailing_zeros();
    // SAFETY: len>0 proves the low limb exists; the nonzero power of two
    // has an exact predecessor whose set bits select the remainder.
    let remainder = unsafe { num.read() & divisor.unchecked_sub(1) };
    if WRITE_QUOTIENT {
        if shift == 0 {
            // SAFETY: both spans cover len limbs; copy permits exact overlap.
            unsafe {
                copy(num, quotient, len);
            }
        } else {
            // SAFETY: len>0 and the divisor class give 0<shift<Limb::BITS.
            let (last, complement) =
                unsafe { (len.unchecked_sub(1), Limb::BITS.unchecked_sub(shift)) };
            for index in 0..last {
                // SAFETY: index+1<=last<len. Ascending writes consume both
                // inputs before changing the lower one, preserving later reads
                // even when the source and destination coincide exactly.
                unsafe {
                    let low = num.add(index).read();
                    let high = num.add(index.unchecked_add(1)).read();
                    quotient
                        .add(index)
                        .write((low >> shift) | (high << complement));
                }
            }
            // SAFETY: last<len and the preceding writes stop below last.
            unsafe {
                quotient.add(last).write(num.add(last).read() >> shift);
            }
        }
    }
    remainder
}
