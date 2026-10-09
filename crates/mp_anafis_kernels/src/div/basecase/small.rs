//! Division shortcuts for powers of two and equal-width scalar quotients.

#![expect(
    unsafe_code,
    reason = "canonical equal-width operands bound leading loads and admitted scalar corrections bound multiply-subtract spans"
)]

use core::{cmp::Ordering, ptr::copy_nonoverlapping};

use core_anafis::Limb;

use crate::{add::Addition, arch::ArchKernels, scratch::LimbSink};

use super::{CompleteDivisionMode, DIVISION_SMALL_QUOTIENT_MAX, Division, QuotientAndRemainder};

impl Division {
    /// Resolves division by a power of two, leaving both outputs untouched
    /// when the divisor has another set bit.
    ///
    /// The divisor is canonical and nonzero; the numerator is at least as
    /// wide. For `D = 2^s * B^k`, the quotient reads only limbs `k..` and
    /// the remainder reads only the first k limbs and s low bits. Keeping k
    /// and s separate avoids overflowing a bit count on 16-bit targets.
    pub fn power_of_two<Mode: CompleteDivisionMode>(
        num: &[Limb],
        den: &[Limb],
        quotient: &mut impl LimbSink,
        remainder: &mut impl LimbSink,
    ) -> bool {
        // SAFETY: the caller validates a canonical nonzero divisor.
        let (&top, lower) = unsafe { den.split_last().unwrap_unchecked() };
        if !top.is_power_of_two() || lower.iter().any(|&limb| limb != 0) {
            return false;
        }
        let whole = lower.len();
        let shift = top.trailing_zeros();
        if Mode::WRITE_QUOTIENT {
            // SAFETY: whole < den.len() <= num.len(), so this canonical
            // suffix exists and still ends at the numerator's nonzero top.
            let source = unsafe { num.get_unchecked(whole..) };
            if shift == 0 {
                quotient.copy_from_limbs(source);
            } else {
                let output = quotient.prepare_write(source.len());
                // SAFETY: 0<shift<Limb::BITS. The canonical suffix is
                // nonempty and initialized; the disjoint output slice reserves
                // source.len() writable limbs. The shift initializes that
                // complete span directly before commit_len exposes them.
                unsafe {
                    let _ = ArchKernels::rshift_into_unchecked(
                        output.as_mut_ptr().cast::<Limb>(),
                        source.as_ptr(),
                        source.len(),
                        shift,
                    );
                    quotient.commit_len(source.len());
                }
                quotient.normalize();
            }
        }
        if Mode::WRITE_REMAINDER {
            // SAFETY: whole+1 == den.len() <= num.len(); the optional
            // partial limb therefore fits both the input and usize.
            let width = unsafe { whole.unchecked_add(usize::from(shift != 0)) };
            let output = remainder.prepare_write(width);
            // SAFETY: the initialized numerator and exclusive output span
            // cover width aligned limbs and have disjoint owners. The copy
            // initializes whole low limbs; the masked source limb initializes
            // the optional final slot without copying or rereading that slot.
            // A nonzero shift is below Limb::BITS, so 1<<shift is positive.
            unsafe {
                let destination = output.as_mut_ptr().cast::<Limb>();
                copy_nonoverlapping(num.as_ptr(), destination, whole);
                if shift != 0 {
                    destination
                        .add(whole)
                        .write(*num.get_unchecked(whole) & (1_usize << shift).unchecked_sub(1));
                }
                remainder.commit_len(width);
            }
            remainder.normalize();
        }
        true
    }

    /// Computes an equal-width division whose quotient fits a small scalar.
    ///
    /// The caller supplies canonical nonzero operands of equal limb count.
    /// Estimates zero and one use the leading limbs directly; equal leading
    /// limbs delegate to trivial zero-or-one division. Otherwise `d_top < B/2`
    /// gives a positive normalization shift `s`, and one hardware 2-by-1
    /// division on the top normalized limbs produces `q_hat` satisfying
    /// `q <= q_hat <= q + 1` for every admitted quotient `<= DIVISION_SMALL_QUOTIENT_MAX`.
    /// At most one divisor add-back finishes the remainder.
    pub fn small_quotient_div_rem(
        u_limbs: &[Limb],
        v_limbs: &[Limb],
        quotient_out: &mut impl LimbSink,
        rem_out: &mut impl LimbSink,
    ) -> bool {
        let u_len = u_limbs.len();
        debug_assert!(
            u_len != 0 && u_len == v_limbs.len(),
            "the dispatcher establishes nonempty equal-width operands"
        );
        // SAFETY: both canonical slices have the same strictly positive length.
        let (numerator_top, denominator_top) = unsafe {
            (
                *u_limbs.get_unchecked(u_len.unchecked_sub(1)),
                *v_limbs.get_unchecked(u_len.unchecked_sub(1)),
            )
        };
        if numerator_top == denominator_top {
            let completed =
                Self::trivial::<QuotientAndRemainder>(u_limbs, v_limbs, quotient_out, rem_out);
            debug_assert!(completed, "equal leading limbs bound the quotient by one");
            return true;
        }
        if numerator_top < denominator_top {
            quotient_out.clear();
            rem_out.copy_from_limbs(u_limbs);
            return true;
        }
        // Unequal leading limbs already prove U>D here. For p=n-1,
        // u_top<2*d_top gives U<(u_top+1)*B^p<=2*d_top*B^p<=2*D.
        // The halved comparison proves this bound without overflow or division.
        if numerator_top >> 1 < denominator_top {
            quotient_out.set_limb(1);
            let underflowed = Addition::sub_limbs_into(u_limbs, v_limbs, rem_out);
            debug_assert!(
                !underflowed,
                "unequal leading limbs prove u_limbs > v_limbs"
            );
            return true;
        }
        // `numerator_top >> 1 >= denominator_top` proves `0 < denominator_top < B/2`,
        // so `1 <= shift < Limb::BITS` and `complement = Limb::BITS - shift` is in `1..Limb::BITS`.
        let shift = denominator_top.leading_zeros();
        // SAFETY: 1 <= shift < Limb::BITS bounds complement; u_len >= 2 bounds index u_len - 2.
        let (u_next, v_next, complement) = unsafe {
            let complement = Limb::BITS.unchecked_sub(shift);
            if u_len >= 2 {
                let next_idx = u_len.unchecked_sub(2);
                (
                    *u_limbs.get_unchecked(next_idx),
                    *v_limbs.get_unchecked(next_idx),
                    complement,
                )
            } else {
                (0, 0, complement)
            }
        };
        let v_norm = (denominator_top << shift) | (v_next >> complement);
        let u_hi = numerator_top >> complement;
        let u_lo = (numerator_top << shift) | (u_next >> complement);
        // SAFETY: `v_norm >= B/2` and `complement >= 1` give `u_hi <= (B - 1) >> 1 < B/2 <= v_norm`,
        // so the normalized 2-by-1 quotient always fits one native limb.
        let (mut quotient, _) = unsafe { ArchKernels::divrem_1_unchecked(u_lo, u_hi, v_norm) };
        if quotient > DIVISION_SMALL_QUOTIENT_MAX {
            return false;
        }
        if quotient == 1 {
            // `u_top > v_top` already established `U > D`, so `1 <= q <= q_hat = 1` is exact.
            quotient_out.set_limb(1);
            let underflowed = Addition::sub_limbs_into(u_limbs, v_limbs, rem_out);
            debug_assert!(
                !underflowed,
                "unequal leading limbs prove u_limbs > v_limbs"
            );
            return true;
        }
        // Since `v_norm >= B/2` and `quotient <= DIVISION_SMALL_QUOTIENT_MAX < B/2`,
        // `0 <= q_hat - q <= 1` and `q_hat * D - U < D < B^n`.
        rem_out.copy_from_limbs(u_limbs);
        let sub_mul = ArchKernels::selected_sub_mul_limbs_unchecked();
        // SAFETY: the copied exclusive remainder and immutable divisor cover
        // u_len initialized, aligned, disjoint limbs; CPU selection is complete.
        let (product_carry, low_borrow) = unsafe {
            sub_mul(
                rem_out.as_limbs_mut().as_mut_ptr(),
                v_limbs.as_ptr(),
                u_len,
                quotient,
            )
        };
        // SAFETY: the product carry is below quotient and low_borrow <= 1,
        // so their sum is at most quotient <= Limb::MAX (and <= 1 by `q_hat - q <= 1`).
        let borrow = unsafe { product_carry.unchecked_add(low_borrow) };
        debug_assert!(
            borrow <= 1,
            "normalized estimate bounds deficit to at most D"
        );
        if borrow != 0 {
            let carry = Addition::add_slice_in_place(rem_out.as_limbs_mut(), v_limbs);
            debug_assert_eq!(
                carry, 1,
                "one divisor add-back restores nonnegative remainder"
            );
            // SAFETY: `quotient >= 2` in this branch.
            quotient = unsafe { quotient.unchecked_sub(1) };
        }
        rem_out.normalize();
        debug_assert_eq!(
            Addition::cmp_limbs(rem_out.as_limbs(), v_limbs),
            Ordering::Less,
            "corrected remainder is below the divisor"
        );
        quotient_out.set_limb(quotient);
        true
    }

    /// Compares nonempty equal-width canonical values with `num < 2*den`.
    ///
    /// A set high divisor bit makes 2*den wider than num. Otherwise the carry
    /// into each doubled limb comes only from its immediate lower neighbor,
    /// permitting a descending comparison without materializing the product.
    #[must_use]
    pub fn less_than_double(num: &[Limb], den: &[Limb]) -> bool {
        debug_assert!(
            !den.is_empty() && num.len() == den.len(),
            "doubling comparison requires nonempty matching lengths"
        );
        // SAFETY: the sole trivial-division caller supplies nonempty equal
        // widths; every high limb is initialized and canonical.
        let (&top, lower) = unsafe { den.split_last().unwrap_unchecked() };
        // Supported limbs have 16, 32, or 64 bits, so the high-bit index exists.
        if top >> (Limb::BITS - 1) != 0 {
            return true;
        }
        for index in (1..den.len()).rev() {
            // SAFETY: 1<=index<den.len()=num.len() bounds both current limbs
            // and index-1 within the initialized lower divisor prefix.
            let (num_limb, den_limb, previous) = unsafe {
                (
                    *num.get_unchecked(index),
                    *den.get_unchecked(index),
                    *lower.get_unchecked(index.unchecked_sub(1)),
                )
            };
            let carry = previous >> (Limb::BITS - 1);
            let doubled = (den_limb << 1) | carry;
            match num_limb.cmp(&doubled) {
                Ordering::Less => return true,
                Ordering::Greater => return false,
                Ordering::Equal => {}
            }
        }
        // SAFETY: both nonempty inputs contain their low limb. Its incoming
        // carry is zero; overflow was compared at index 1 or excluded by the
        // high-bit test for a one-limb divisor.
        unsafe { *num.get_unchecked(0) < (*den.get_unchecked(0) << 1) }
    }
}
