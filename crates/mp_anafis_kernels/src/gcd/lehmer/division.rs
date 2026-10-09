//! Register-only division for double-limb quotient simulation.

#![expect(
    unsafe_code,
    reason = "positive normalized divisors and high-word bounds prove each native quotient fits a limb"
)]

use core::num::NonZeroUsize;

use core_anafis::{DoubleLimb, LIMB_BITS, Limb};

use crate::arch::ArchKernels;

use super::Gcd;

impl Gcd {
    /// Divides a double-limb value by a positive double-limb divisor.
    ///
    /// Quotients above `Limb::MAX` return `(B, 0)`, where `B=2^LIMB_BITS`.
    /// Simulation rejects that sentinel; callers with a divisor at least `B`
    /// prove it unreachable and receive the exact quotient and remainder.
    #[must_use]
    #[expect(
        clippy::as_conversions,
        reason = "DoubleLimb is split into exact Limb-sized halves and recombined without loss"
    )]
    #[cfg_attr(
        target_pointer_width = "32",
        expect(
            clippy::cast_possible_truncation,
            reason = "DoubleLimb (u64) halves are explicitly masked/shifted to Limb (u32) on 32-bit targets"
        )
    )]
    pub fn div_rem_wide(numerator: DoubleLimb, divisor: DoubleLimb) -> (DoubleLimb, DoubleLimb) {
        debug_assert!(divisor != 0, "wide Lehmer divisor must be nonzero");
        let numerator_high = numerator.wrapping_shr(Limb::BITS) as Limb;
        let numerator_low = numerator as Limb;
        let divisor_high = divisor.wrapping_shr(Limb::BITS) as Limb;
        let divisor_low = divisor as Limb;

        let Some(nz_divisor_high) = NonZeroUsize::new(divisor_high) else {
            if numerator_high >= divisor_low {
                return (DoubleLimb::from(1_u8) << LIMB_BITS, 0);
            }
            // SAFETY: divisor is positive and has a zero high word, so its
            // low word is positive. This branch proves numerator_high<divisor_low.
            let (quotient, remainder) = unsafe {
                ArchKernels::divrem_1_unchecked(numerator_low, numerator_high, divisor_low)
            };
            return (quotient as DoubleLimb, remainder as DoubleLimb);
        };

        // For N=n1*B+n0 and D=d1*B+d0, q0=floor(n1/d1) overestimates N/D.
        // If q0<=d1, the omitted q0*d0 is below d1*B<=D; one correction suffices.
        // SAFETY: divisor_high>0 and the high dividend word is zero.
        let (head_quotient, head_remainder) =
            unsafe { ArchKernels::divrem_1_unchecked(numerator_high, 0, divisor_high) };
        if head_quotient <= divisor_high {
            let prefix =
                ((head_remainder as DoubleLimb) << LIMB_BITS) | numerator_low as DoubleLimb;
            let product = (head_quotient as DoubleLimb).wrapping_mul(divisor_low as DoubleLimb);
            let (remainder, underflow) = prefix.overflowing_sub(product);
            return (
                head_quotient.wrapping_sub(Limb::from(underflow)) as DoubleLimb,
                if underflow {
                    remainder.wrapping_add(divisor)
                } else {
                    remainder
                },
            );
        }

        // Using NonZeroUsize proves `shift < Limb::BITS`, eliminating dead
        // >=64-bit shift guards in the DoubleLimb shift/unshift paths.
        let shift = nz_divisor_high.leading_zeros();
        let (n2, n1, n0, d1, d0) = if shift == 0 {
            (0, numerator_high, numerator_low, divisor_high, divisor_low)
        } else {
            // SAFETY: `nz_divisor_high` proves `0 < shift < Limb::BITS`, so
            // `lower_shift` is also strictly below `Limb::BITS`.
            unsafe {
                let lower_shift = Limb::BITS.unchecked_sub(shift);
                (
                    numerator_high.unchecked_shr(lower_shift),
                    numerator_high.unchecked_shl(shift) | numerator_low.unchecked_shr(lower_shift),
                    numerator_low.unchecked_shl(shift),
                    divisor_high.unchecked_shl(shift) | divisor_low.unchecked_shr(lower_shift),
                    divisor_low.unchecked_shl(shift),
                )
            }
        };
        let d_norm = ((d1 as DoubleLimb) << LIMB_BITS) | d0 as DoubleLimb;

        // Normalization gives n2<B/2<=d1, so the quotient fits one limb and
        // overestimates the true quotient by at most 2 (Knuth Theorem B).
        // SAFETY: d1>0 and n2<d1 prove the native division preconditions.
        let (mut quotient, quotient_remainder) =
            unsafe { ArchKernels::divrem_1_unchecked(n1, n2, d1) };
        let quotient_low_product = (quotient as DoubleLimb).wrapping_mul(d0 as DoubleLimb);
        let remainder_window = ((quotient_remainder as DoubleLimb) << LIMB_BITS) | n0 as DoubleLimb;
        // N_norm - q*D_norm = remainder_window - quotient_low_product.
        // Underflow implies -2*D_norm < N_norm - q*D_norm < 0; adding D_norm
        // overflows DoubleLimb iff one decrement restores a nonnegative residue,
        // otherwise a second addition of D_norm is guaranteed nonnegative.
        let (mut normalized_remainder, underflow) =
            remainder_window.overflowing_sub(quotient_low_product);
        if underflow {
            quotient = quotient.wrapping_sub(1);
            let (next_rem, carry) = normalized_remainder.overflowing_add(d_norm);
            normalized_remainder = next_rem;
            if !carry {
                quotient = quotient.wrapping_sub(1);
                normalized_remainder = normalized_remainder.wrapping_add(d_norm);
            }
        }

        let rem_out = if shift == 0 {
            normalized_remainder
        } else {
            // SAFETY: `0 < shift < Limb::BITS`, so shifting both halves emits
            // a single `shrd` + `shrx` with zero `>= 64` guard cmovs.
            unsafe {
                let lower_shift = Limb::BITS.unchecked_sub(shift);
                let r_hi = normalized_remainder.wrapping_shr(Limb::BITS) as Limb;
                let r_lo = normalized_remainder as Limb;
                let out_lo = r_lo.unchecked_shr(shift) | r_hi.unchecked_shl(lower_shift);
                let out_hi = r_hi.unchecked_shr(shift);
                ((out_hi as DoubleLimb) << LIMB_BITS) | out_lo as DoubleLimb
            }
        };
        (quotient as DoubleLimb, rem_out)
    }
}
