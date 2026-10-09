//! Decimal chunk parsing, schoolbook formatting, and single-limb radix division.

#![expect(
    unsafe_code,
    reason = "Validated decimal blocks bound SWAR arithmetic; nonzero divisors and initialized limb slices establish exact division bounds"
)]

#[cfg(not(target_pointer_width = "16"))]
use core::ptr::read_unaligned;
use core::{mem::MaybeUninit, ptr::copy_nonoverlapping};

use alloc::{string::String, vec::Vec};

use core_anafis::Limb;

use crate::{
    add::Addition,
    div::Division,
    modular::Modular,
    scratch::{LimbSink, ScratchBuffer},
};

use super::{Convert, RadixParameters};

/// Stack working capacity for schoolbook formatting without touching heap or TLS.
const SCHOOLBOOK_STACK_LIMBS: usize = 8;

/// `floor((2^128 - 1) / 10^19) - 2^64` for the normalized decimal divisor.
#[cfg(target_pointer_width = "64")]
#[expect(
    clippy::as_conversions,
    reason = "radix 10 selects an initialized const-table entry; Limb and u64 coincide on 64-bit targets"
)]
const DECIMAL_CHUNK_PREINV: u64 = RadixParameters::CHUNK_RECIPROCALS[10] as u64;

impl Convert {
    /// Formats a canonical limb slice in a validated non-power-of-two `radix`
    /// (`3..=36`) using repeated single-limb block division.
    ///
    /// Values up to 8 limbs format entirely on stack without heap scratch;
    /// wider inputs acquire a pooled [`ScratchBuffer`].
    #[must_use]
    pub fn format_schoolbook_string(limbs: &[Limb], radix: u32) -> String {
        debug_assert!(
            (3..=36).contains(&radix) && !radix.is_power_of_two(),
            "schoolbook formatting requires a non-power-of-two radix in 3..=36"
        );
        if limbs.is_empty() {
            return String::from("0");
        }
        if radix == 10 && limbs.len() <= Modular::INLINE_LIMBS {
            let mut buffer = [MaybeUninit::<u8>::uninit(); Self::SMALL_DECIMAL_BUF_LEN];
            return String::from(Self::format_small_decimal_into_buf(limbs, &mut buffer));
        }
        let capacity =
            Modular::significant_bits(limbs).map_or(0, |bits| Self::estimated_digits(bits, radix));
        let mut output = Vec::with_capacity(capacity);
        let mut stack_buf = [0_usize; SCHOOLBOOK_STACK_LIMBS];
        let mut heap_buf = ScratchBuffer::new();
        let work: &mut [Limb] = if limbs.len() <= SCHOOLBOOK_STACK_LIMBS {
            // SAFETY: `limbs.len() <= SCHOOLBOOK_STACK_LIMBS` bounds the stack prefix.
            unsafe {
                copy_nonoverlapping(limbs.as_ptr(), stack_buf.as_mut_ptr(), limbs.len());
                stack_buf.get_unchecked_mut(..limbs.len())
            }
        } else {
            heap_buf.copy_from_limbs(limbs);
            heap_buf.as_mut_slice()
        };

        if radix == 10 {
            Self::write_decimal_chunks(work, &mut output);
        } else {
            #[expect(
                clippy::as_conversions,
                reason = "validated radix in 3..=36 fits Limb on every target"
            )]
            let radix_limb = radix as Limb;
            let parameters = RadixParameters::for_limb(radix);
            // SAFETY: validated `radix` in `3..=36` indexes the 37-entry table.
            let reciprocal =
                unsafe { *RadixParameters::CHUNK_RECIPROCALS.get_unchecked(radix_limb) };
            let mut active = work.len();
            while active != 0 {
                // SAFETY: `active <= work.len()` tracks the normalized working prefix.
                let (next_len, remainder) = Self::div_rem_small_slice(
                    unsafe { work.get_unchecked_mut(..active) },
                    parameters.max_power,
                    reciprocal,
                );
                let full_width = next_len != 0;
                Self::write_radix_chunk::<true>(
                    remainder,
                    radix_limb,
                    parameters,
                    full_width,
                    &mut output,
                );
                active = next_len;
            }
        }

        output.reverse();
        // SAFETY: ASCII decimal digits and lowercase letters are valid UTF-8.
        unsafe { String::from_utf8_unchecked(output) }
    }

    /// Divides `limbs` in place by a single-limb `divisor`, returning
    /// `(normalized_len, remainder)`.
    ///
    /// Requires `divisor > 0` and `reciprocal = floor((2^(2W)-1) / (divisor << lz)) - 2^W`.
    #[must_use]
    pub fn div_rem_small_slice(
        limbs: &mut [Limb],
        divisor: Limb,
        reciprocal: Limb,
    ) -> (usize, Limb) {
        debug_assert_ne!(divisor, 0, "radix division requires a nonzero divisor");
        let shift = divisor.leading_zeros();
        // SAFETY: `divisor > 0` gives `shift < W`; normalization discards no bits.
        let d_norm = unsafe { divisor.unchecked_shl(shift) };
        let mut remainder = 0;
        if shift == 0 {
            for limb in limbs.iter_mut().rev() {
                (*limb, remainder) =
                    Division::divrem_2by1_reciprocal(remainder, *limb, d_norm, reciprocal);
            }
        } else {
            // SAFETY: `0 < shift < Limb::BITS` bounds the complementary shift.
            let complement = unsafe { Limb::BITS.unchecked_sub(shift) };
            for limb in limbs.iter_mut().rev() {
                // Normalized remainders are multiples of `2^shift`, so OR appends
                // the next limb's high bits directly into the zero low-bit span.
                let high = remainder | (*limb >> complement);
                (*limb, remainder) =
                    Division::divrem_2by1_reciprocal(high, *limb << shift, d_norm, reciprocal);
            }
        }
        (Addition::normalized_len(limbs), remainder >> shift)
    }

    /// Divides `limbs` in place by [`Self::DECIMAL_CHUNK_DIVISOR`], returning
    /// `(normalized_len, remainder)`.
    #[cfg(target_pointer_width = "64")]
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "On 64-bit targets Limb and u64 coincide; the u128 product splits cleanly into high and low 64-bit halves"
    )]
    #[must_use]
    #[inline]
    pub fn div_rem_decimal_chunk_slice(limbs: &mut [Limb]) -> (usize, Limb) {
        const D: u64 = Convert::DECIMAL_CHUNK_DIVISOR as u64;
        const DI: u64 = DECIMAL_CHUNK_PREINV;

        let mut remainder = 0_u64;
        for limb in limbs.iter_mut().rev() {
            let low = *limb as u64;
            let high = remainder;

            // SAFETY: both factors fit u64; their product is below `2^128`.
            let product = unsafe { u128::from(high).unchecked_mul(u128::from(DI)) };
            let product_high = product.wrapping_shr(64) as u64;
            let product_low = product as u64;

            let (estimate_low, carry) = product_low.overflowing_add(low);

            let mut quotient = product_high
                .wrapping_add(high)
                .wrapping_add(1)
                .wrapping_add(u64::from(carry));

            let mut next_remainder = low.wrapping_sub(quotient.wrapping_mul(D));

            if next_remainder > estimate_low {
                quotient = quotient.wrapping_sub(1);
                next_remainder = next_remainder.wrapping_add(D);
            }

            if next_remainder >= D {
                quotient = quotient.wrapping_add(1);
                next_remainder = next_remainder.wrapping_sub(D);
            }

            *limb = quotient as Limb;
            remainder = next_remainder;
        }

        (Addition::normalized_len(limbs), remainder as Limb)
    }

    /// Divides `limbs` in place by [`Self::DECIMAL_CHUNK_DIVISOR`], returning
    /// `(normalized_len, remainder)`.
    #[cfg(not(target_pointer_width = "64"))]
    #[must_use]
    #[inline]
    pub fn div_rem_decimal_chunk_slice(limbs: &mut [Limb]) -> (usize, Limb) {
        // SAFETY: radix 10 selects the normalized decimal chunk reciprocal.
        let reciprocal = unsafe { *RadixParameters::CHUNK_RECIPROCALS.get_unchecked(10) };
        Self::div_rem_small_slice(limbs, Self::DECIMAL_CHUNK_DIVISOR, reciprocal)
    }

    /// Validates and decodes at most [`Self::DECIMAL_CHUNK_DIGITS`] ASCII decimal
    /// digits, returning `None` if any byte is outside `b'0'..=b'9'`.
    #[must_use]
    #[inline]
    pub fn parse_decimal_chunk(bytes: &[u8]) -> Option<Limb> {
        debug_assert!(
            bytes.len() <= Self::DECIMAL_CHUNK_DIGITS,
            "decimal chunks fit one limb"
        );
        let mut value: Limb = 0;
        #[cfg(not(target_pointer_width = "16"))]
        let remainder = {
            let mut remaining = bytes;
            while remaining.len() >= 8 {
                // SAFETY: `remaining.len() >= 8` proves eight initialized bytes;
                // unaligned read accepts every byte address.
                let word =
                    u64::from_le(unsafe { read_unaligned(remaining.as_ptr().cast::<u64>()) });
                // Valid ASCII digits `'0'..='9'` neither borrow on `- 0x30` nor carry on `+ 0x46`.
                let digits = word.wrapping_sub(0x3030_3030_3030_3030);
                if (digits | word.wrapping_add(0x4646_4646_4646_4646)) & 0x8080_8080_8080_8080 != 0
                {
                    return None;
                }
                // SAFETY: each lane holds `0..=9`; pairs stay `< 100`, groups `< 10_000`,
                // and the 8-digit block `< 10^8` fits 32- and 64-bit `Limb`.
                unsafe {
                    let pairs = (digits & 0x00ff_00ff_00ff_00ff)
                        .unchecked_mul(10)
                        .unchecked_add((digits >> 8) & 0x00ff_00ff_00ff_00ff);
                    let groups = (pairs & 0x0000_ffff_0000_ffff)
                        .unchecked_mul(100)
                        .unchecked_add((pairs >> 16) & 0x0000_ffff_0000_ffff);
                    let block = (groups & 0xffff_ffff)
                        .unchecked_mul(10_000)
                        .unchecked_add(groups >> 32);
                    value = value
                        .unchecked_mul(100_000_000)
                        .unchecked_add(Limb::try_from(block).unwrap_unchecked());
                    remaining = remaining.get_unchecked(8..);
                }
            }
            remaining
        };
        #[cfg(target_pointer_width = "16")]
        let remainder = bytes;
        for &byte in remainder {
            let digit = byte.wrapping_sub(b'0');
            if digit >= 10 {
                return None;
            }
            // SAFETY: validated prefix stays below `10^DECIMAL_CHUNK_DIGITS <= Limb::MAX`.
            value = unsafe { value.unchecked_mul(10).unchecked_add(Limb::from(digit)) };
        }
        Some(value)
    }
}
