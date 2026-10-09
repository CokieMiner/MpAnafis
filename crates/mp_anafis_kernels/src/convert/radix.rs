//! Limb-sized radix parameters, digit bounds, and compile-time ASCII tables.

#![expect(
    unsafe_code,
    reason = "Validated radices and digit widths bound ASCII arithmetic, const-table indices, shifts, and normalized reciprocal calculations"
)]

use core::num::NonZeroU32;

use core_anafis::{DoubleLimb, Limb};

use super::{Convert, ConvertDispatch};

/// Limb-sized parameters and compile-time lookup tables shared by radix
/// parsing and formatting (`2..=36`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct RadixParameters {
    /// Largest `k` such that `radix^k` fits in a [`Limb`].
    pub max_digits: usize,
    /// `radix^max_digits`.
    pub max_power: Limb,
}

const RADIX_PARAMETERS: [(usize, Limb); 37] = radix_parameters();

impl RadixParameters {
    /// Eight binary ASCII digits per source byte.
    pub const BINARY_BYTE_DIGITS: [[u8; 8]; 256] = power_of_two_byte_digits::<8>(1);
    /// Four base-4 ASCII digits per source byte.
    pub const BASE4_BYTE_DIGITS: [[u8; 4]; 256] = power_of_two_byte_digits::<4>(2);
    /// Two lowercase hexadecimal ASCII digits per source byte.
    pub const HEX_BYTE_DIGITS: [[u8; 2]; 256] = power_of_two_byte_digits::<2>(4);
    /// 32-entry lowercase ASCII lookup table for octal (`3`-bit) digits.
    pub const BASE8_DIGITS: [u8; 32] = power_of_two_digit_bytes::<3>();
    /// 32-entry lowercase ASCII lookup table for base-32 (`5`-bit) digits.
    pub const BASE32_DIGITS: [u8; 32] = power_of_two_digit_bytes::<5>();
    /// Normalized single-limb reciprocals of the maximal native radix powers.
    ///
    /// Entry `r` (`2..=36`) holds `floor((2^(2W) - 1) / (r^m << leading_zeros(r^m))) - 2^W`.
    pub const CHUNK_RECIPROCALS: [Limb; 37] = radix_chunk_reciprocals();

    /// Returns the limb-sized parameters for a validated radix in `2..=36`.
    #[must_use]
    #[inline]
    pub const fn for_limb(radix: u32) -> Self {
        debug_assert!(
            matches!(radix, 2..=36),
            "radix parameters require radix 2..=36"
        );
        #[expect(
            clippy::as_conversions,
            reason = "A validated radix in 2..=36 fits usize on every supported pointer width and converts in const evaluation"
        )]
        let index = radix as usize;
        // SAFETY: callers validate `2 <= radix <= 36`, selecting one of the 37 entries.
        let (max_digits, max_power) = unsafe { *RADIX_PARAMETERS.as_ptr().add(index) };
        Self {
            max_digits,
            max_power,
        }
    }
}

impl Convert {
    /// Largest power of ten fitting in a single [`Limb`] (`10^19`, `10^9`, or `10^4`).
    pub const DECIMAL_CHUNK_DIVISOR: Limb = RadixParameters::for_limb(10).max_power;
    /// Decimal digits per [`Self::DECIMAL_CHUNK_DIVISOR`] (`19`, `9`, or `4`).
    pub const DECIMAL_CHUNK_DIGITS: usize = RadixParameters::for_limb(10).max_digits;

    /// Upper-bounds the digit count for a caller-validated radix in `2..=36`.
    ///
    /// For `k = floor(log2(radix))`, `radix >= 2^k`. A value with `bits`
    /// significant bits is below `2^bits <= radix^ceil(bits / k)`, so the
    /// ceiling alone bounds its digit count without overflowing `usize`.
    #[must_use]
    pub const fn estimated_digits(significant_bits: usize, radix: u32) -> usize {
        debug_assert!(
            radix >= 2 && radix <= 36,
            "digit estimation requires radix 2..=36"
        );
        // SAFETY: validated `radix >= 2` is nonzero.
        let floor = unsafe { NonZeroU32::new_unchecked(radix) }.ilog2();
        match floor {
            1 => significant_bits,
            2 => significant_bits.div_ceil(2),
            3 => significant_bits.div_ceil(3),
            4 => significant_bits.div_ceil(4),
            _ => {
                debug_assert!(floor == 5, "the remaining radix logarithm is five");
                significant_bits.div_ceil(5)
            }
        }
    }

    /// Returns the schoolbook-to-recursive formatting threshold (in limbs) for
    /// a validated non-power-of-two radix in `3..=36`.
    #[must_use]
    #[inline]
    pub const fn recursive_threshold<D: ConvertDispatch>(radix: u32) -> usize {
        debug_assert!(
            radix >= 3 && radix <= 36 && !radix.is_power_of_two(),
            "recursive thresholds require a supported non-power-of-two radix"
        );
        match radix {
            3..=9 => D::RADIX_FORMAT_SMALL_RECURSIVE_THRESHOLD,
            10 => D::RADIX_FORMAT_DECIMAL_RECURSIVE_THRESHOLD,
            _ => {
                debug_assert!(radix >= 11 && radix <= 36, "the remaining radix is large");
                D::RADIX_FORMAT_LARGE_RECURSIVE_THRESHOLD
            }
        }
    }

    /// Returns parsing entry and leaf cutoffs (in limb-sized radix chunks) for
    /// a validated non-power-of-two radix in `3..=36`.
    #[must_use]
    #[inline]
    pub const fn parsing_thresholds<D: ConvertDispatch>(radix: u32) -> (usize, usize) {
        debug_assert!(
            radix >= 3 && radix <= 36 && !radix.is_power_of_two(),
            "parsing thresholds require a supported non-power-of-two radix"
        );
        let entry = match radix {
            3..=9 => D::RADIX_PARSE_SMALL_RECURSIVE_THRESHOLD,
            10 => D::RADIX_PARSE_DECIMAL_RECURSIVE_THRESHOLD,
            _ => {
                debug_assert!(radix >= 11 && radix <= 36, "the remaining radix is large");
                D::RADIX_PARSE_LARGE_RECURSIVE_THRESHOLD
            }
        };
        (entry, D::RADIX_PARSE_LEAF_CHUNKS)
    }

    /// Maps a caller-proved digit in `0..=35` to its lowercase ASCII byte.
    #[must_use]
    #[inline]
    pub const fn byte_from_digit(digit: u8) -> u8 {
        debug_assert!(digit < 36, "radix digits lie in 0..=35");
        if digit < 10 {
            // SAFETY: `digit <= 9` gives at most ASCII `'9'` (57).
            unsafe { b'0'.unchecked_add(digit) }
        } else {
            // SAFETY: `10 <= digit <= 35` gives offset in `0..=25`; `'a' + offset <= 'z'` (122).
            unsafe { b'a'.unchecked_add(digit.unchecked_sub(10)) }
        }
    }
}

/// Derives exact maximal native powers during constant evaluation on the target.
#[expect(
    clippy::indexing_slicing,
    reason = "constant evaluation visits only radix indices 2..=36 in the 37-entry table"
)]
const fn radix_parameters() -> [(usize, Limb); 37] {
    let mut table = [(0, 0); 37];
    let mut radix = 2_usize;
    while radix <= 36 {
        let mut power = 1_usize;
        let mut digits = 0_usize;
        while let Some(next) = power.checked_mul(radix) {
            power = next;
            // SAFETY: `radix >= 2` permits fewer than `Limb::BITS <= 64` powers.
            digits = unsafe { digits.unchecked_add(1) };
        }
        table[radix] = (digits, power);
        // SAFETY: `radix <= 36` bounds its successor by 37 on every target.
        radix = unsafe { radix.unchecked_add(1) };
    }
    table
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::indexing_slicing,
    reason = "Const evaluation masks each digit to four bits and bounds both fixed-array indices"
)]
const fn power_of_two_byte_digits<const DIGITS_PER_BYTE: usize>(
    bits_per_digit: u32,
) -> [[u8; DIGITS_PER_BYTE]; 256] {
    // SAFETY: instantiations use digit widths 1, 2, and 4 (< 16).
    let digit_mask = unsafe { 1_usize.unchecked_shl(bits_per_digit).unchecked_sub(1) };
    let mut table = [[b'0'; DIGITS_PER_BYTE]; 256];
    let mut byte = 0_usize;
    while byte < 256 {
        let mut value = byte;
        let mut index = DIGITS_PER_BYTE;
        while index != 0 {
            // SAFETY: `index != 0` bounds the descending table position.
            index = unsafe { index.unchecked_sub(1) };
            table[byte][index] = Convert::byte_from_digit((value & digit_mask) as u8);
            value = value.wrapping_shr(bits_per_digit);
        }
        // SAFETY: `byte < 256` fits every native width.
        byte = unsafe { byte.unchecked_add(1) };
    }
    table
}

#[expect(
    clippy::as_conversions,
    clippy::indexing_slicing,
    reason = "Const evaluation bounds digit to 0..=31 within the fixed 32-entry table"
)]
const fn power_of_two_digit_bytes<const BITS_PER_DIGIT: u32>() -> [u8; 32] {
    // SAFETY: instantiations use digit widths 3 and 5 (< 8).
    let digit_mask = unsafe { 1_u8.unchecked_shl(BITS_PER_DIGIT).unchecked_sub(1) };
    let mut table = [b'0'; 32];
    let mut digit = 0_u8;
    while digit < 32 {
        table[digit as usize] = Convert::byte_from_digit(digit & digit_mask);
        // SAFETY: `digit < 32` bounds its increment by 32.
        digit = unsafe { digit.unchecked_add(1) };
    }
    table
}

#[expect(
    clippy::as_conversions,
    clippy::indexing_slicing,
    reason = "Const evaluation bounds radix indices to 2..=36 and reciprocals below 2^W; Limb embeds in DoubleLimb"
)]
#[cfg_attr(
    target_pointer_width = "32",
    expect(
        clippy::cast_possible_truncation,
        reason = "quotient - 2^W is strictly below 2^W and fits Limb on 32-bit targets"
    )
)]
const fn radix_chunk_reciprocals() -> [Limb; 37] {
    let mut table = [0; 37];
    let mut radix = 2_u32;
    while radix <= 36 {
        let power = RadixParameters::for_limb(radix).max_power;
        // SAFETY: every supported radix power is nonzero, so `leading_zeros() < W`.
        let normalized = unsafe { power.unchecked_shl(power.leading_zeros()) };
        // SAFETY: normalized divisor is nonzero.
        let quotient = unsafe {
            DoubleLimb::MAX
                .checked_div(normalized as DoubleLimb)
                .unwrap_unchecked()
        };
        let unit: DoubleLimb = 1;
        // SAFETY: `DoubleLimb` has `2W` bits on every supported pointer width.
        let limb_base = unsafe { unit.unchecked_shl(Limb::BITS) };
        // SAFETY: `normalized >= 2^(W-1)` bounds `quotient` in `[2^W, 2^(W+1))`.
        let reciprocal = unsafe { quotient.unchecked_sub(limb_base) };
        table[radix as usize] = reciprocal as Limb;
        // SAFETY: `radix <= 36` bounds its increment by 37.
        radix = unsafe { radix.unchecked_add(1) };
    }
    table
}
