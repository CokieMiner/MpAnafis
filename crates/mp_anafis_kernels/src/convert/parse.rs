//! ASCII digit validation and limb-sized radix chunk parsing into [`LimbSink`].
//!
//! Reference: R. P. Brent and P. Zimmermann, *Modern Computer Arithmetic*,
//! Cambridge University Press, 2011, Section 1.7 (base conversion).

#![expect(
    unsafe_code,
    reason = "Validated radix parameters and checked significant widths bound source chunks, initialize reserved sink slots, and prove normalized length commits"
)]

use core::num::NonZeroUsize;
#[cfg(not(target_pointer_width = "16"))]
use core::ptr::read_unaligned;

use core_anafis::{LIMB_BITS, LIMB_BYTES, Limb};

use crate::{
    modular::Modular,
    scratch::{LimbSink, ScratchBuffer},
};

use super::{Convert, ConvertDispatch, RadixParameters, RadixParseStatus};

/// Stack buffer capacity keeping small parsed values inline without touching heap.
const PARSE_STACK_LIMBS: usize = Modular::INLINE_LIMBS + 2;

/// Number of hexadecimal digits packed into one native `Limb` (`16 / 8 / 4`).
const HEX_DIGITS_PER_LIMB: usize = LIMB_BYTES * 2;

/// Maps ASCII bytes to their base-36 digit value (`0..=35`) or `0xff` when invalid.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::indexing_slicing,
    reason = "Const table construction indexes bounded ASCII ranges 0..10 and 0..26 inside [u8; 256]"
)]
const ASCII_DIGIT_LUT: [u8; 256] = {
    let mut table = [0xff_u8; 256];
    let mut digit = 0_usize;
    while digit < 10 {
        table[b'0' as usize + digit] = digit as u8;
        digit += 1;
    }
    let mut letter = 0_usize;
    while letter < 26 {
        let value = (10 + letter) as u8;
        table[b'a' as usize + letter] = value;
        table[b'A' as usize + letter] = value;
        letter += 1;
    }
    table
};

impl Convert {
    /// Parses a slice of significant ASCII digits (leading `'0'` already trimmed)
    /// in a validated `radix` (`2..=36`) into `out`.
    ///
    /// Empty `significant_bytes` clears `out` to canonical zero and returns
    /// [`RadixParseStatus::Parsed`]. Both letter cases are accepted for digits `>= 10`.
    pub fn parse_radix_into<D: ConvertDispatch>(
        significant_bytes: &[u8],
        radix: u32,
        out: &mut impl LimbSink,
    ) -> RadixParseStatus {
        debug_assert!(
            (2..=36).contains(&radix),
            "radix parsing requires validated radix in 2..=36"
        );
        if significant_bytes.is_empty() {
            out.clear();
            return RadixParseStatus::Parsed;
        }
        if radix.is_power_of_two() {
            return parse_power_of_two_into(significant_bytes, radix, out);
        }
        let parameters = RadixParameters::for_limb(radix);
        let (entry, leaf) = Self::parsing_thresholds::<D>(radix);
        debug_assert!(
            entry > leaf && leaf != 0,
            "parsing entry exceeds leaf cutoff"
        );
        // SAFETY: validated profiles satisfy `entry > leaf >= 1`.
        let schoolbook_chunks = unsafe { entry.unchecked_sub(1) };
        let recursive =
            significant_bytes.len() > parameters.max_digits.saturating_mul(schoolbook_chunks);
        if Self::parse_non_power_of_two_into::<D>(significant_bytes, radix, recursive, leaf, out) {
            RadixParseStatus::Parsed
        } else {
            RadixParseStatus::InvalidDigit
        }
    }

    /// Parses nonempty ASCII bytes in a non-power-of-two `radix` (`3..=36`) using
    /// the caller-selected tier (`recursive`) and `leaf_chunks`, writing the
    /// canonical magnitude into `out`.
    ///
    /// Returns `false` if any byte is outside the radix's ASCII digit domain.
    pub fn parse_non_power_of_two_into<D: ConvertDispatch>(
        bytes: &[u8],
        radix: u32,
        recursive: bool,
        leaf_chunks: usize,
        out: &mut impl LimbSink,
    ) -> bool {
        debug_assert!(
            (3..=36).contains(&radix) && !radix.is_power_of_two() && !bytes.is_empty(),
            "parsing requires a validated non-power-of-two radix and nonempty input"
        );
        debug_assert!(
            leaf_chunks != 0,
            "parsing leaves contain at least one chunk"
        );
        if radix == 10 {
            parse_digits::<D, true>(
                bytes,
                10,
                RadixParameters::for_limb(10),
                recursive,
                leaf_chunks,
                out,
            )
        } else {
            parse_digits::<D, false>(
                bytes,
                radix,
                RadixParameters::for_limb(radix),
                recursive,
                leaf_chunks,
                out,
            )
        }
    }
}

/// Validates chunks and performs schoolbook or divide-and-conquer reconstruction.
fn parse_digits<D: ConvertDispatch, const DECIMAL: bool>(
    bytes: &[u8],
    radix: u32,
    parameters: RadixParameters,
    recursive: bool,
    leaf_chunks: usize,
    out: &mut impl LimbSink,
) -> bool {
    let RadixParameters {
        max_digits,
        max_power,
    } = parameters;
    debug_assert_ne!(
        max_digits, 0,
        "every supported radix has a positive chunk width"
    );
    // SAFETY: validated radix parameters supply a positive `max_digits`.
    let divisor = unsafe { NonZeroUsize::new_unchecked(max_digits) };
    let chunk_count = bytes.len().div_ceil(divisor.get());
    if !recursive {
        // SAFETY: nonempty `bytes` and positive `divisor` give `first_width in 1..=bytes.len()`.
        let first_width = unsafe {
            bytes
                .len()
                .unchecked_sub(1)
                .rem_euclid(divisor.get())
                .unchecked_add(1)
        };
        // SAFETY: `first_width <= bytes.len()` bounds the prefix slice.
        let first_bytes = unsafe { bytes.get_unchecked(..first_width) };
        let Some(first) = (if DECIMAL {
            Convert::parse_decimal_chunk(first_bytes)
        } else {
            parse_radix_chunk(first_bytes, radix)
        }) else {
            return false;
        };
        if chunk_count == 1 {
            out.set_limb(first);
            return true;
        }
        let mut stack_limbs = [0_usize; PARSE_STACK_LIMBS];
        let small = chunk_count <= PARSE_STACK_LIMBS;
        let dst = if small {
            stack_limbs.as_mut_ptr()
        } else {
            out.prepare_write(chunk_count).as_mut_ptr().cast::<Limb>()
        };
        // SAFETY: either exclusive destination reserves at least two aligned limbs.
        unsafe {
            dst.write(first);
        }
        let mut len = usize::from(first != 0);
        // SAFETY: `first_width <= bytes.len()`; the remainder consists of exact chunks.
        for chunk in unsafe { bytes.get_unchecked(first_width..) }.chunks_exact(divisor.get()) {
            let Some(add) = (if DECIMAL {
                Convert::parse_decimal_chunk(chunk)
            } else {
                parse_radix_chunk(chunk, radix)
            }) else {
                return false;
            };
            // SAFETY: `j` chunks occupy `<= j` limbs, leaving a writable guard at `len < chunk_count`.
            len = unsafe { Convert::mul_small_add(dst, len, max_power, add) };
        }
        if small {
            // SAFETY: `len <= chunk_count <= PARSE_STACK_LIMBS` bounds the normalized prefix.
            out.copy_from_limbs(unsafe { stack_limbs.get_unchecked(..len) });
        } else {
            // SAFETY: `0..len` was initialized and normalized inside the reserved span.
            unsafe {
                out.commit_len(len);
            }
        }
        return true;
    }

    let mut chunks = ScratchBuffer::acquire(chunk_count);
    let dst = chunks
        .prepare_write(chunk_count)
        .as_mut_ptr()
        .cast::<Limb>();
    for (index, group) in bytes.rchunks(divisor.get()).enumerate() {
        let Some(chunk) = (if DECIMAL {
            Convert::parse_decimal_chunk(group)
        } else {
            parse_radix_chunk(group, radix)
        }) else {
            return false;
        };
        // SAFETY: `rchunks` yields `chunk_count` groups; each slot is initialized once.
        unsafe {
            dst.add(index).write(chunk);
        }
    }
    // SAFETY: all `chunk_count` slots were initialized above.
    unsafe {
        chunks.commit_len(chunk_count);
    }
    Convert::reconstruct_chunks_into::<D>(&chunks, max_power, leaf_chunks, out);
    true
}

/// Packs power-of-two radix digits (`2, 4, 8, 16, 32`) directly into `out`.
#[expect(
    clippy::as_conversions,
    reason = "Digits are below 32 and digit widths are at most 5, fitting 16-, 32-, and 64-bit limbs"
)]
fn parse_power_of_two_into(bytes: &[u8], radix: u32, out: &mut impl LimbSink) -> RadixParseStatus {
    let digit_bits = radix.trailing_zeros() as usize;
    // SAFETY: caller stripped leading `'0'`s and returned early on empty input.
    let Some(first) = digit_from_ascii_byte(unsafe { *bytes.first().unwrap_unchecked() }, radix)
    else {
        return RadixParseStatus::InvalidDigit;
    };
    // SAFETY: `leading_zeros() <= 32`; `top_bits` is in `1..=5` for nonzero first digit.
    let top_bits = unsafe { u32::BITS.unchecked_sub(first.leading_zeros()) } as usize;
    // SAFETY: nonempty `bytes` proves `bytes.len() >= 1`.
    let lower_digits = unsafe { bytes.len().unchecked_sub(1) };
    let Some(bits) = lower_digits
        .checked_mul(digit_bits)
        .and_then(|lower| lower.checked_add(top_bits))
    else {
        return RadixParseStatus::BitWidthOverflow;
    };
    let num_limbs = bits.div_ceil(LIMB_BITS);
    let dst = out.prepare_write(num_limbs).as_mut_ptr().cast::<Limb>();
    if radix == 16 {
        let full_limbs = bytes.len().wrapping_div(HEX_DIGITS_PER_LIMB);
        let head_len = bytes.len().wrapping_rem(HEX_DIGITS_PER_LIMB);
        // SAFETY: `head_len <= bytes.len()`; the suffix splits into `full_limbs` exact hex limbs.
        let tail = unsafe { bytes.get_unchecked(head_len..) };
        for (limb_index, chunk) in tail.rchunks_exact(HEX_DIGITS_PER_LIMB).enumerate() {
            let Some(limb) = parse_full_hex_limb(chunk) else {
                return RadixParseStatus::InvalidDigit;
            };
            // SAFETY: `limb_index < full_limbs <= num_limbs` bounds the reserved output slot.
            unsafe {
                dst.add(limb_index).write(limb);
            }
        }
        if head_len != 0 {
            let mut limb: Limb = 0;
            let mut invalid: u8 = 0;
            // SAFETY: `head_len < HEX_DIGITS_PER_LIMB` bounds the leading partial limb.
            for &byte in unsafe { bytes.get_unchecked(..head_len) } {
                // SAFETY: every `u8` indexes the 256-entry LUT.
                let digit = unsafe { *ASCII_DIGIT_LUT.get_unchecked(usize::from(byte)) };
                invalid |= digit;
                limb = (limb << 4) | Limb::from(digit);
            }
            if invalid >= 16 {
                return RadixParseStatus::InvalidDigit;
            }
            // SAFETY: `head_len != 0` implies `num_limbs == full_limbs + 1`.
            unsafe {
                dst.add(full_limbs).write(limb);
            }
        }
        // SAFETY: all `num_limbs` slots were initialized; nonzero first digit ensures top limb != 0.
        unsafe {
            out.commit_len(num_limbs);
        }
        return RadixParseStatus::Parsed;
    }
    let mut window: Limb = 0;
    let mut held = 0_usize;
    let mut index = 0_usize;
    for &byte in bytes.iter().rev() {
        let Some(digit) = digit_from_ascii_byte(byte, radix) else {
            return RadixParseStatus::InvalidDigit;
        };
        let digit_limb = digit as Limb;
        window |= digit_limb << held;
        // SAFETY: `held < LIMB_BITS <= 64` and `digit_bits <= 5`, so `held + digit_bits <= 68`.
        held = unsafe { held.unchecked_add(digit_bits) };
        if held >= LIMB_BITS {
            // SAFETY: complete windows satisfy `index < num_limbs`.
            unsafe {
                dst.add(index).write(window);
                index = index.unchecked_add(1);
                held = held.unchecked_sub(LIMB_BITS);
                window = digit_limb >> digit_bits.unchecked_sub(held);
            }
        }
    }
    if index < num_limbs {
        // SAFETY: at most one partial top limb remains within `0..num_limbs`.
        unsafe {
            dst.add(index).write(window);
        }
    }
    // SAFETY: all `num_limbs` slots were initialized; nonzero first digit ensures top limb != 0.
    unsafe {
        out.commit_len(num_limbs);
    }
    RadixParseStatus::Parsed
}

/// Validates and accumulates at most `max_digits` ASCII bytes in one native limb.
#[inline]
fn parse_radix_chunk(bytes: &[u8], radix: u32) -> Option<Limb> {
    // SAFETY: validated `radix <= 36` fits every supported limb width.
    let base = unsafe { Limb::try_from(radix).unwrap_unchecked() };
    let mut value: Limb = 0;
    for &byte in bytes {
        let digit = digit_from_ascii_byte(byte, radix)?;
        // SAFETY: `digit < radix <= 36`; chunk has at most `max_digits` bytes,
        // so every prefix stays below `radix^max_digits <= Limb::MAX`.
        value = unsafe {
            value
                .unchecked_mul(base)
                .unchecked_add(Limb::try_from(digit).unwrap_unchecked())
        };
    }
    Some(value)
}

/// Parses exactly `HEX_DIGITS_PER_LIMB` ASCII hex bytes (`16 / 8 / 4`) into one `Limb`
/// using zero-spill SWAR validation on 32- and 64-bit targets.
#[inline]
#[cfg_attr(
    not(target_pointer_width = "16"),
    expect(
        clippy::as_conversions,
        reason = "u32 halves embed directly into 32- and 64-bit usize Limb"
    )
)]
fn parse_full_hex_limb(chunk: &[u8]) -> Option<Limb> {
    debug_assert_eq!(chunk.len(), HEX_DIGITS_PER_LIMB, "full hex limb width");
    #[cfg(target_pointer_width = "64")]
    {
        // SAFETY: `chunk.len() == 16` bounds the upper 8-byte unaligned load.
        let hi = unsafe { parse_hex_8_swar(chunk.as_ptr()) }?;
        // SAFETY: `chunk.len() == 16` bounds the lower 8-byte unaligned load at offset 8.
        let lo = unsafe { parse_hex_8_swar(chunk.as_ptr().add(8)) }?;
        Some(((hi as Limb) << 32) | (lo as Limb))
    }
    #[cfg(target_pointer_width = "32")]
    {
        // SAFETY: `chunk.len() == 8` bounds the 8-byte unaligned load.
        let word = unsafe { parse_hex_8_swar(chunk.as_ptr()) }?;
        Some(word as Limb)
    }
    #[cfg(target_pointer_width = "16")]
    {
        let mut limb: Limb = 0;
        let mut invalid: u8 = 0;
        for offset in 0..HEX_DIGITS_PER_LIMB {
            // SAFETY: `chunk.len() == 4`; every `u8` indexes `ASCII_DIGIT_LUT`.
            let digit = unsafe {
                *ASCII_DIGIT_LUT.get_unchecked(usize::from(*chunk.get_unchecked(offset)))
            };
            invalid |= digit;
            limb = (limb << 4) | Limb::from(digit);
        }
        (invalid < 16).then_some(limb)
    }
}

/// Validates and packs 8 big-endian ASCII hexadecimal bytes into a `u32` using SWAR.
///
/// # Safety
///
/// `ptr` must be valid for an unaligned read of 8 initialized bytes.
#[cfg(not(target_pointer_width = "16"))]
#[inline]
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Final packed 32-bit hex word occupies the exact low 32 bits of the SWAR lane"
)]
const unsafe fn parse_hex_8_swar(ptr: *const u8) -> Option<u32> {
    const H: u64 = 0x8080_8080_8080_8080;
    // SAFETY: caller provides 8 initialized bytes; `from_be` places byte 0 in bits 56..63.
    let word = u64::from_be(unsafe { read_unaligned(ptr.cast::<u64>()) });
    let high_bits = word & H;
    // Masking bit 7 isolates every lane in `0x00..=0x7f`: adding constants `<= 0x7f`
    // cannot carry across lanes, and subtracting from `(lane | 0x80)` cannot borrow across lanes.
    let ascii = word & !H;
    // Lane bit 7 is 0 iff `0x30 <= ascii <= 0x39` (`'0'..='9'`).
    let not_digit = (!((ascii | H).wrapping_sub(0x3030_3030_3030_3030))
        | ascii.wrapping_add(0x4646_4646_4646_4646))
        & H;
    // Lane bit 7 is 0 iff `0x61 <= (ascii | 0x20) <= 0x66`, which matches ONLY `'A'..='F'` and `'a'..='f'`.
    let lower = ascii | 0x2020_2020_2020_2020;
    let not_alpha = (!((lower | H).wrapping_sub(0x6161_6161_6161_6161))
        | lower.wrapping_add(0x1919_1919_1919_1919))
        & H;
    if (high_bits | (not_digit & not_alpha)) != 0 {
        return None;
    }
    // Valid `'0'..='9'` have bit 6 clear (`val = b & 0x0f`); `'A'..='F'/'a'..='f'` have bit 6 set (`val = (b & 0x0f) + 9`).
    let nibbles = (word & 0x0f0f_0f0f_0f0f_0f0f)
        .wrapping_add(((word & 0x4040_4040_4040_4040) >> 6).wrapping_mul(9));
    let pairs = ((nibbles >> 4) & 0x00f0_00f0_00f0_00f0) | (nibbles & 0x000f_000f_000f_000f);
    let quads = ((pairs >> 8) & 0x0000_ff00_0000_ff00) | (pairs & 0x0000_00ff_0000_00ff);
    Some(((quads >> 16) | quads) as u32)
}

/// Decodes one ASCII digit via the 256-byte LUT and rejects bytes outside `radix`.
#[inline]
fn digit_from_ascii_byte(byte: u8, radix: u32) -> Option<u32> {
    // SAFETY: every `u8` (`0..=255`) is in bounds of `ASCII_DIGIT_LUT`.
    let digit = u32::from(unsafe { *ASCII_DIGIT_LUT.get_unchecked(usize::from(byte)) });
    (digit < radix).then_some(digit)
}
