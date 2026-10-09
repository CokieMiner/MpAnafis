//! Native radix block extraction and ASCII digit writes.

#![expect(
    unsafe_code,
    reason = "Native radix powers bound fractional products and digit pairs; initialized spans remain within reserved output or stack storage"
)]

use core::{
    mem::MaybeUninit, ptr::copy_nonoverlapping, slice::from_raw_parts, str::from_utf8_unchecked,
};

use alloc::vec::Vec;

use core_anafis::{DoubleLimb, LIMB_BITS, Limb};

use crate::{div::Division, modular::Modular};

use super::{Convert, RadixParameters};

/// ASCII encodings of the integers in `0..100`.
const DECIMAL_DIGIT_PAIRS: [[u8; 2]; 100] = [
    *b"00", *b"01", *b"02", *b"03", *b"04", *b"05", *b"06", *b"07", *b"08", *b"09", *b"10", *b"11",
    *b"12", *b"13", *b"14", *b"15", *b"16", *b"17", *b"18", *b"19", *b"20", *b"21", *b"22", *b"23",
    *b"24", *b"25", *b"26", *b"27", *b"28", *b"29", *b"30", *b"31", *b"32", *b"33", *b"34", *b"35",
    *b"36", *b"37", *b"38", *b"39", *b"40", *b"41", *b"42", *b"43", *b"44", *b"45", *b"46", *b"47",
    *b"48", *b"49", *b"50", *b"51", *b"52", *b"53", *b"54", *b"55", *b"56", *b"57", *b"58", *b"59",
    *b"60", *b"61", *b"62", *b"63", *b"64", *b"65", *b"66", *b"67", *b"68", *b"69", *b"70", *b"71",
    *b"72", *b"73", *b"74", *b"75", *b"76", *b"77", *b"78", *b"79", *b"80", *b"81", *b"82", *b"83",
    *b"84", *b"85", *b"86", *b"87", *b"88", *b"89", *b"90", *b"91", *b"92", *b"93", *b"94", *b"95",
    *b"96", *b"97", *b"98", *b"99",
];

impl Convert {
    /// Stack byte buffer capacity sufficient for any inline-width (`<= 4` limbs)
    /// decimal integer on 16-, 32-, and 64-bit targets (`ceil(256 * log10(2)) = 78 <= 80`).
    pub const SMALL_DECIMAL_BUF_LEN: usize = 80;

    /// Formats a nonempty canonical slice of at most `Modular::INLINE_LIMBS` (`4`)
    /// limbs into `buffer` in base 10 with zero heap allocation and zero reversal.
    #[must_use]
    pub fn format_small_decimal_into_buf<'buf>(
        limbs: &[Limb],
        buffer: &'buf mut [MaybeUninit<u8>; Self::SMALL_DECIMAL_BUF_LEN],
    ) -> &'buf str {
        debug_assert!(
            !limbs.is_empty() && limbs.len() <= Modular::INLINE_LIMBS,
            "small decimal stack path handles 1..=4 limbs"
        );
        let ptr = buffer.as_mut_ptr().cast::<u8>();
        let mut pos = Self::SMALL_DECIMAL_BUF_LEN;
        if limbs.len() == 1 {
            // SAFETY: caller guarantees nonempty `limbs`.
            let single = unsafe { *limbs.get_unchecked(0) };
            if single < Self::DECIMAL_CHUNK_DIVISOR {
                // SAFETY: `pos == 80 >= DECIMAL_CHUNK_DIGITS` bounds backward writes.
                pos = unsafe { write_trimmed_decimal_chunk_backward(single, ptr, pos) };
                // SAFETY: `pos..80` was initialized with ASCII digits.
                return unsafe {
                    from_utf8_unchecked(from_raw_parts(
                        ptr.add(pos),
                        Self::SMALL_DECIMAL_BUF_LEN.unchecked_sub(pos),
                    ))
                };
            }
        }
        let mut working = [0_usize; Modular::INLINE_LIMBS];
        let mut active = limbs.len();
        // SAFETY: `active <= INLINE_LIMBS` bounds the stack copy.
        unsafe {
            copy_nonoverlapping(limbs.as_ptr(), working.as_mut_ptr(), active);
        }
        loop {
            // SAFETY: `active <= INLINE_LIMBS` tracks the normalized prefix.
            let (next_len, chunk) =
                Self::div_rem_decimal_chunk_slice(unsafe { working.get_unchecked_mut(..active) });
            if next_len == 0 {
                // SAFETY: a 4-limb value has at most 78 decimal digits (<= 80), leaving
                // enough room before `pos` for the significant digits of the top chunk.
                pos = unsafe { write_trimmed_decimal_chunk_backward(chunk, ptr, pos) };
                break;
            }
            // SAFETY: non-final full chunks fit inside the 78-digit bound (`<= 80`).
            unsafe {
                pos = pos.unchecked_sub(Self::DECIMAL_CHUNK_DIGITS);
                write_full_decimal_chunk::<false>(chunk, ptr.add(pos));
            }
            active = next_len;
        }
        // SAFETY: `pos..80` was initialized exclusively with ASCII decimal digits.
        unsafe {
            from_utf8_unchecked(from_raw_parts(
                ptr.add(pos),
                Self::SMALL_DECIMAL_BUF_LEN.unchecked_sub(pos),
            ))
        }
    }

    /// Appends decimal blocks from nonzero working `limbs` in
    /// least-significant-digit-first order.
    ///
    /// Destroys `limbs` in place; only the final, most-significant block omits
    /// leading zero padding.
    pub fn write_decimal_chunks(limbs: &mut [Limb], output: &mut Vec<u8>) {
        let mut active = limbs.len();
        debug_assert!(active != 0, "only nonzero decimal values are chunked");
        loop {
            // SAFETY: `active <= limbs.len()` tracks the normalized working prefix.
            let (next_len, chunk) =
                Self::div_rem_decimal_chunk_slice(unsafe { limbs.get_unchecked_mut(..active) });
            if next_len == 0 {
                push_decimal_chunk::<true>(chunk, false, output);
                break;
            }
            push_decimal_chunk::<true>(chunk, true, output);
            active = next_len;
        }
    }

    /// Appends one native radix block in the selected digit order.
    ///
    /// `REVERSED` selects least-significant-digit-first output. Requires
    /// `chunk < parameters.max_power` for a validated radix in `3..=36`.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "DoubleLimb embeds Limb; fractional products retain their low limb modulo 2^LIMB_BITS and their high digit is below radix <= 36"
    )]
    pub fn write_radix_chunk<const REVERSED: bool>(
        chunk: Limb,
        radix: Limb,
        parameters: RadixParameters,
        full_width: bool,
        output: &mut Vec<u8>,
    ) {
        debug_assert!(
            (3..=36).contains(&radix),
            "radix blocks use a validated radix"
        );
        debug_assert!(
            chunk < parameters.max_power,
            "a radix block fits its divisor"
        );
        if radix == 10 {
            push_decimal_chunk::<REVERSED>(chunk, full_width, output);
            return;
        }

        // For `B = radix^m < 2^W`, `f = floor(chunk * 2^W / B) + 1` satisfies
        // `chunk < f * B / 2^W < chunk + 1`. Successive high limbs of `f * radix`
        // recover the exact `m` base-radix digits of `chunk`.
        let shift = parameters.max_power.leading_zeros();
        // SAFETY: `0 <= chunk < B` and `B > 0` give `shift < W` and `chunk << shift < B << shift < 2^W`.
        let (high, divisor) = unsafe {
            (
                chunk.unchecked_shl(shift),
                parameters.max_power.unchecked_shl(shift),
            )
        };
        // SAFETY: validated `radix` in `3..=36` indexes the 37-entry table.
        let reciprocal = unsafe { *RadixParameters::CHUNK_RECIPROCALS.get_unchecked(radix) };
        let (initial_fraction, _) = Division::divrem_2by1_reciprocal(high, 0, divisor, reciprocal);
        // SAFETY: `B < 2^W` gives `floor((B - 1) * 2^W / B) < 2^W - 1`.
        let mut fraction = unsafe { initial_fraction.unchecked_add(1) };
        let mut buffer = [MaybeUninit::<u8>::uninit(); LIMB_BITS];
        let digits = parameters.max_digits;
        debug_assert!(
            (1..LIMB_BITS).contains(&digits),
            "a native block has fewer than W digits"
        );
        for index in 0..digits {
            // SAFETY: `fraction < 2^W` and `radix <= 36` keep the product within `DoubleLimb`.
            let product = unsafe { (fraction as DoubleLimb).unchecked_mul(radix as DoubleLimb) };
            let digit = (product >> LIMB_BITS) as u8;
            fraction = product as Limb;
            // SAFETY: `index < digits < LIMB_BITS` bounds both orders; each slot
            // in `0..digits` receives one initialized ASCII byte.
            unsafe {
                let position = if REVERSED {
                    digits.unchecked_sub(1).unchecked_sub(index)
                } else {
                    index
                };
                buffer
                    .as_mut_ptr()
                    .add(position)
                    .write(MaybeUninit::new(Self::byte_from_digit(digit)));
            }
        }
        let mut start = 0_usize;
        let mut width = digits;
        if !full_width {
            while width > 1 {
                // SAFETY: `1 < width <= digits` bounds the initialized byte.
                let high_digit = unsafe {
                    let position = if REVERSED {
                        width.unchecked_sub(1)
                    } else {
                        start
                    };
                    buffer.get_unchecked(position).assume_init()
                };
                if high_digit != b'0' {
                    break;
                }
                // SAFETY: `width > 1` bounds the decrement; `start + width == digits` in forward order.
                unsafe {
                    width = width.unchecked_sub(1);
                    if !REVERSED {
                        start = start.unchecked_add(1);
                    }
                }
            }
        }
        // SAFETY: `0..digits` is fully initialized and `start + width <= digits`.
        output.extend_from_slice(unsafe {
            from_raw_parts(buffer.as_ptr().cast::<u8>().add(start), width)
        });
    }
}

/// Appends a decimal block, retaining its fixed width or only significant digits.
#[inline]
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Remainders modulo 100 index the digit-pair table; remaining single digits are below 10 and fit u8"
)]
fn push_decimal_chunk<const REVERSED: bool>(
    mut chunk: Limb,
    full_width: bool,
    output: &mut Vec<u8>,
) {
    let digits = Convert::DECIMAL_CHUNK_DIGITS;
    if full_width {
        let start = output.len();
        output.reserve(digits);
        // SAFETY: `reserve` provides `digits` writable bytes; `write_full_decimal_chunk`
        // initializes all `digits` bytes before `set_len`.
        unsafe {
            write_full_decimal_chunk::<REVERSED>(chunk, output.as_mut_ptr().add(start));
            output.set_len(start.unchecked_add(digits));
        }
    } else if REVERSED {
        while chunk >= 100 {
            let quotient = chunk.wrapping_div(100);
            let remainder = chunk.wrapping_rem(100);
            // SAFETY: `remainder < 100`.
            let pair = unsafe { *DECIMAL_DIGIT_PAIRS.get_unchecked(remainder) };
            output.push(pair[1]);
            output.push(pair[0]);
            chunk = quotient;
        }
        if chunk >= 10 {
            // SAFETY: loop exited with `chunk < 100`.
            let pair = unsafe { *DECIMAL_DIGIT_PAIRS.get_unchecked(chunk) };
            output.push(pair[1]);
            output.push(pair[0]);
        } else {
            // SAFETY: `chunk < 10`.
            output.push(unsafe { b'0'.unchecked_add(chunk as u8) });
        }
    } else {
        let mut buffer = [MaybeUninit::<u8>::uninit(); Convert::DECIMAL_CHUNK_DIGITS];
        let ptr = buffer.as_mut_ptr().cast::<u8>();
        // SAFETY: `buffer` holds `digits` writable bytes, sufficient for any chunk `< 10^digits`.
        let start = unsafe { write_trimmed_decimal_chunk_backward(chunk, ptr, digits) };
        // SAFETY: `start..digits` is fully initialized with ASCII digits.
        output.extend_from_slice(unsafe {
            from_raw_parts(ptr.add(start), digits.unchecked_sub(start))
        });
    }
}

/// Writes the significant decimal digits of `chunk < 10^DECIMAL_CHUNK_DIGITS`
/// backward ending at `end`, returning the new start offset.
///
/// # Safety
///
/// `base[0..end]` must cover at least as many writable bytes as the decimal
/// length of `chunk` (at most `Convert::DECIMAL_CHUNK_DIGITS`).
#[inline]
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Single digits below 10 fit u8 on every pointer width"
)]
unsafe fn write_trimmed_decimal_chunk_backward(
    mut chunk: Limb,
    base: *mut u8,
    mut end: usize,
) -> usize {
    while chunk >= 100 {
        let quotient = chunk.wrapping_div(100);
        let remainder = chunk.wrapping_rem(100);
        // SAFETY: `remainder < 100` indexes the pair table; caller budgets `>= 2` bytes before `end`.
        unsafe {
            let pair = *DECIMAL_DIGIT_PAIRS.get_unchecked(remainder);
            end = end.unchecked_sub(2);
            base.add(end).cast::<[u8; 2]>().write(pair);
        }
        chunk = quotient;
    }
    if chunk >= 10 {
        // SAFETY: `chunk < 100`; caller budgets 2 bytes before `end`.
        unsafe {
            let pair = *DECIMAL_DIGIT_PAIRS.get_unchecked(chunk);
            end = end.unchecked_sub(2);
            base.add(end).cast::<[u8; 2]>().write(pair);
        }
    } else {
        // SAFETY: `chunk < 10`; caller budgets 1 byte before `end`.
        unsafe {
            end = end.unchecked_sub(1);
            base.add(end).write(b'0'.unchecked_add(chunk as u8));
        }
    }
    end
}

/// Writes all `Convert::DECIMAL_CHUNK_DIGITS` ASCII digits of `chunk` using
/// parallel `u32`-split pair lookups (`3 + 8 + 8` on 64-bit, `1 + 8` on 32-bit,
/// `2 + 2` on 16-bit).
///
/// # Safety
///
/// `chunk < Convert::DECIMAL_CHUNK_DIVISOR` and `dst` must cover
/// `Convert::DECIMAL_CHUNK_DIGITS` writable bytes.
#[inline]
#[cfg_attr(
    not(target_pointer_width = "16"),
    expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Sub-10^8 splits fit u32 and sub-10 digits fit u8 by range invariants"
    )
)]
unsafe fn write_full_decimal_chunk<const REVERSED: bool>(chunk: Limb, dst: *mut u8) {
    #[cfg(target_pointer_width = "64")]
    {
        // Split `0..10^19` into three independent `u32` blocks: `hi` (3 digits),
        // `mid` (8 digits), and `lo` (8 digits).
        let hi = chunk.wrapping_div(10_000_000_000_000_000) as u32;
        let rem = chunk.wrapping_rem(10_000_000_000_000_000);
        let mid = rem.wrapping_div(100_000_000) as u32;
        let lo = rem.wrapping_rem(100_000_000) as u32;

        // SAFETY: `hi < 1000` bounds `hi / 100 < 10` and `hi % 100 < 100`;
        // `dst` covers 19 writable bytes.
        unsafe {
            let top_digit = b'0'.unchecked_add(hi.wrapping_div(100) as u8);
            let top_pair = *DECIMAL_DIGIT_PAIRS.get_unchecked(hi.wrapping_rem(100) as usize);
            if REVERSED {
                write_eight_decimal_digits::<true>(lo, dst);
                write_eight_decimal_digits::<true>(mid, dst.add(8));
                dst.add(16)
                    .cast::<[u8; 2]>()
                    .write([top_pair[1], top_pair[0]]);
                dst.add(18).write(top_digit);
            } else {
                dst.write(top_digit);
                dst.add(1).cast::<[u8; 2]>().write(top_pair);
                write_eight_decimal_digits::<false>(mid, dst.add(3));
                write_eight_decimal_digits::<false>(lo, dst.add(11));
            }
        }
    }
    #[cfg(target_pointer_width = "32")]
    {
        // Split `0..10^9` into 1 leading digit and one 8-digit `u32` block.
        let top_digit = chunk.wrapping_div(100_000_000) as u8;
        let lo = chunk.wrapping_rem(100_000_000) as u32;
        // SAFETY: `top_digit < 10` and `dst` covers 9 writable bytes.
        unsafe {
            let ascii = b'0'.unchecked_add(top_digit);
            if REVERSED {
                write_eight_decimal_digits::<true>(lo, dst);
                dst.add(8).write(ascii);
            } else {
                dst.write(ascii);
                write_eight_decimal_digits::<false>(lo, dst.add(1));
            }
        }
    }
    #[cfg(target_pointer_width = "16")]
    {
        let p0 = chunk.wrapping_div(100);
        let p1 = chunk.wrapping_rem(100);
        // SAFETY: `chunk < 10^4` bounds `p0, p1 < 100`; `dst` covers 4 writable bytes.
        unsafe {
            let b0 = *DECIMAL_DIGIT_PAIRS.get_unchecked(p0);
            let b1 = *DECIMAL_DIGIT_PAIRS.get_unchecked(p1);
            if REVERSED {
                dst.cast::<[u8; 2]>().write([b1[1], b1[0]]);
                dst.add(2).cast::<[u8; 2]>().write([b0[1], b0[0]]);
            } else {
                dst.cast::<[u8; 2]>().write(b0);
                dst.add(2).cast::<[u8; 2]>().write(b1);
            }
        }
    }
}

/// Writes eight fixed-width ASCII decimal digits for `value < 10^8` using two
/// independent `u32` four-digit splits.
///
/// # Safety
///
/// `value < 100_000_000` and `dst` must cover 8 writable bytes.
#[cfg(not(target_pointer_width = "16"))]
#[inline]
#[expect(
    clippy::as_conversions,
    reason = "Sub-100 remainders fit usize on 32- and 64-bit targets"
)]
unsafe fn write_eight_decimal_digits<const REVERSED: bool>(value: u32, dst: *mut u8) {
    let top = value.wrapping_div(10_000);
    let bot = value.wrapping_rem(10_000);
    let p0 = top.wrapping_div(100) as usize;
    let p1 = top.wrapping_rem(100) as usize;
    let p2 = bot.wrapping_div(100) as usize;
    let p3 = bot.wrapping_rem(100) as usize;
    // SAFETY: `value < 10^8` bounds `top, bot < 10_000`, so `p0..=p3 < 100`
    // index `DECIMAL_DIGIT_PAIRS`; `dst` covers 8 writable bytes.
    unsafe {
        let b0 = *DECIMAL_DIGIT_PAIRS.get_unchecked(p0);
        let b1 = *DECIMAL_DIGIT_PAIRS.get_unchecked(p1);
        let b2 = *DECIMAL_DIGIT_PAIRS.get_unchecked(p2);
        let b3 = *DECIMAL_DIGIT_PAIRS.get_unchecked(p3);
        if REVERSED {
            dst.cast::<[u8; 2]>().write([b3[1], b3[0]]);
            dst.add(2).cast::<[u8; 2]>().write([b2[1], b2[0]]);
            dst.add(4).cast::<[u8; 2]>().write([b1[1], b1[0]]);
            dst.add(6).cast::<[u8; 2]>().write([b0[1], b0[0]]);
        } else {
            dst.cast::<[u8; 2]>().write(b0);
            dst.add(2).cast::<[u8; 2]>().write(b1);
            dst.add(4).cast::<[u8; 2]>().write(b2);
            dst.add(6).cast::<[u8; 2]>().write(b3);
        }
    }
}
