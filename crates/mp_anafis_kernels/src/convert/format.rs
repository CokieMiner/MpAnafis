//! Radix string formatting entry points and power-of-two digit paths.

#![expect(
    unsafe_code,
    reason = "Validated radices bound digit/byte table lookups, row copies stay within precomputed digit counts, byte extraction stays below ceil(significant_bits / 8), and emitted bytes are ASCII"
)]

#[cfg(feature = "std")]
use core::cell::RefCell;
use core::{
    fmt::{Error, Write},
    mem::MaybeUninit,
    ptr::copy_nonoverlapping,
};
#[cfg(feature = "std")]
use std::thread_local;

use alloc::{boxed::Box, string::String, vec::Vec};

use core_anafis::{LIMB_BITS, LIMB_BYTES, Limb};

use crate::modular::Modular;

use super::{Convert, ConvertDispatch, FormatCache, RadixParameters};

#[cfg(all(feature = "std", mp_eager_thread_local))]
thread_local! {
    static FORMAT_CACHE: RefCell<Option<Box<FormatCache>>> = const { RefCell::new(None) };
}

// OS-key TLS initializes the cache cell lazily on first access.
#[cfg(all(feature = "std", not(mp_eager_thread_local)))]
thread_local! {
    static FORMAT_CACHE: RefCell<Option<Box<FormatCache>>> = RefCell::from(None);
}

impl Convert {
    /// Formats canonical `limbs` into `w` in `radix` (`2..=36`), using lowercase
    /// letters for digits above 9.
    ///
    /// Dispatches power-of-two radices to shift-and-LUT encoders, narrow
    /// non-power-of-two slices to schoolbook block division, and wider slices
    /// to recursive Barrett divide-and-conquer backed by a thread-local
    /// [`FormatCache`] (under `std`, falling back to a local cache on reentrancy
    /// or `no_std`).
    ///
    /// # Errors
    ///
    /// Returns [`core::fmt::Error`] if `radix` is outside `2..=36`, if `limbs`'s
    /// significant bit count overflows `usize`, or if `w` fails.
    pub fn format_radix_writer<D: ConvertDispatch, W: Write + ?Sized>(
        limbs: &[Limb],
        radix: u32,
        w: &mut W,
    ) -> Result<(), Error> {
        if !(2..=36).contains(&radix) {
            return Err(Error);
        }
        if limbs.is_empty() {
            return w.write_str("0");
        }
        if radix == 10 && limbs.len() <= Modular::INLINE_LIMBS {
            return format_small_decimal_writer(limbs, w);
        }
        if radix.is_power_of_two() {
            let Some(significant_bits) = Modular::significant_bits(limbs) else {
                return Err(Error);
            };
            let string = format_power_of_two(limbs, significant_bits, radix);
            return w.write_str(&string);
        }
        if limbs.len() < Self::recursive_threshold::<D>(radix) {
            let string = Self::format_schoolbook_string(limbs, radix);
            return w.write_str(&string);
        }
        if Modular::significant_bits(limbs).is_none() {
            return Err(Error);
        }
        format_recursive_with_tls::<D, W>(limbs, radix, w)
    }

    /// Formats canonical `limbs` into a newly allocated `String` in `radix`
    /// (`2..=36`), using lowercase letters for digits above 9.
    ///
    /// Returns `None` if `radix` is outside `2..=36` or if the significant bit
    /// count of `limbs` overflows `usize`.
    #[must_use]
    pub fn format_radix_string<D: ConvertDispatch>(limbs: &[Limb], radix: u32) -> Option<String> {
        if !(2..=36).contains(&radix) {
            return None;
        }
        if limbs.is_empty() {
            return Some(String::from("0"));
        }
        if radix == 10 && limbs.len() <= Modular::INLINE_LIMBS {
            let mut buffer = [MaybeUninit::<u8>::uninit(); Self::SMALL_DECIMAL_BUF_LEN];
            return Some(String::from(Self::format_small_decimal_into_buf(
                limbs,
                &mut buffer,
            )));
        }
        let significant_bits = Modular::significant_bits(limbs)?;
        if radix.is_power_of_two() {
            return Some(format_power_of_two(limbs, significant_bits, radix));
        }
        if limbs.len() < Self::recursive_threshold::<D>(radix) {
            return Some(Self::format_schoolbook_string(limbs, radix));
        }

        let mut output = String::with_capacity(Self::estimated_digits(significant_bits, radix));
        // SAFETY: `significant_bits` was validated above and `String`'s `Write` impl is infallible.
        unsafe {
            format_recursive_with_tls::<D, String>(limbs, radix, &mut output).unwrap_unchecked();
        }
        Some(output)
    }
}

/// Formats `1..=4`-limb decimal integers directly on stack into `w` with zero heap traffic.
#[inline(never)]
fn format_small_decimal_writer<W: Write + ?Sized>(limbs: &[Limb], w: &mut W) -> Result<(), Error> {
    let mut buffer = [MaybeUninit::<u8>::uninit(); Convert::SMALL_DECIMAL_BUF_LEN];
    w.write_str(Convert::format_small_decimal_into_buf(limbs, &mut buffer))
}

/// Dispatches recursive formatting through the thread-local [`FormatCache`]
/// out of line so small-integer and power-of-two paths keep minimal stack frames.
#[inline(never)]
fn format_recursive_with_tls<D: ConvertDispatch, W: Write + ?Sized>(
    limbs: &[Limb],
    radix: u32,
    w: &mut W,
) -> Result<(), Error> {
    #[cfg(feature = "std")]
    {
        FORMAT_CACHE
            .try_with(|tls_cache| {
                if let Ok(mut slot) = tls_cache.try_borrow_mut() {
                    let cache = slot.get_or_insert_with(allocate_format_cache);
                    Convert::format_recursive_writer_with_cache::<D, W>(limbs, radix, w, cache)
                } else {
                    format_recursive_fresh::<D, W>(limbs, radix, w)
                }
            })
            .unwrap_or_else(|_| format_recursive_fresh::<D, W>(limbs, radix, w))
    }
    #[cfg(not(feature = "std"))]
    {
        format_recursive_fresh::<D, W>(limbs, radix, w)
    }
}

/// Allocates a boxed [`FormatCache`] out of line on first thread use.
#[cfg(feature = "std")]
#[cold]
#[inline(never)]
fn allocate_format_cache() -> Box<FormatCache> {
    Box::new(FormatCache::new())
}

/// Formats recursively with a fresh local [`FormatCache`] (`no_std` or reentrant TLS).
#[cold]
#[inline(never)]
fn format_recursive_fresh<D: ConvertDispatch, W: Write + ?Sized>(
    limbs: &[Limb],
    radix: u32,
    w: &mut W,
) -> Result<(), Error> {
    let mut cache = Box::new(FormatCache::new());
    Convert::format_recursive_writer_with_cache::<D, W>(limbs, radix, w, &mut cache)
}

/// Formats a nonzero canonical limb slice in a validated power-of-two radix (`2, 4, 8, 16, 32`).
#[inline]
fn format_power_of_two(limbs: &[Limb], significant_bits: usize, radix: u32) -> String {
    debug_assert!(
        (2..=32).contains(&radix) && radix.is_power_of_two(),
        "supported power-of-two radix required"
    );
    debug_assert!(
        !limbs.is_empty() && significant_bits > 0,
        "nonzero input required"
    );
    match radix {
        2 => format_byte_aligned_power_of_two(
            limbs,
            significant_bits,
            1,
            &RadixParameters::BINARY_BYTE_DIGITS,
        ),
        4 => format_byte_aligned_power_of_two(
            limbs,
            significant_bits,
            2,
            &RadixParameters::BASE4_BYTE_DIGITS,
        ),
        16 => format_byte_aligned_power_of_two(
            limbs,
            significant_bits,
            4,
            &RadixParameters::HEX_BYTE_DIGITS,
        ),
        8 => format_block_power_of_two::<3, 24, 3>(
            limbs,
            significant_bits,
            &RadixParameters::BASE8_DIGITS,
        ),
        _ => {
            debug_assert_eq!(radix, 32, "the remaining power-of-two radix is 32");
            format_block_power_of_two::<5, 40, 5>(
                limbs,
                significant_bits,
                &RadixParameters::BASE32_DIGITS,
            )
        }
    }
}

/// Formats a nonzero slice in radix 2, 4, or 16 from 256-row byte lookup tables.
#[inline]
fn format_byte_aligned_power_of_two<const DIGITS_PER_BYTE: usize>(
    limbs: &[Limb],
    significant_bits: usize,
    bits_per_digit: usize,
    table: &[[u8; DIGITS_PER_BYTE]; 256],
) -> String {
    debug_assert!(
        matches!(DIGITS_PER_BYTE, 2 | 4 | 8),
        "only byte-aligned power-of-two digit widths are supported"
    );
    let digit_count = significant_bits.div_ceil(bits_per_digit);
    // SAFETY: caller guarantees nonempty canonical `limbs`.
    let (&top, lower) = unsafe { limbs.split_last().unwrap_unchecked() };
    debug_assert_ne!(top, 0, "canonical slice has nonzero top limb");
    // SAFETY: `top != 0` bounds `leading_zeros < W <= 64`, so `1 <= top_bits <= W`.
    let top_bits =
        unsafe { LIMB_BITS.unchecked_sub(usize::try_from(top.leading_zeros()).unwrap_unchecked()) };
    // SAFETY: `top_bits >= 1`; the final significant source byte is copied separately.
    let full_top_bytes = unsafe { top_bits.unchecked_sub(1) }.wrapping_div(8);
    let mut output: Vec<u8> = Vec::with_capacity(digit_count);
    let output_ptr = output.as_mut_ptr();
    let mut output_index = digit_count;
    for &limb in lower {
        for byte_index in 0..LIMB_BYTES {
            // SAFETY: `byte_index < LIMB_BYTES` bounds `8 * byte_index < W`;
            // lower limbs emit complete rows inside the precomputed digit budget.
            unsafe {
                let shift = u32::try_from(byte_index.unchecked_mul(8)).unwrap_unchecked();
                let row = table.get_unchecked(limb.unchecked_shr(shift) & 0xff);
                output_index = output_index.unchecked_sub(DIGITS_PER_BYTE);
                copy_nonoverlapping(row.as_ptr(), output_ptr.add(output_index), DIGITS_PER_BYTE);
            }
        }
    }
    for byte_index in 0..full_top_bytes {
        // SAFETY: `full_top_bytes < LIMB_BYTES` bounds the shift and leaves at
        // least the top partial row below `output_index`.
        unsafe {
            let shift = u32::try_from(byte_index.unchecked_mul(8)).unwrap_unchecked();
            let row = table.get_unchecked(top.unchecked_shr(shift) & 0xff);
            output_index = output_index.unchecked_sub(DIGITS_PER_BYTE);
            copy_nonoverlapping(row.as_ptr(), output_ptr.add(output_index), DIGITS_PER_BYTE);
        }
    }
    debug_assert!(
        (1..=DIGITS_PER_BYTE).contains(&output_index),
        "only the most-significant lookup row can be partial"
    );
    // SAFETY: copying the final row suffix initializes `0..output_index` with
    // ASCII bytes; together with the full rows, `0..digit_count` is initialized.
    unsafe {
        let shift = u32::try_from(full_top_bytes.unchecked_mul(8)).unwrap_unchecked();
        let row = table.get_unchecked(top.unchecked_shr(shift) & 0xff);
        copy_nonoverlapping(
            row.as_ptr()
                .add(DIGITS_PER_BYTE.unchecked_sub(output_index)),
            output_ptr,
            output_index,
        );
        output.set_len(digit_count);
        String::from_utf8_unchecked(output)
    }
}

/// Formats a nonzero slice using digit-aligned 8-digit blocks (radices 8 and 32).
#[inline]
fn format_block_power_of_two<
    const BITS_PER_DIGIT: usize,
    const BLOCK_BITS: usize,
    const BLOCK_BYTES: usize,
>(
    limbs: &[Limb],
    significant_bits: usize,
    digits: &[u8; 32],
) -> String {
    debug_assert!(
        matches!(
            (BITS_PER_DIGIT, BLOCK_BITS, BLOCK_BYTES),
            (3, 24, 3) | (5, 40, 5)
        ),
        "only digit widths dividing a whole-byte block are supported"
    );
    let digit_count = significant_bits.div_ceil(BITS_PER_DIGIT);
    let nbytes = significant_bits.div_ceil(8);
    let mut output: Vec<u8> = Vec::with_capacity(digit_count);
    let output_ptr = output.as_mut_ptr();
    let mut output_index = digit_count;

    // SAFETY: `significant_bits > 0` guarantees at least one block.
    let full_block_count = unsafe { significant_bits.div_ceil(BLOCK_BITS).unchecked_sub(1) };
    for block_index in 0..full_block_count {
        // SAFETY: `block_index < ceil(sig / BLOCK_BITS)` bounds byte offset `< nbytes`.
        let block_byte_offset = unsafe { BLOCK_BYTES.unchecked_mul(block_index) };
        emit_block_digits::<BITS_PER_DIGIT>(
            limbs,
            output_ptr,
            &mut output_index,
            block_byte_offset,
            BLOCK_BYTES,
            8,
            digits,
        );
    }
    // SAFETY: `full_block_count = floor((sig - 1) / BLOCK_BITS)` bounds bit and byte products.
    let (top_block_byte_offset, top_block_bits, top_block_bytes) = unsafe {
        let byte_offset = BLOCK_BYTES.unchecked_mul(full_block_count);
        (
            byte_offset,
            significant_bits.unchecked_sub(BLOCK_BITS.unchecked_mul(full_block_count)),
            nbytes.unchecked_sub(byte_offset),
        )
    };
    let top_block_digits = top_block_bits.div_ceil(BITS_PER_DIGIT);
    emit_block_digits::<BITS_PER_DIGIT>(
        limbs,
        output_ptr,
        &mut output_index,
        top_block_byte_offset,
        top_block_bytes,
        top_block_digits,
        digits,
    );

    debug_assert_eq!(
        output_index, 0,
        "every allocated digit slot is written exactly once"
    );
    // SAFETY: exactly `digit_count` ASCII bytes were written into `0..digit_count`.
    unsafe {
        output.set_len(digit_count);
        String::from_utf8_unchecked(output)
    }
}

/// Assembles at most five little-endian bytes and writes at most eight ASCII digits.
#[inline]
fn emit_block_digits<const BITS_PER_DIGIT: usize>(
    limbs: &[Limb],
    output_ptr: *mut u8,
    output_index: &mut usize,
    block_byte_offset: usize,
    block_bytes: usize,
    block_digits: usize,
    digits: &[u8; 32],
) {
    let mut v: u64 = 0;
    for byte_index in 0..block_bytes {
        // SAFETY: `block_byte_offset + byte_index < ceil(sig / 8) <= limbs.len() * LIMB_BYTES`,
        // `byte_index <= 4` bounds shift `<= 32`.
        let byte = unsafe {
            let byte_offset = block_byte_offset.unchecked_add(byte_index);
            let limb_index = byte_offset.wrapping_div(LIMB_BYTES);
            let shift_bits = u32::try_from(byte_offset.rem_euclid(LIMB_BYTES).unchecked_mul(8))
                .unwrap_unchecked();
            let limb = *limbs.get_unchecked(limb_index);
            u8::try_from(limb.wrapping_shr(shift_bits) & 0xff).unwrap_unchecked()
        };
        // SAFETY: `byte_index <= 4` bounds `byte_index * 8 <= 32`.
        v |= u64::from(byte) << unsafe { byte_index.unchecked_mul(8) };
    }

    // SAFETY: `BITS_PER_DIGIT` is 3 or 5.
    let digit_mask = unsafe { (1_u64 << BITS_PER_DIGIT).unchecked_sub(1) };
    for digit_index in 0..block_digits {
        // SAFETY: `digit_index < 8` and `BITS_PER_DIGIT <= 5` bound shift `<= 35`.
        let shift = unsafe { BITS_PER_DIGIT.unchecked_mul(digit_index) };
        let digit = (v >> shift) & digit_mask;
        // SAFETY: `digit` is masked to `<= 5` bits (`0..=31`).
        let byte = unsafe { *digits.get_unchecked(usize::try_from(digit).unwrap_unchecked()) };
        debug_assert!(
            *output_index > 0,
            "digit budget guarantees an output slot below output_index"
        );
        // SAFETY: caller budgeted exact remaining slots; writes distinct ASCII byte.
        unsafe {
            *output_index = output_index.unchecked_sub(1);
            output_ptr.add(*output_index).write(byte);
        }
    }
}
