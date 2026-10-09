//! Recursive Barrett divide-and-conquer radix formatting.
//!
//! Reference: R. P. Brent and P. Zimmermann, *Modern Computer Arithmetic*,
//! Cambridge University Press, 2011, Section 1.7.2 (subquadratic base conversion).

#![expect(
    unsafe_code,
    reason = "Domain chains and recursion frames are indexed below proved bounds, conversions are proved in-range, and leaf bytes are ASCII"
)]

use core::{
    cmp::Ordering,
    fmt::{Error, Write},
    mem::swap,
    str::from_utf8_unchecked,
};

use alloc::{string::String, vec::Vec};

use core_anafis::Limb;

use crate::{
    add::Addition,
    div::Division,
    modular::{BarrettDomain, BarrettScratch, Modular},
    mul::MulScratch,
    scratch::{LimbSink, ScratchBuffer},
};

use super::{Convert, ConvertDispatch, RadixParameters};

/// Reusable working state for recursive radix formatting.
///
/// Caches Barrett domains per radix (`2..=36`) along with digit, multiplication,
/// Barrett, and per-depth recursion frame buffers so repeated formatting of
/// similar-sized values avoids reallocations.
#[derive(Debug)]
pub struct FormatCache {
    /// Cached domains for each radix `2..=36`; index `r - 2` stores radix `r`.
    domains: [RadixDomains; 35],
    /// Forward-order ASCII digit scratch shared by leaves.
    digit_scratch: Vec<u8>,
    /// Multiplication scratch shared by Barrett quotients and domain squaring.
    mul_scratch: MulScratch,
    /// Barrett reduction scratch shared by every divide node.
    barrett_scratch: BarrettScratch,
    /// One quotient/remainder frame per active recursion depth.
    frames: Vec<FormatFrame>,
}

/// Quotient and remainder buffers for one recursive divide node.
#[derive(Debug, Default)]
struct FormatFrame {
    quotient: ScratchBuffer,
    remainder: ScratchBuffer,
}

/// Constructed Barrett domains and the next deferred power for one radix.
#[derive(Debug)]
struct RadixDomains {
    ready: Vec<BarrettDomain>,
    next_power: ScratchBuffer,
}

impl Default for FormatCache {
    fn default() -> Self {
        Self::new()
    }
}

impl FormatCache {
    /// Creates an empty format cache without allocating.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            domains: [const {
                RadixDomains {
                    ready: Vec::new(),
                    next_power: ScratchBuffer::new(),
                }
            }; 35],
            digit_scratch: Vec::new(),
            mul_scratch: MulScratch::new(),
            barrett_scratch: BarrettScratch::new(),
            frames: Vec::new(),
        }
    }
}

impl Convert {
    /// Formats canonical `limbs` in a validated non-power-of-two `radix`
    /// (`3..=36`) via recursive Barrett divide-and-conquer, reusing `cache`.
    ///
    /// Requires `limbs`'s significant bit count to fit `usize`.
    ///
    /// # Errors
    ///
    /// Propagates any [`core::fmt::Error`] returned by `w`.
    pub fn format_recursive_writer_with_cache<D: ConvertDispatch, W: Write + ?Sized>(
        limbs: &[Limb],
        radix: u32,
        w: &mut W,
        cache: &mut FormatCache,
    ) -> Result<(), Error> {
        debug_assert!(
            (3..=36).contains(&radix) && !radix.is_power_of_two(),
            "recursive formatting requires a validated non-power-of-two radix"
        );
        if Modular::significant_bits(limbs).is_none() {
            return Err(Error);
        }
        let parameters = RadixParameters::for_limb(radix);

        #[expect(
            clippy::as_conversions,
            reason = "validated radix in 3..=36 fits Limb on every target"
        )]
        let radix_limb = radix as Limb;

        let domains = get_domains::<D>(
            &mut cache.domains,
            &mut cache.mul_scratch,
            radix,
            parameters.max_power,
            limbs,
        );
        let frames = &mut cache.frames;
        if frames.len() < domains.len() {
            frames.resize_with(domains.len(), FormatFrame::default);
        }

        format_recursive_into::<D, W>(
            limbs,
            domains,
            radix_limb,
            parameters,
            None,
            w,
            &mut cache.digit_scratch,
            &mut cache.mul_scratch,
            &mut cache.barrett_scratch,
            frames,
        )
    }

    /// Formats canonical `limbs` into a `String` using the recursive Barrett
    /// path and `cache` (regardless of limb width).
    ///
    /// Returns `None` if `radix` is not a non-power-of-two radix in `3..=36` or
    /// if the significant bit count of `limbs` overflows `usize`.
    #[must_use]
    pub fn format_recursive_string_with_cache<D: ConvertDispatch>(
        limbs: &[Limb],
        radix: u32,
        cache: &mut FormatCache,
    ) -> Option<String> {
        if !(3..=36).contains(&radix) || radix.is_power_of_two() {
            return None;
        }
        if limbs.is_empty() {
            return Some(String::from("0"));
        }
        let significant_bits = Modular::significant_bits(limbs)?;
        let mut output = String::with_capacity(Self::estimated_digits(significant_bits, radix));
        // SAFETY: `significant_bits` fits `usize` and `String`'s `Write` impl is infallible.
        unsafe {
            Self::format_recursive_writer_with_cache::<D, String>(limbs, radix, &mut output, cache)
                .unwrap_unchecked();
        }
        Some(output)
    }
}

/// Extends or reuses the Barrett domain chain for `radix` up to `limbs`.
fn get_domains<'domains, D: ConvertDispatch>(
    domains: &'domains mut [RadixDomains; 35],
    mul_scratch: &mut MulScratch,
    radix: u32,
    max_power: Limb,
    limbs: &[Limb],
) -> &'domains [BarrettDomain] {
    #[expect(clippy::as_conversions, reason = "validated radix is in 3..=36")]
    // SAFETY: `radix` is in `3..=36`, so `radix as usize - 2` lies in `1..=34`.
    let entry = unsafe { domains.get_unchecked_mut((radix as usize).unchecked_sub(2)) };
    if entry
        .ready
        .last()
        .is_none_or(|last| Addition::cmp_limbs(limbs, last.modulus()) == Ordering::Greater)
    {
        let mut squared = ScratchBuffer::new();
        if entry.next_power.is_empty() {
            if let Some(last) = entry.ready.last() {
                D::sqr_into_sink(last.modulus(), &mut entry.next_power, mul_scratch);
            } else {
                D::sqr_into_sink(&[max_power], &mut entry.next_power, mul_scratch);
            }
        }
        loop {
            match Addition::cmp_limbs(limbs, &entry.next_power) {
                Ordering::Less => break,
                Ordering::Equal => {
                    entry.ready.push(BarrettDomain::new::<D>(&entry.next_power));
                    // Equality needs this divisor, not its square; a larger future
                    // input squares the cached last modulus on demand.
                    entry.next_power.clear();
                    break;
                }
                Ordering::Greater => {
                    entry.ready.push(BarrettDomain::new::<D>(&entry.next_power));
                    D::sqr_into_sink(&entry.next_power, &mut squared, mul_scratch);
                    swap(&mut entry.next_power, &mut squared);
                }
            }
        }
    }
    let active_domains = entry.ready.partition_point(|domain| {
        Addition::cmp_limbs(domain.modulus(), limbs) != Ordering::Greater
    });
    // SAFETY: `partition_point` returns an index in `0..=entry.ready.len()`.
    unsafe { entry.ready.get_unchecked(..active_domains) }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Recursive formatting threads radix parameters, padding, writer, frames, and reusable scratches across divide nodes"
)]
fn format_recursive_into<D: ConvertDispatch, W: Write + ?Sized>(
    limbs: &[Limb],
    domains: &[BarrettDomain],
    radix: Limb,
    parameters: RadixParameters,
    pad_to: Option<usize>,
    w: &mut W,
    scratch: &mut Vec<u8>,
    mul_scratch: &mut MulScratch,
    barrett_scratch: &mut BarrettScratch,
    frames: &mut [FormatFrame],
) -> Result<(), Error> {
    if domains.is_empty() {
        return format_native_blocks(limbs, radix, parameters, pad_to, w, scratch);
    }

    // SAFETY: empty `domains` returned above, proving `domains.len() >= 1`.
    let (domain, lower_domains) = unsafe { domains.split_last().unwrap_unchecked() };
    let index = lower_domains.len();
    // SAFETY: active exponent `max_digits * 2^(index + 1)` is below the validated
    // significant bit count, so `index + 1 < usize::BITS <= 64` fits `u32`.
    let shift = unsafe { u32::try_from(index.unchecked_add(1)).unwrap_unchecked() };
    // SAFETY: `radix^(max_digits * 2^(index + 1)) <= root`, so the exponent fits `usize`.
    let block_digits = unsafe { parameters.max_digits.unchecked_shl(shift) };

    if Addition::cmp_limbs(limbs, domain.modulus()) == Ordering::Less {
        return format_recursive_into::<D, W>(
            limbs,
            lower_domains,
            radix,
            parameters,
            pad_to,
            w,
            scratch,
            mul_scratch,
            barrett_scratch,
            frames,
        );
    }

    let quotient_pad = pad_to.map(|pad| {
        debug_assert!(
            pad >= block_digits,
            "inherited padding covers the divided block"
        );
        // SAFETY: the inherited radix block contains this division's modulus.
        unsafe { pad.unchecked_sub(block_digits) }
    });

    // SAFETY: top-level entry sized `frames.len() >= domains.len()`, and each
    // divide node consumes one frame while descending into `lower_domains`.
    let (frame, rest) = unsafe { frames.split_first_mut().unwrap_unchecked() };
    debug_assert!(
        limbs.len() <= domain.limb_len().saturating_mul(2),
        "active radix domain bounds its input below B^(2k)"
    );
    // SAFETY: `limbs >= domain.modulus()` was established above and `limbs < domain^2 < B^(2k)`.
    unsafe {
        domain.div_rem_bounded_unchecked::<D>(
            limbs,
            &mut frame.quotient,
            &mut frame.remainder,
            mul_scratch,
            barrett_scratch,
        );
    }
    debug_assert!(
        Addition::cmp_limbs(&frame.quotient, domain.modulus()) == Ordering::Less
            && Addition::cmp_limbs(&frame.remainder, domain.modulus()) == Ordering::Less,
        "both children are below the divided radix power"
    );
    format_recursive_into::<D, W>(
        &frame.quotient,
        lower_domains,
        radix,
        parameters,
        quotient_pad,
        w,
        scratch,
        mul_scratch,
        barrett_scratch,
        rest,
    )?;
    format_recursive_into::<D, W>(
        &frame.remainder,
        lower_domains,
        radix,
        parameters,
        Some(block_digits),
        w,
        scratch,
        mul_scratch,
        barrett_scratch,
        rest,
    )
}

/// Formats a canonical slice below the square of the native radix block divisor (`B^2`).
fn format_native_blocks<W: Write + ?Sized>(
    limbs: &[Limb],
    radix: Limb,
    parameters: RadixParameters,
    pad_to: Option<usize>,
    w: &mut W,
    scratch: &mut Vec<u8>,
) -> Result<(), Error> {
    debug_assert!(
        limbs.len() <= 2,
        "a value below B^2 occupies at most two limbs"
    );
    if limbs.is_empty() {
        return write_radix_limb(0, radix, parameters, pad_to, w, scratch);
    }
    if limbs.len() == 1 {
        // SAFETY: `limbs.len() == 1` bounds index zero.
        let scalar = unsafe { *limbs.get_unchecked(0) };
        if scalar < parameters.max_power {
            return write_radix_limb(scalar, radix, parameters, pad_to, w, scratch);
        }
    }
    // SAFETY: empty slices returned above, so index zero is initialized.
    let low = unsafe { *limbs.get_unchecked(0) };
    let high = if limbs.len() == 2 {
        // SAFETY: `limbs.len() == 2` bounds index one.
        unsafe { *limbs.get_unchecked(1) }
    } else {
        0
    };
    let shift = parameters.max_power.leading_zeros();
    // SAFETY: native radix power is nonzero (`shift < W`).
    let divisor = unsafe { parameters.max_power.unchecked_shl(shift) };
    // SAFETY: validated `radix` in `3..=36` indexes the 37-entry table.
    let reciprocal = unsafe { *RadixParameters::CHUNK_RECIPROCALS.get_unchecked(radix) };
    let (quotient, normalized_remainder) = if shift == 0 {
        Division::divrem_2by1_reciprocal(high, low, divisor, reciprocal)
    } else {
        // SAFETY: `0 < shift < W` bounds both shifts; `high < B` bounds `high << shift`.
        let (normalized_high, normalized_low) = unsafe {
            let complement = Limb::BITS.unchecked_sub(shift);
            (
                high.unchecked_shl(shift) | (low >> complement),
                low.unchecked_shl(shift),
            )
        };
        Division::divrem_2by1_reciprocal(normalized_high, normalized_low, divisor, reciprocal)
    };
    let remainder = normalized_remainder >> shift;
    debug_assert!(
        quotient < parameters.max_power && remainder < parameters.max_power,
        "division below B^2 produces two native radix blocks"
    );
    let quotient_pad = pad_to.map(|pad| {
        debug_assert!(
            pad > parameters.max_digits,
            "inherited block covers a nonzero quotient"
        );
        // SAFETY: inherited padding contains both native radix blocks.
        unsafe { pad.unchecked_sub(parameters.max_digits) }
    });
    write_radix_limb(quotient, radix, parameters, quotient_pad, w, scratch)?;
    write_radix_limb(
        remainder,
        radix,
        parameters,
        Some(parameters.max_digits),
        w,
        scratch,
    )
}

/// Writes one native radix block with its inherited leading zero padding.
fn write_radix_limb<W: Write + ?Sized>(
    scalar: Limb,
    radix: Limb,
    parameters: RadixParameters,
    pad_to: Option<usize>,
    w: &mut W,
    scratch: &mut Vec<u8>,
) -> Result<(), Error> {
    scratch.clear();
    if let Some(pad) = pad_to {
        debug_assert!(
            parameters.max_digits <= pad,
            "radix block padding covers its native digit width"
        );
        // SAFETY: inherited padding contains at least one complete native block.
        let zeros = unsafe { pad.unchecked_sub(parameters.max_digits) };
        if zeros != 0 {
            scratch.reserve(pad);
            scratch.resize(zeros, b'0');
        }
    }
    Convert::write_radix_chunk::<false>(scalar, radix, parameters, pad_to.is_some(), scratch);
    // SAFETY: digit extraction and zero padding write only ASCII bytes.
    w.write_str(unsafe { from_utf8_unchecked(scratch) })
}
