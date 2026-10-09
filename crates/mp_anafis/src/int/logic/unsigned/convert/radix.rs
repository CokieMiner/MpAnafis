//! Radix formatting and parsing wrappers on [`InternalMpUint`].
//!
//! All base-2..=36 formatting and parsing kernels delegate to
//! `mp_anafis_kernels::Convert` via [`MpDispatch`].

use core::fmt::{Display, Error, Formatter};

use alloc::string::String;

use mp_anafis_kernels::{Convert, RadixParseStatus};

use super::{InternalMpUint, MpDispatch};

/// Cause of a core radix-parsing failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RadixParseError {
    /// Input string was empty.
    Empty,
    /// Input contained an invalid digit for the radix.
    InvalidDigit,
    /// Radix was outside `2..=36`.
    InvalidRadix,
    /// Unsigned parsing received a negative sign.
    Negative,
    /// Parsed bit width overflowed `usize`.
    TooLarge,
}

impl Display for InternalMpUint {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> Result<(), Error> {
        if formatter.width().is_some() || formatter.precision().is_some() || formatter.sign_plus() {
            let string = self.to_string_radix(10);
            formatter.pad_integral(true, "", &string)
        } else {
            Convert::format_radix_writer::<MpDispatch, _>(self.limbs(), 10, formatter)
        }
    }
}

impl InternalMpUint {
    /// Formats the integer as a lowercase ASCII string in `radix` (`2..=36`).
    ///
    /// # Panics
    ///
    /// Panics if `radix` is outside `2..=36` or if the bit width overflows `usize`.
    #[must_use]
    #[track_caller]
    pub fn to_string_radix(&self, radix: u32) -> String {
        assert!((2..=36).contains(&radix), "radix must be in 2..=36");
        Convert::format_radix_string::<MpDispatch>(self.limbs(), radix)
            .expect("bit length overflows usize")
    }

    /// Parses unsigned ASCII digits in `radix` (`2..=36`), accepting either letter case.
    ///
    /// # Errors
    ///
    /// Rejects radices outside `2..=36`, empty input, negative signs, invalid
    /// digits, and values whose bit width overflows `usize`.
    pub fn from_str_radix(s: &str, radix: u32) -> Result<Self, RadixParseError> {
        if !(2..=36).contains(&radix) {
            return Err(RadixParseError::InvalidRadix);
        }
        if s.is_empty() {
            return Err(RadixParseError::Empty);
        }
        if s.starts_with('-') {
            return Err(RadixParseError::Negative);
        }
        let significant = s.trim_start_matches('0');
        let mut out = Self::zero();
        match Convert::parse_radix_into::<MpDispatch>(significant.as_bytes(), radix, &mut out) {
            RadixParseStatus::Parsed => Ok(out),
            RadixParseStatus::BitWidthOverflow => Err(RadixParseError::TooLarge),
            RadixParseStatus::InvalidDigit | _ => Err(RadixParseError::InvalidDigit),
        }
    }
}
