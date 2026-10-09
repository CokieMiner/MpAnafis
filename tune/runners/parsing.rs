//! Radix parsing runners with deterministic input and a schoolbook reference.

use core::hint::black_box;

use mp_anafis_kernels::{
    Convert, ConvertDispatch, RadixParameters, RadixParseStatus, ScratchBuffer,
};

use super::{TuneDispatch, TuningResult};

/// Parsing root selected independently of the multiplication dispatcher.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ParsingAlgorithm {
    /// Accumulate the complete digit string using native-limb multiplications.
    Schoolbook,
    /// Reconstruct chunk blocks with the kernel's schoolbook-leaf cutoff.
    Recursive,
    /// Use the compiled production parsing threshold.
    Production,
}

/// Prepared valid input and a schoolbook reference, both outside timing.
#[derive(Debug)]
pub struct ParsingRunner {
    algorithm: ParsingAlgorithm,
    input: String,
    radix: u32,
    expected: ScratchBuffer,
}

impl ParsingRunner {
    /// Constructs a deterministic input containing exactly `chunks` full radix chunks.
    ///
    /// # Panics
    ///
    /// Panics if `chunks` is zero, `radix` is outside `3..=36` or is a power of two,
    /// or the input byte count exceeds the addressable string span.
    #[must_use]
    pub fn new(algorithm: ParsingAlgorithm, chunks: usize, radix: u32) -> Self {
        assert!(chunks != 0, "parsing tuner needs at least one chunk");
        assert!(
            (3..=36).contains(&radix) && !radix.is_power_of_two(),
            "parsing tuner needs a supported non-power-of-two radix"
        );
        let parameters = RadixParameters::for_limb(radix);
        let digits = chunks
            .checked_mul(parameters.max_digits)
            .expect("parsing input length fits usize");
        assert!(
            isize::try_from(digits).is_ok(),
            "parsing input is addressable"
        );
        let mut state = 42_u32;
        let bytes: Vec<u8> = (0..digits)
            .map(|index| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let digit = if index == 0 {
                    state
                        .rem_euclid(radix.checked_sub(1).expect("radix is at least three"))
                        .checked_add(1)
                        .expect("radix is at most 36")
                } else {
                    state.rem_euclid(radix)
                };
                Convert::byte_from_digit(u8::try_from(digit).expect("radix digits below 36 fit u8"))
            })
            .collect();
        let input = String::from_utf8(bytes).expect("the generator emits ASCII digits");
        let mut expected = ScratchBuffer::new();
        let ok = Convert::parse_non_power_of_two_into::<TuneDispatch>(
            input.as_bytes(),
            radix,
            false,
            1,
            &mut expected,
        );
        assert!(ok, "generated digits are valid");
        Self {
            algorithm,
            input,
            radix,
            expected,
        }
    }

    /// Parses the prepared input and returns an owned result.
    #[must_use]
    pub fn run(&self) -> TuningResult {
        let input = black_box(self.input.as_bytes());
        let radix = black_box(self.radix);
        let mut out = ScratchBuffer::new();
        match self.algorithm {
            ParsingAlgorithm::Production => {
                let status = Convert::parse_radix_into::<TuneDispatch>(input, radix, &mut out);
                debug_assert_eq!(
                    status,
                    RadixParseStatus::Parsed,
                    "prepared ASCII decimal digits must parse"
                );
            }
            ParsingAlgorithm::Schoolbook => {
                let ok = Convert::parse_non_power_of_two_into::<TuneDispatch>(
                    input, radix, false, 1, &mut out,
                );
                debug_assert!(ok, "prepared non-power-of-two digits must parse");
            }
            ParsingAlgorithm::Recursive => {
                let leaf = TuneDispatch::RADIX_PARSE_LEAF_CHUNKS;
                let ok = Convert::parse_non_power_of_two_into::<TuneDispatch>(
                    input, radix, true, leaf, &mut out,
                );
                debug_assert!(ok, "prepared non-power-of-two digits must parse");
            }
        }
        TuningResult::new(out)
    }

    /// Checks the selected parser against the schoolbook reference.
    #[must_use]
    pub fn verify(&self) -> bool {
        self.run().as_ref() == self.expected.as_slice()
    }

    /// Returns the prepared input string.
    #[must_use]
    pub fn input(&self) -> &str {
        &self.input
    }
}
