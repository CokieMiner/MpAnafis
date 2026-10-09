//! Division runners with retained operands and reusable pure-slice scratch.

use core::{
    cmp::Ordering,
    fmt::{Debug, Error, Formatter},
};

use core_anafis::Limb;
use mp_anafis_kernels::{
    Addition, DivScratch, Division, QuotientAndRemainder, QuotientOnly, ScratchBuffer,
};

use super::{TuneDispatch, TuningResult};

/// Algorithms for multi-precision division.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DivisionAlgorithm<const WRITE_REMAINDER: bool = true> {
    /// Configured production dispatcher.
    Production,
    /// Knuth's Algorithm D basecase.
    AlgorithmD,
    /// Burnikel-Ziegler division.
    BurnikelZiegler,
    /// Newton-Raphson division.
    NewtonRaphson,
}

/// Retained normalized operands, output buffers, and scratch for division comparisons.
pub struct DivisionRunner {
    num: Vec<Limb>,
    den: Vec<Limb>,
    q: ScratchBuffer,
    r: ScratchBuffer,
    scratch: DivScratch,
}

impl Debug for DivisionRunner {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> Result<(), Error> {
        formatter
            .debug_struct("DivisionRunner")
            .finish_non_exhaustive()
    }
}

impl DivisionRunner {
    /// Copies and normalizes numerator and denominator limb slices.
    ///
    /// # Panics
    ///
    /// Panics if `den` represents zero or `num < den`.
    #[must_use]
    pub fn new(num: &[Limb], den: &[Limb]) -> Self {
        let numerator = TuningResult::trim_limbs(num);
        let denominator = TuningResult::trim_limbs(den);
        assert!(
            !denominator.is_empty(),
            "division tuner denominator is zero"
        );
        assert!(
            Addition::cmp_limbs(&numerator, &denominator) != Ordering::Less,
            "division tuner numerator is smaller than its denominator"
        );
        Self {
            num: numerator,
            den: denominator,
            q: ScratchBuffer::new(),
            r: ScratchBuffer::new(),
            scratch: DivScratch::default(),
        }
    }

    /// Executes the specified division algorithm under the algorithm's remainder policy.
    pub fn run<const WRITE_REMAINDER: bool>(
        &mut self,
        algorithm: DivisionAlgorithm<WRITE_REMAINDER>,
    ) {
        match algorithm {
            DivisionAlgorithm::Production => {
                if WRITE_REMAINDER {
                    Division::div_rem_into::<TuneDispatch>(
                        &self.num,
                        &self.den,
                        &mut self.q,
                        &mut self.r,
                        &mut self.scratch,
                    );
                } else {
                    Division::div_into::<TuneDispatch, true, false>(
                        &self.num,
                        &self.den,
                        &mut self.q,
                        &mut self.scratch,
                    );
                }
            }
            DivisionAlgorithm::AlgorithmD => {
                if WRITE_REMAINDER {
                    Division::algorithm_d::<QuotientAndRemainder, TuneDispatch>(
                        &self.num,
                        &self.den,
                        &mut self.q,
                        &mut self.r,
                        &mut self.scratch,
                    );
                } else {
                    Division::algorithm_d::<QuotientOnly, TuneDispatch>(
                        &self.num,
                        &self.den,
                        &mut self.q,
                        &mut self.r,
                        &mut self.scratch,
                    );
                }
            }
            DivisionAlgorithm::BurnikelZiegler => {
                Division::burnikel_ziegler::<TuneDispatch, true>(
                    &self.num,
                    &self.den,
                    &mut self.q,
                    &mut self.r,
                    &mut self.scratch,
                );
            }
            DivisionAlgorithm::NewtonRaphson => {
                if WRITE_REMAINDER {
                    Division::newton::<QuotientAndRemainder, TuneDispatch>(
                        &self.num,
                        &self.den,
                        &mut self.q,
                        &mut self.r,
                        &mut self.scratch,
                    );
                } else {
                    Division::newton::<QuotientOnly, TuneDispatch>(
                        &self.num,
                        &self.den,
                        &mut self.q,
                        &mut self.r,
                        &mut self.scratch,
                    );
                }
            }
        }
    }

    /// Returns the canonical quotient limbs from the last [`Self::run`].
    #[must_use]
    pub fn quotient_limbs(&self) -> &[Limb] {
        &self.q
    }

    /// Returns the remainder limbs from the last remainder-producing run.
    #[must_use]
    pub fn remainder_limbs(&self) -> &[Limb] {
        &self.r
    }
}
