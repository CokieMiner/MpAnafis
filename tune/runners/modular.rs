//! Modular exponentiation runners with retained pure-slice operands and scratch.

use core::fmt::{Debug, Error, Formatter};

use core_anafis::Limb;
use mp_anafis_kernels::{
    BarrettDomain, Modular, MontgomeryDomain, MontgomeryScratch, MulScratch, ScratchBuffer,
};

use super::{TuneDispatch, TuningResult};

/// Algorithms for multi-precision modular exponentiation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ModularPowAlgorithm {
    /// Configured production dispatcher.
    Production,
    /// Forced Montgomery reduction.
    Montgomery,
    /// Forced Barrett reduction.
    Barrett,
}

/// Retained operands and scratch for modular exponentiation comparisons.
pub struct ModularPowRunner {
    base: Vec<Limb>,
    exp: Vec<Limb>,
    modulus: Vec<Limb>,
    scratch: MulScratch,
    montgomery_scratch: MontgomeryScratch,
}

impl Debug for ModularPowRunner {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> Result<(), Error> {
        formatter
            .debug_struct("ModularPowRunner")
            .finish_non_exhaustive()
    }
}

impl ModularPowRunner {
    /// Copies and normalizes the base, exponent, and odd modulus limb slices.
    ///
    /// # Panics
    ///
    /// Panics if `modulus` is zero or not odd.
    #[must_use]
    pub fn new(base: &[Limb], exp: &[Limb], modulus: &[Limb]) -> Self {
        let mod_limbs = TuningResult::trim_limbs(modulus);
        assert!(
            mod_limbs.first().is_some_and(|&limb| (limb & 1) != 0),
            "modular exponentiation runner requires a nonzero odd modulus"
        );
        Self {
            base: TuningResult::trim_limbs(base),
            exp: TuningResult::trim_limbs(exp),
            modulus: mod_limbs,
            scratch: MulScratch::default(),
            montgomery_scratch: MontgomeryScratch::default(),
        }
    }

    /// Executes the specified modular exponentiation algorithm.
    pub fn run(&mut self, algorithm: ModularPowAlgorithm) -> TuningResult {
        let mut out = ScratchBuffer::new();
        if self.modulus.as_slice() == [1] {
            return TuningResult::new(out);
        }
        match algorithm {
            ModularPowAlgorithm::Production => {
                Modular::pow_mod_into::<TuneDispatch>(
                    &self.base,
                    &self.exp,
                    &self.modulus,
                    &mut out,
                );
            }
            ModularPowAlgorithm::Montgomery => {
                let domain = MontgomeryDomain::new::<TuneDispatch, true>(&self.modulus);
                domain.pow::<TuneDispatch>(
                    &self.base,
                    &self.exp,
                    &mut self.montgomery_scratch,
                    false,
                    &mut out,
                );
            }
            ModularPowAlgorithm::Barrett => {
                let domain = BarrettDomain::new::<TuneDispatch>(&self.modulus);
                domain.pow::<TuneDispatch>(&self.base, &self.exp, &mut self.scratch, &mut out);
            }
        }
        TuningResult::new(out)
    }
}
