//! Equivalent cyclic products modulo `B^w - 1` with reusable pure-slice workspaces.

#![cfg(not(target_pointer_width = "16"))]

use core::fmt::{Debug, Error, Formatter};

use core_anafis::Limb;
use mp_anafis_kernels::{MulScratch, ScratchBuffer, Ssa};

use super::{TuneDispatch, TuningResult};

/// Strategy for a product in the ring `Z / (B^w - 1)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum CyclicProductAlgorithm {
    /// Complete multiplication followed by an end-around-carry fold.
    Full,
    /// Cyclic CRT transform when mathematically admitted, independent of threshold.
    Cyclic,
    /// Shared production cutoff with complete multiplication as fallback.
    Production,
}

/// Direct cyclic-product comparison over normalized limb slices.
pub struct CyclicProductRunner {
    left: Vec<Limb>,
    right: Vec<Limb>,
    minimum: usize,
    width: usize,
    full: Vec<Limb>,
    residue: ScratchBuffer,
    scratch: MulScratch,
}

impl Debug for CyclicProductRunner {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> Result<(), Error> {
        formatter
            .debug_struct("CyclicProductRunner")
            .field("minimum", &self.minimum)
            .field("width", &self.width)
            .finish_non_exhaustive()
    }
}

impl CyclicProductRunner {
    /// Retains positive operands and resolves a common output modulus once.
    ///
    /// # Panics
    ///
    /// Panics for zero operands, `minimum == 0`, or operands wider than `minimum`.
    #[must_use]
    pub fn new(left_limbs: &[Limb], right_limbs: &[Limb], minimum: usize) -> Self {
        assert!(
            minimum > 0 && left_limbs.len() <= minimum && right_limbs.len() <= minimum,
            "cyclic operands must fit the positive minimum width"
        );
        let left = TuningResult::trim_limbs(left_limbs);
        let right = TuningResult::trim_limbs(right_limbs);
        assert!(
            !left.is_empty() && !right.is_empty(),
            "cyclic operands must be positive"
        );
        let mut residue = ScratchBuffer::acquire(minimum);
        let mut scratch = MulScratch::default();
        let admitted = Ssa::try_mul_mod_bnm1::<TuneDispatch, true, false>(
            &left,
            &right,
            minimum,
            &mut residue,
            &mut scratch,
        );
        let width = if admitted { residue.len() } else { minimum };
        let full_len = left
            .len()
            .checked_add(right.len())
            .expect("full product width fits usize");
        Self {
            left,
            right,
            minimum,
            width,
            full: vec![0; full_len],
            residue,
            scratch,
        }
    }

    /// Executes the selected calculation with retained storage.
    pub fn run(&mut self, algorithm: CyclicProductAlgorithm) -> &[Limb] {
        let admitted = match algorithm {
            CyclicProductAlgorithm::Full => false,
            CyclicProductAlgorithm::Cyclic => Ssa::try_mul_mod_bnm1::<TuneDispatch, true, false>(
                &self.left,
                &self.right,
                self.minimum,
                &mut self.residue,
                &mut self.scratch,
            ),
            CyclicProductAlgorithm::Production => {
                Ssa::try_mul_mod_bnm1::<TuneDispatch, false, false>(
                    &self.left,
                    &self.right,
                    self.minimum,
                    &mut self.residue,
                    &mut self.scratch,
                )
            }
        };
        if !admitted {
            TuneDispatch::mul_limbs_with_scratch(
                &self.left,
                &self.right,
                &mut self.full,
                &mut self.scratch,
            );
            let width = self.width;
            self.residue.resize(width, 0);
            let mut carry = false;
            let high_slice = self.full.get(width..).unwrap_or(&[]);
            for (index, destination) in self.residue.iter_mut().enumerate() {
                let low = self.full.get(index).copied().unwrap_or(0);
                let high = high_slice.get(index).copied().unwrap_or(0);
                let (partial, first) = low.overflowing_add(high);
                let (sum, second) = partial.overflowing_add(Limb::from(carry));
                *destination = sum;
                carry = first || second;
            }
            for destination in self.residue.iter_mut() {
                if !carry {
                    break;
                }
                let (sum, overflow) = destination.overflowing_add(1);
                *destination = sum;
                carry = overflow;
            }
        }
        &self.residue
    }
}
