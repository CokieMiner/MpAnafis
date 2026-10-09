//! Reusable state and buffer validation for production-tower benchmark sweeps.

use core_anafis::Limb;
use mp_anafis_kernels::MulScratch;

use super::TuneDispatch;

/// Reusable state for the configured multiplication dispatcher.
#[derive(Debug, Default)]
pub struct MultiplicationBenchState {
    scratch: MulScratch,
}

impl MultiplicationBenchState {
    /// Validates one multiplication shape and binds it to reusable scratch.
    ///
    /// # Panics
    ///
    /// Panics if either operand is empty or `dst` has fewer than
    /// `a.len() + b.len()` limbs.
    pub fn prepare<'state, 'data>(
        &'state mut self,
        dst: &'data mut [Limb],
        a: &'data [Limb],
        b: &'data [Limb],
    ) -> PreparedTierMultiplication<'state, 'data> {
        assert!(
            !a.is_empty() && !b.is_empty(),
            "reused multiplication operands must be nonempty"
        );
        let required = a
            .len()
            .checked_add(b.len())
            .expect("benchmark product width overflows usize");
        assert!(
            dst.len() >= required,
            "benchmark destination has {} limbs, but the full product requires {required}",
            dst.len()
        );
        let (product, _) = dst.split_at_mut(required);
        PreparedTierMultiplication {
            scratch: &mut self.scratch,
            dst: product,
            a,
            b,
        }
    }
}

/// Validated production multiplication with reusable destination and scratch.
#[derive(Debug)]
pub struct PreparedTierMultiplication<'state, 'data> {
    scratch: &'state mut MulScratch,
    dst: &'data mut [Limb],
    a: &'data [Limb],
    b: &'data [Limb],
}

impl PreparedTierMultiplication<'_, '_> {
    /// Executes the configured multiplication tower with retained operands and scratch.
    #[inline]
    pub fn run(&mut self) {
        TuneDispatch::mul_limbs_with_scratch(self.a, self.b, self.dst, self.scratch);
    }
}

/// Reusable state for the configured squaring dispatcher.
#[derive(Debug, Default)]
pub struct SquaringBenchState {
    scratch: MulScratch,
}

impl SquaringBenchState {
    /// Validates one squaring shape and binds it to reusable scratch.
    ///
    /// # Panics
    ///
    /// Panics if the operand is empty or `dst` has fewer than `2 * a.len()` limbs.
    pub fn prepare<'state, 'data>(
        &'state mut self,
        dst: &'data mut [Limb],
        a: &'data [Limb],
    ) -> PreparedTierSquaring<'state, 'data> {
        assert!(!a.is_empty(), "reused squaring operand must be nonempty");
        let required = a
            .len()
            .checked_mul(2)
            .expect("benchmark square width overflows usize");
        assert!(
            dst.len() >= required,
            "benchmark destination has {} limbs, but the full square requires {required}",
            dst.len()
        );
        let (square, _) = dst.split_at_mut(required);
        PreparedTierSquaring {
            scratch: &mut self.scratch,
            dst: square,
            a,
        }
    }
}

/// Validated production squaring with reusable destination and scratch.
#[derive(Debug)]
pub struct PreparedTierSquaring<'state, 'data> {
    scratch: &'state mut MulScratch,
    dst: &'data mut [Limb],
    a: &'data [Limb],
}

impl PreparedTierSquaring<'_, '_> {
    /// Executes the configured squaring tower with retained operands and scratch.
    #[inline]
    pub fn run(&mut self) {
        TuneDispatch::sqr_limbs_with_scratch(self.a, self.dst, self.scratch);
    }
}
