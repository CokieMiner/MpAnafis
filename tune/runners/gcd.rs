//! Ordinary and extended GCD runners with reusable pure-slice workspaces.

use core::fmt::{Debug, Error, Formatter};

use core_anafis::{Executor, Limb};
use mp_anafis_kernels::{
    DivDispatch, DivScratch, Gcd, GcdDispatch, HgcdWorkspace, LimbOutput, MulDispatch,
    ScratchBuffer, TierCeiling,
};

use super::{TuneDispatch, TuningResult};

/// Algorithms for ordinary multi-precision GCD computation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum GcdAlgorithm {
    /// Configured production dispatcher.
    Production,
    /// Lehmer reduction.
    Lehmer,
    /// Sub-quadratic recursive Half-GCD down to the block floor.
    HalfGcd,
}

/// Algorithms for extended multi-precision GCD computation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ExtendedGcdAlgorithm {
    /// Configured production dispatcher.
    Production,
    /// Extended Euclid without HGCD matrix blocks.
    Lehmer,
    /// Extended Euclid enabling HGCD blocks down to the block floor.
    HalfGcd,
}

/// Retained operands and workspace for ordinary GCD comparisons.
pub struct GcdRunner {
    left: Vec<Limb>,
    right: Vec<Limb>,
    workspace: HgcdWorkspace,
}

/// Retained operands and scratch for extended GCD comparisons.
pub struct ExtendedGcdRunner {
    left: Vec<Limb>,
    right: Vec<Limb>,
    gcd: ScratchBuffer,
    x: ScratchBuffer,
    y: ScratchBuffer,
    scratch: DivScratch,
}

impl Debug for GcdRunner {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> Result<(), Error> {
        formatter.debug_struct("GcdRunner").finish_non_exhaustive()
    }
}

impl Debug for ExtendedGcdRunner {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> Result<(), Error> {
        formatter
            .debug_struct("ExtendedGcdRunner")
            .finish_non_exhaustive()
    }
}

impl GcdRunner {
    /// Copies and normalizes the operand limb slices.
    #[must_use]
    pub fn new(left: &[Limb], right: &[Limb]) -> Self {
        Self {
            left: TuningResult::trim_limbs(left),
            right: TuningResult::trim_limbs(right),
            workspace: HgcdWorkspace::default(),
        }
    }

    /// Executes the specified GCD algorithm.
    pub fn run(&mut self, algorithm: GcdAlgorithm) -> TuningResult {
        let mut out = ScratchBuffer::new();
        match algorithm {
            GcdAlgorithm::Production => {
                Gcd::gcd_into::<TuneDispatch>(&self.left, &self.right, &mut out);
            }
            GcdAlgorithm::Lehmer => {
                Gcd::compute_lehmer_into::<TuneDispatch>(&self.left, &self.right, &mut out);
            }
            GcdAlgorithm::HalfGcd => {
                Gcd::compute_half_gcd_into::<TuneDispatch, true>(
                    &self.left,
                    &self.right,
                    &mut out,
                    &mut self.workspace,
                );
            }
        }
        TuningResult::new(out)
    }
}

impl ExtendedGcdRunner {
    /// Copies and normalizes the operand limb slices.
    #[must_use]
    pub fn new(left: &[Limb], right: &[Limb]) -> Self {
        Self {
            left: TuningResult::trim_limbs(left),
            right: TuningResult::trim_limbs(right),
            gcd: ScratchBuffer::new(),
            x: ScratchBuffer::new(),
            y: ScratchBuffer::new(),
            scratch: DivScratch::default(),
        }
    }

    /// Executes the specified extended GCD algorithm, returning `x_is_positive`.
    pub fn run(&mut self, algorithm: ExtendedGcdAlgorithm) -> bool {
        match algorithm {
            ExtendedGcdAlgorithm::Production => Gcd::extended_gcd_into::<TuneDispatch>(
                &self.left,
                &self.right,
                &mut self.gcd,
                &mut self.x,
                &mut self.y,
                &mut self.scratch,
            ),
            ExtendedGcdAlgorithm::Lehmer => Gcd::extended_gcd_into::<ExtendedLehmerDispatch>(
                &self.left,
                &self.right,
                &mut self.gcd,
                &mut self.x,
                &mut self.y,
                &mut self.scratch,
            ),
            ExtendedGcdAlgorithm::HalfGcd => Gcd::extended_gcd_into::<ExtendedHgcdDispatch>(
                &self.left,
                &self.right,
                &mut self.gcd,
                &mut self.x,
                &mut self.y,
                &mut self.scratch,
            ),
        }
    }

    /// Returns the canonical GCD limbs from the last [`Self::run`].
    #[must_use]
    pub fn gcd_limbs(&self) -> &[Limb] {
        &self.gcd
    }

    /// Returns the first Bézout coefficient magnitude from the last [`Self::run`].
    #[must_use]
    pub fn x_limbs(&self) -> &[Limb] {
        &self.x
    }

    /// Returns the second Bézout coefficient magnitude from the last [`Self::run`].
    #[must_use]
    pub fn y_limbs(&self) -> &[Limb] {
        &self.y
    }
}

macro_rules! extended_dispatch_override {
    ($name:ident, $threshold:expr) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        struct $name;

        impl MulDispatch for $name {
            const KARATSUBA_THRESHOLD: usize = TuneDispatch::KARATSUBA_THRESHOLD;
            const SQR_KARATSUBA_THRESHOLD: usize = TuneDispatch::SQR_KARATSUBA_THRESHOLD;
            const LOW_PRODUCT_RECURSIVE_THRESHOLD: usize =
                TuneDispatch::LOW_PRODUCT_RECURSIVE_THRESHOLD;
            const LOW_PRODUCT_FULL_THRESHOLD: usize = TuneDispatch::LOW_PRODUCT_FULL_THRESHOLD;
            const LOPSIDED_TRANSFORM_BLOCK_RATIO: usize =
                TuneDispatch::LOPSIDED_TRANSFORM_BLOCK_RATIO;
            #[cfg(not(target_pointer_width = "16"))]
            const MUL_MOD_BNM1_THRESHOLD: usize = TuneDispatch::MUL_MOD_BNM1_THRESHOLD;

            fn mul_with_executor<E: Executor>(
                dst: &mut [impl LimbOutput],
                a: &[Limb],
                b: &[Limb],
                scratch: &mut [Limb],
                ceiling: TierCeiling,
                executor: &E,
            ) {
                TuneDispatch::mul_with_executor(dst, a, b, scratch, ceiling, executor);
            }

            fn mul_scratch_len(
                len_a: usize,
                len_b: usize,
                ceiling: TierCeiling,
                parallelism: usize,
            ) -> Option<usize> {
                TuneDispatch::mul_scratch_len(len_a, len_b, ceiling, parallelism)
            }

            fn sqr_with_executor<E: Executor>(
                dst: &mut [Limb],
                a: &[Limb],
                scratch: &mut [Limb],
                ceiling: TierCeiling,
                executor: &E,
            ) {
                TuneDispatch::sqr_with_executor(dst, a, scratch, ceiling, executor);
            }

            fn sqr_scratch_len(
                len: usize,
                ceiling: TierCeiling,
                parallelism: usize,
            ) -> Option<usize> {
                TuneDispatch::sqr_scratch_len(len, ceiling, parallelism)
            }

            fn mulders_small_len<const FALLBACK_DIVISOR: usize>(len: usize) -> usize {
                TuneDispatch::mulders_small_len::<FALLBACK_DIVISOR>(len)
            }

            fn mul_is_transform(len_a: usize, len_b: usize) -> bool {
                TuneDispatch::mul_is_transform(len_a, len_b)
            }

            #[cfg(not(target_pointer_width = "16"))]
            fn mul_uses_ssa(len_a: usize, len_b: usize) -> bool {
                TuneDispatch::mul_uses_ssa(len_a, len_b)
            }

            fn mul_reaches_widest_tier(len_a: usize, len_b: usize) -> bool {
                TuneDispatch::mul_reaches_widest_tier(len_a, len_b)
            }

            fn sqr_is_transform(len: usize) -> bool {
                TuneDispatch::sqr_is_transform(len)
            }

            #[cfg(not(target_pointer_width = "16"))]
            fn structural_product_work(len_a: usize, len_b: usize) -> usize {
                TuneDispatch::structural_product_work(len_a, len_b)
            }

            #[cfg(not(target_pointer_width = "16"))]
            fn structural_square_work(len: usize) -> usize {
                TuneDispatch::structural_square_work(len)
            }
        }

        impl DivDispatch for $name {
            const BURNIKEL_ZIEGLER_THRESHOLD: usize = TuneDispatch::BURNIKEL_ZIEGLER_THRESHOLD;
            const NEWTON_RAPHSON_THRESHOLD: usize = TuneDispatch::NEWTON_RAPHSON_THRESHOLD;
        }

        impl GcdDispatch for $name {
            const HGCD_CROSSOVER_THRESHOLD: usize = TuneDispatch::HGCD_CROSSOVER_THRESHOLD;
            const EXTENDED_HGCD_CROSSOVER_THRESHOLD: usize = $threshold;
        }
    };
}

extended_dispatch_override!(ExtendedLehmerDispatch, usize::MAX);
extended_dispatch_override!(ExtendedHgcdDispatch, TuneDispatch::HGCD_BLOCK_THRESHOLD);
