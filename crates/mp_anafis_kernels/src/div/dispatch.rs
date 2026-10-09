//! Zero-sized division dispatch policy and structural algorithm bounds.
//!
//! Empirical division crossover thresholds live in the caller (`mp_anafis` or
//! `mp-tune`) via [`DivDispatch`]. Structural workspace bounds and algebraic
//! split ratios remain fixed here.

use crate::mul::MulDispatch;

/// Zero-sized namespace for division dispatch and arithmetic kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Division;

/// Bounded stack-normalization buffer width in limbs.
pub const DIVISION_STACK_LIMBS: usize = 128;
/// Minimum extra numerator limbs above the divisor before leaving Algorithm D.
pub const DIVISION_BASECASE_QUOTIENT_MAX_LIMBS: usize = 2;
/// Maximum equal-width quotient handled by repeated subtraction.
pub const DIVISION_SMALL_QUOTIENT_MAX: usize = 8;
/// Minimum limbs for normalized single-limb pre-inverted division.
pub const DIVISION_SINGLE_NORMALIZED_PREINVERSE: usize = 2;
/// Minimum limbs for unnormalized single-limb pre-inverted division.
pub const DIVISION_SINGLE_UNNORMALIZED_PREINVERSE: usize = 2;
/// Ratio bounding profitable operand-truncation prefixes.
pub const DIVISION_TRUNCATION_RATIO: usize = 2;
/// Ratio selecting Newton small-quotient block splits.
pub const NEWTON_SMALL_QUOTIENT_BLOCK_RATIO: usize = 3;
/// Ratio selecting Newton refinement blocks.
pub const NEWTON_REFINEMENT_QUOTIENT_RATIO: usize = 2;

/// Zero-sized dispatch policy supplied by callers for division tier selection.
pub trait DivDispatch: MulDispatch {
    /// Basecase-to-Burnikel-Ziegler crossover for full division, in divisor limbs.
    const BURNIKEL_ZIEGLER_THRESHOLD: usize;
    /// Burnikel-Ziegler to Newton-Raphson crossover for full division, in divisor limbs.
    const NEWTON_RAPHSON_THRESHOLD: usize;

    /// Balanced quotient-only Burnikel-Ziegler crossover, in divisor limbs.
    const BURNIKEL_QUOTIENT_THRESHOLD: usize = 144;
    /// Unbalanced quotient-only Burnikel-Ziegler crossover, in divisor limbs.
    const BURNIKEL_LONG_QUOTIENT_THRESHOLD: usize = 48;
    /// Quotient-only Newton-Raphson crossover, in divisor limbs.
    const NEWTON_QUOTIENT_THRESHOLD: usize = 1_800;
    /// Internal recursion basecase block width for Burnikel-Ziegler, in limbs.
    const BURNIKEL_ZIEGLER_BLOCK_LIMBS: usize = 64;
    /// Internal reciprocal basecase width for Newton-Raphson, in limbs.
    const NEWTON_RAPHSON_BASECASE_LIMBS: usize = 64;
    /// Internal recursion basecase block width for guarded approximate division, in limbs.
    const APPROXIMATE_DIVISION_BLOCK_LIMBS: usize = 64;
    /// Divisibility crossover from Jebelean cancellation to remainder reduction, in limbs.
    const DIVISION_DIVISIBLE_THRESHOLD: usize = 48;
    /// Minimum numerator limbs for blocked scalar-remainder reduction.
    const SCALAR_BLOCK_REMAINDER_THRESHOLD: usize = 16;
}
