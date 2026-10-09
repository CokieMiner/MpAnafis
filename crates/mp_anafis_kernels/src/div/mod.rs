//! Division kernels, normalized basecase, Burnikel-Ziegler, and Newton-Raphson tiers.

mod basecase;
mod dispatch;
mod entry;
mod output;
mod recursive;
mod scratch;

pub use basecase::PreparedDivisor;
pub use dispatch::{
    DIVISION_BASECASE_QUOTIENT_MAX_LIMBS, DIVISION_SINGLE_NORMALIZED_PREINVERSE,
    DIVISION_SINGLE_UNNORMALIZED_PREINVERSE, DIVISION_SMALL_QUOTIENT_MAX, DIVISION_STACK_LIMBS,
    DIVISION_TRUNCATION_RATIO, DivDispatch, Division, NEWTON_REFINEMENT_QUOTIENT_RATIO,
    NEWTON_SMALL_QUOTIENT_BLOCK_RATIO,
};
pub use output::{
    CompleteDivisionMode, DivisionAttempt, DivisionMode, QuotientAccuracy, QuotientAndRemainder,
    QuotientDivisionMode, QuotientOnly, RemainderCertificate, RemainderOnly, TruncatedPrefix,
};
pub use scratch::DivScratch;

#[cfg(test)]
mod tests;
