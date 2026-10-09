//! Basecase division kernels and normalized scalar primitives.

use super::{
    CompleteDivisionMode, DIVISION_SINGLE_NORMALIZED_PREINVERSE,
    DIVISION_SINGLE_UNNORMALIZED_PREINVERSE, DIVISION_SMALL_QUOTIENT_MAX, DIVISION_STACK_LIMBS,
    DivDispatch, DivScratch, Division, DivisionMode, QuotientAndRemainder, QuotientDivisionMode,
};

mod fixed;
mod four;
mod half;
mod knuth;
mod limbs;
mod prepared;
mod reciprocal3by2;
mod remainder;
mod single;
mod small;
mod three;

use remainder::RADIX_POWER_DEFICIT_LIMIT;

pub use prepared::PreparedDivisor;
