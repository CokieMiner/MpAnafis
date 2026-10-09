//! Execution runners for algorithm tuning and internal benchmark comparisons.
//!
//! Runners retain operands or scratch buffers across calls. Prepared calls
//! validate operand and destination shapes before repeated execution.

#![doc(hidden)]

mod bench_state;
#[cfg(not(target_pointer_width = "16"))]
mod cyclic_product;
mod dispatch;
mod division;
mod executor;
mod formatting;
mod gcd;
mod low_product;
mod modular;
mod multiplication;
#[cfg(not(target_pointer_width = "16"))]
mod ntt;
mod parsing;
mod result;
mod squaring;

#[cfg(not(target_pointer_width = "16"))]
use ntt::TuneNtt;

pub use bench_state::{
    MultiplicationBenchState, PreparedTierMultiplication, PreparedTierSquaring, SquaringBenchState,
};
#[cfg(not(target_pointer_width = "16"))]
pub use cyclic_product::{CyclicProductAlgorithm, CyclicProductRunner};
pub use dispatch::{DispatchMulPlan, DispatchSquarePlan, TuneDispatch};
pub use division::{DivisionAlgorithm, DivisionRunner};
pub use executor::with_budgeted_executor;
pub use formatting::{FormattingAlgorithm, FormattingRunner};
pub use gcd::{ExtendedGcdAlgorithm, ExtendedGcdRunner, GcdAlgorithm, GcdRunner};
pub use low_product::{LowProductAlgorithm, LowProductRunner, PreparedLowProduct};
pub use modular::{ModularPowAlgorithm, ModularPowRunner};
pub use multiplication::{MultiplicationAlgorithm, MultiplicationRunner, PreparedMultiplication};
pub use parsing::{ParsingAlgorithm, ParsingRunner};
pub use result::TuningResult;
pub use squaring::{PreparedSquaring, SquaringAlgorithm, SquaringRunner};

#[cfg(test)]
mod tests;
