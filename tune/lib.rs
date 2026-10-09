//! Execution runners for algorithm tuning and internal benchmark comparisons.

extern crate alloc;

mod runners;

#[cfg(not(target_pointer_width = "16"))]
pub use runners::{CyclicProductAlgorithm, CyclicProductRunner};
pub use runners::{
    DispatchMulPlan, DispatchSquarePlan, DivisionAlgorithm, DivisionRunner, ExtendedGcdAlgorithm,
    ExtendedGcdRunner, FormattingAlgorithm, FormattingRunner, GcdAlgorithm, GcdRunner,
    LowProductAlgorithm, LowProductRunner, ModularPowAlgorithm, ModularPowRunner,
    MultiplicationAlgorithm, MultiplicationBenchState, MultiplicationRunner, ParsingAlgorithm,
    ParsingRunner, PreparedLowProduct, PreparedMultiplication, PreparedSquaring,
    PreparedTierMultiplication, PreparedTierSquaring, SquaringAlgorithm, SquaringBenchState,
    SquaringRunner, TuneDispatch, TuningResult, with_budgeted_executor,
};
