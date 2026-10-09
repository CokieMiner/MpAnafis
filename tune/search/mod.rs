//! CLI modes, tuning session orchestration, 24-crossover searches, and production validation.

use super::{
    CandidateHarness, ComparisonRule, CrossoverMeasure, HASH_A, HASH_B, Operands, PairSpec,
    Parameter, Platform, ProbeQuality, ProductionCatalog, ProfileWriter, ReportStore, SCORE_SCALE,
    ScoreLimit, TuningProfile,
};

mod algorithms;
mod arguments;
mod session;
mod towers;
mod validation;

use algorithms::AlgorithmTuner;
use session::CrossoverRequest;
use towers::TowerTuner;

pub use arguments::Mode;
pub use session::TuneSession;
pub use validation::Validation;

#[cfg(test)]
mod tests;
