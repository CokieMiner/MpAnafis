//! Compiled candidate binaries, unified paired execution, and production comparison.

use super::{MeasurementContext, PairedStatistics, ProbeQuality, TuningProfile};

mod executable;
mod runner;

use executable::Executables;

pub use runner::{CandidateHarness, ComparisonRule, PairSpec, SCORE_SCALE, ScoreLimit};

#[cfg(test)]
mod tests;
