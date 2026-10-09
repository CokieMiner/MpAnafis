//! Operand fixtures, unified paired crossover workers, and production validation catalog.

use super::{CrossoverMeasure, InterleavedMeasure, ProbeQuality};

mod operands;
mod pairs;
mod production;

pub use operands::{HASH_A, HASH_B, Operands};
pub use pairs::PairWorker;
pub use production::{ProductionCatalog, ProductionWorker};

#[cfg(test)]
mod tests;
