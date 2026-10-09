//! Ring arithmetic, normalization, fixed factors, and carry boundaries.

use super::SsaRing;

mod addition;
mod factors;
mod negation;
mod normalization;
mod oracle;
mod scaling;
mod shifts;
mod wide_shifts;

pub use oracle::{oracle_add_mod, oracle_half, oracle_negation, oracle_shift};
