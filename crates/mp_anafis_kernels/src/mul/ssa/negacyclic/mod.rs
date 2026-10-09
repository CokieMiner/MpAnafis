//! Odd-factor decomposition for medium Fermat-ring point products.

use super::{MulDispatch, SharedEval, SsaCarry, SsaPointwise, SsaRing, TierCeiling};

mod mul;
mod plan;

pub use plan::NegacyclicPlan;

#[cfg(test)]
mod tests;
