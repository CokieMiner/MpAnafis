//! Truncated low-product multiplication tier (`mod B^len`).

use super::{LimbOutput, MulDispatch, MulScratch, Schoolbook, TierCeiling};

mod entry;

pub use entry::LowProduct;

#[cfg(test)]
mod tests;
