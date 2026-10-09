//! Exact high products with certified carries from omitted low diagonals.

use super::{MulDispatch, MulScratch, Widths};

mod blocks;
mod entry;
mod trimmed;

use entry::Diagonals;
use trimmed::Trimmed;

pub use entry::HighProduct;

#[cfg(test)]
mod tests;
