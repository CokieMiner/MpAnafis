//! Karatsuba multiplication and squaring tier.
//!
//! - [`cook`]: the driver, plus the exact fixed-width specializations.
//! - [`balanced`]: the equal-width difference form and its square.
//! - [`helpers`]: fixed-width evaluation and reconstruction primitives.

use super::{LimbOutput, MulDispatch, Schoolbook, SharedEval};

mod balanced;
mod cook;
mod helpers;

pub use balanced::Balanced;
pub use cook::Karatsuba;
pub use helpers::Eval;

#[cfg(test)]
mod tests;
