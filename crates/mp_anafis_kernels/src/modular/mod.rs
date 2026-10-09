//! Pure slice-based modular arithmetic, Montgomery/Barrett domains, and
//! sliding-window modular exponentiation.

mod barrett;
mod crt;
mod dispatch;
mod inline;
mod montgomery;
mod operations;
mod power_of_two;
mod scalar;
mod window;

use window::PowerTable;

pub use barrett::{BarrettDomain, BarrettScratch};
pub use dispatch::{Modular, ModularDispatch};
pub use inline::InlineMontgomery;
pub use montgomery::{MontgomeryDomain, MontgomeryScratch};
pub use scalar::LimbMontgomery;
pub use window::SlidingWindowPlan;

#[cfg(test)]
mod tests;
