//! Slice-based binary GCD, Lehmer reduction, half-GCD, Jacobi symbol, and
//! extended Euclidean kernels.

mod binary;
mod dispatch;
mod entry;
mod extended;
mod hgcd;
mod jacobi;
mod lehmer;
mod scalar;

pub use dispatch::{Gcd, GcdDispatch};
pub use hgcd::{HgcdFramePool, HgcdLocals, HgcdMatrix, HgcdWorkspace};

#[cfg(test)]
mod tests;
