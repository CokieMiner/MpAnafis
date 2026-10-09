//! Pure slice-based multiplication tiers and dispatch contract.
//!
//! Tiers operate strictly on `&[Limb]` / `&mut [Limb]` slices and delegate
//! recursive subproblems through [`MulDispatch`]. Empirical crossover
//! thresholds and tier-selection policy live outside `mp_anafis_kernels`.
//!
//! # References
//!
//! - Brent, R. P., & Zimmermann, P. (2011). *Modern Computer Arithmetic*,
//!   Cambridge University Press. <https://doi.org/10.1017/CBO9780511972881>
//! - Bodrato, M., & Zanoni, A. (2007). *Integer and Polynomial Multiplication:
//!   Towards Optimal Toom-Cook Matrices*. ISSAC 2007, 17–24.
//!   <https://doi.org/10.1145/1277548.1277552>
//! - Schönhage, A., & Strassen, V. (1971). Schnelle Multiplikation großer
//!   Zahlen. *Computing*, 7(3-4), 281–292. <https://doi.org/10.1007/BF02242355>

mod basecase;
mod dispatch;
mod high;
mod karatsuba;
mod lopsided;
mod low;
mod recursive;
mod scratch;
mod shape;
mod shared;
#[cfg(not(target_pointer_width = "16"))]
mod ssa;
mod toom3;
mod toom32;
mod toom4;
mod toom43;
mod toom6;
mod toom8;

use recursive::Recursive;
use shared::{AddMulKernel, SharedEval};
use toom3::Toom3Eval;

pub use basecase::{LimbOutput, Schoolbook};
pub use dispatch::{MulDispatch, TierCeiling};
pub use high::HighProduct;
pub use karatsuba::Karatsuba;
pub use lopsided::Lopsided;
pub use low::LowProduct;
pub use scratch::MulScratch;
pub use shape::{
    MulShape, TOOM8_BALANCED_PARTS, TOOM8_HALF_LARGE_PARTS, TOOM8_HALF_SMALL_PARTS, Widths,
};
#[cfg(not(target_pointer_width = "16"))]
pub use ssa::{Ssa, SsaMultiplicationPlan, SsaSquaringPlan, TransformChoice};
pub use toom3::Toom3;
pub use toom4::Toom4;
pub use toom6::Toom6;
pub use toom8::Toom8;
pub use toom32::Toom32;
pub use toom43::Toom43;

#[cfg(test)]
mod tests;
