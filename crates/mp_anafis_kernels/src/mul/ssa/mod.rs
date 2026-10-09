//! Recursive Schönhage-Strassen multiplication over Fermat rings.
//!
//! Operates strictly on flat, caller-owned `&mut [Limb]` coefficient matrices
//! and `Copy` plans with zero heap allocation during planning or execution.
//! Under `std` when `D::CACHE_SSA_PLANS` is enabled, a bounded thread-local
//! cache retains selected transform geometries and CRT half-widths. Gated to
//! 32- and 64-bit targets by [`super`].
//!
//! # References
//!
//! - Schönhage, A., & Strassen, V. (1971). Schnelle Multiplikation großer
//!   Zahlen. *Computing*, 7(3-4), 281–292. <https://doi.org/10.1007/BF02242355>
//! - Brent, R. P., & Zimmermann, P. (2011). *Modern Computer Arithmetic*,
//!   Section 1.3.5, Cambridge University Press.
//!
//! # Layout
//!
//! - [`entry`]: product, square, and `B^w - 1` boundaries, capability predicates, and sizing.
//! - [`mul_plan`], [`square_plan`], [`two_by_one`]: operand-bound `Copy` plans and shared-operand execution.
//! - [`plan`]: geometry selection, cost model, workspace dimensions, and bounded TLS cache.
//! - [`crt`]: the `B^n - 1` half of the top-level split and CRT reconstruction.
//! - [`carry`]: carry and borrow propagation shared across the tier.
//! - [`negacyclic`]: odd-factor decomposition of medium Fermat-ring products.
//! - [`reconstruct`]: operand splitting with fused pre-twisting and product reconstruction.
//! - [`transform`]: radix-4 DIF/DIT transforms, Harvey matrix TFT/ITFT, and fused subtrees.
//! - [`product`]: pointwise multiplication, squaring, and basecase Fermat reduction.
//! - [`ring`]: arithmetic in `Z/(2^n + 1)`.

use super::{LimbOutput, MulDispatch, MulScratch, SharedEval, TierCeiling};

mod carry;
mod crt;
mod entry;
mod mul_plan;
mod negacyclic;
mod plan;
mod product;
mod reconstruct;
mod ring;
mod square_plan;
mod transform;
mod two_by_one;

use carry::SsaCarry;
use crt::SsaCrt;
use negacyclic::NegacyclicPlan;
use plan::{CostMemo, FftPlan, RingPeriods, SsaOperation, SsaPlan};
use product::{PointwiseMulPlan, PointwiseSquarePlan, SsaPointwise};
use reconstruct::{InverseTwist, ReconstructionBlocks, SsaCoefficients};
use ring::{Residue, SsaRing};
use transform::{DenseWorkspace, SsaTransform};

pub use entry::{Ssa, TransformChoice};
pub use mul_plan::SsaMultiplicationPlan;
pub use square_plan::SsaSquaringPlan;

#[cfg(test)]
mod tests;
