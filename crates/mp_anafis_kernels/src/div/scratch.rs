//! Reusable working storage for the division tower.
//!
//! Normalization, products and recursive remainders retain their allocations
//! across calls. Reciprocal construction also owns temporary integer values;
//! its refinement reuses the preceding approximation's allocation.

use crate::{mul::MulScratch, scratch::ScratchBuffer};

/// Pre-allocated scratch space for division.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct DivScratch {
    /// Normalized divisor buffer for Algorithm D and Burnikel-Ziegler.
    pub v_norm: ScratchBuffer,
    /// Normalized dividend buffer for Algorithm D and Burnikel-Ziegler.
    pub u_norm: ScratchBuffer,
    /// Padded divisor or quotient estimate scratch buffer.
    pub v_padded: ScratchBuffer,
    /// Low-product buffer for `Q * D_low` verification and Newton residues.
    pub q_den_low: ScratchBuffer,
    /// Divisor padding scratch buffer for guarded low products.
    pub den_pad: ScratchBuffer,
    /// Block-repair products of the divide-and-conquer recursion.
    pub recursive_product: ScratchBuffer,
    /// Normalized divisor storage retained across Newton block steps.
    pub newton_v_norm: ScratchBuffer,
    /// Normalized dividend storage retained across Newton block steps.
    pub newton_u_norm: ScratchBuffer,
    /// Current residual workspace for Newton reciprocal refinement.
    pub newton_r_cur: ScratchBuffer,
    /// Product workspace for Newton reciprocal and Karp-Markstein steps.
    pub newton_p_buf: ScratchBuffer,
    /// Correction workspace for Newton reciprocal and middle-product steps.
    pub newton_c_buf: ScratchBuffer,
    /// Scratch workspace delegated to multiplication kernels.
    pub mul_scratch: MulScratch,
    /// Reusable reciprocal or temporary remainder buffer across recursive tiers.
    pub dummy_rem: ScratchBuffer,
    /// Reusable reciprocal divisor or unrequested Burnikel quotient, in disjoint branches.
    pub dummy_quot: ScratchBuffer,
}
