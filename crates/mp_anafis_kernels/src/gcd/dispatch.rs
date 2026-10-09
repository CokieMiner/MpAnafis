//! Zero-sized GCD dispatch contract and structural algorithm bounds.
//!
//! Empirical crossover thresholds live outside `mp_anafis_kernels` and are
//! supplied through a zero-sized implementation of [`GcdDispatch`], folding
//! tier checks to compile-time constants while keeping the kernel crate pure.

use crate::div::DivDispatch;

/// Namespace for slice-based GCD, Lehmer, half-GCD, Jacobi, and extended
/// Euclidean routines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Gcd;

impl Gcd {
    /// Narrowest divisor for which a Lehmer transition can be simulated.
    ///
    /// Top-limb extraction reads two divisor limbs. This representation
    /// bound is fixed and excluded from empirical tuning.
    pub const LEHMER_MIN_LIMBS: usize = 2;

    /// Bit-width gap at which single-limb binary GCD and Jacobi perform one
    /// initial hardware remainder before entering the shift-subtract loop.
    pub const BINARY_EUCLID_DIVISION_SHIFT: u32 = 16;
}

/// Zero-sized dispatch policy supplied by callers for GCD, half-GCD, Jacobi,
/// and extended Euclidean tiers.
pub trait GcdDispatch: DivDispatch {
    /// Minimum smaller-operand width at which production GCD and Jacobi enter
    /// recursive half-GCD instead of staying in Lehmer reduction.
    const HGCD_CROSSOVER_THRESHOLD: usize;
    /// Minimum divisor width at which extended Euclid enters retained-matrix
    /// half-GCD blocks.
    const EXTENDED_HGCD_CROSSOVER_THRESHOLD: usize;
    /// Minimum block width (in limbs) for recursive half-GCD splitting.
    const HGCD_BLOCK_THRESHOLD: usize = 24;
    /// Minimum entry width (in limbs) for seven-product Bodrato-Strassen
    /// 2x2 half-GCD matrix multiplication.
    const HGCD_MATRIX_STRASSEN_THRESHOLD: usize = 64;
    /// Minimum cofactor width (in limbs) at which extended Euclid activates
    /// retained-matrix half-GCD blocks.
    const EXTENDED_GCD_WIDE_THRESHOLD: usize = 48;
    /// Minimum cofactor width (in limbs) before extended Euclid batches the
    /// remaining narrow remainder subproblem recursively.
    const EXTENDED_GCD_COFACTOR_BATCH_MIN_LIMBS: usize = 128;
    /// Minimum cofactor-to-remainder width ratio triggering recursive batching
    /// in extended Euclid.
    const EXTENDED_GCD_COFACTOR_BATCH_RATIO: usize = 2;
    /// Maximum equal-width operand length (in limbs) using the fused two-stream
    /// Lehmer matrix update pass rather than two separate `sub_mul` passes.
    const LEHMER_FUSED_UPDATE_MAX_LIMBS: usize = 7;
    /// Minimum divisor width (in limbs) at which Lehmer simulation switches
    /// from single-limb to double-limb leading windows.
    const WIDE_LEHMER_THRESHOLD: usize = 178;
    /// Minimum operand width (in limbs) at which single-limb Lehmer simulation
    /// selects branchless quotient peeling.
    const LEHMER_BRANCHLESS_THRESHOLD: usize = 64;
    /// Minimum dividend width (in limbs) at which odd-scalar GCD tries the
    /// blocked scalar remainder kernel before radix-inverse cancellation.
    const GCD_SCALAR_BLOCK_THRESHOLD: usize = 16;
}
