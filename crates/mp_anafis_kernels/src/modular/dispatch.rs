//! Zero-sized modular dispatch contract and structural algorithm bounds.
//!
//! Empirical modular crossover thresholds live outside `mp_anafis_kernels` and
//! are supplied through a zero-sized implementation of [`ModularDispatch`].

use crate::gcd::GcdDispatch;

/// Namespace for slice-based modular arithmetic, reduction, and exponentiation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Modular;

impl Modular {
    /// Maximum supported sliding-window width in bits; smaller than the
    /// narrowest supported limb width (`16` bits).
    pub const MAX_WINDOW: usize = 6;

    /// Number of cached odd powers (`a, a^3, ..., a^(2^MAX_WINDOW - 1)`).
    pub const ODD_POWER_CAPACITY: usize = 1 << (Self::MAX_WINDOW - 1);

    /// Fixed compile-time inline Montgomery width ceiling, matching the
    /// workspace's inline limb width.
    pub const INLINE_LIMBS: usize = 4;
}

/// Zero-sized dispatch policy supplied by callers for modular exponentiation
/// and Montgomery/Barrett reduction tiers.
pub trait ModularDispatch: GcdDispatch {
    /// Modulus limb width below which odd modular exponentiation selects
    /// Montgomery reduction rather than Barrett reduction.
    const MONTGOMERY_POW_MOD_THRESHOLD: usize;

    /// Maximum odd modulus width (in limbs) using scalar/CIOS Montgomery
    /// reduction rather than radix-inverse product reduction.
    const MONTGOMERY_CIOS_MAX_LIMBS: usize = 32;
}
