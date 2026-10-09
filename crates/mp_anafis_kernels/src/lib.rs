//! Pure slice-based multi-precision arithmetic kernels and algorithm tiers.
//!
//! `mp_anafis_kernels` provides low-level limb kernels (`arch`, `add`), reusable
//! limb scratch storage (`scratch`), and raw slice algorithm tiers (`&[Limb]`
//! / `&mut [Limb]`) for `mp_anafis` and `mp-tune`.
//! Higher-level integer types, precision policies, errors, threshold profiles,
//! and tier dispatch live in `mp_anafis`.

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(
    any(target_arch = "mips", target_arch = "mips64"),
    feature(asm_experimental_arch)
)]

extern crate alloc;

mod add;
mod arch;
mod convert;
mod div;
mod gcd;
mod modular;
mod mul;
mod scratch;

pub use add::Addition;
#[cfg(not(target_pointer_width = "16"))]
pub use arch::AddSubFromKernel;
pub use arch::ArchKernels;
pub use convert::{Convert, ConvertDispatch, FormatCache, RadixParameters, RadixParseStatus};
pub use div::{
    CompleteDivisionMode, DivDispatch, DivScratch, Division, DivisionAttempt, DivisionMode,
    PreparedDivisor, QuotientAccuracy, QuotientAndRemainder, QuotientDivisionMode, QuotientOnly,
    RemainderCertificate, RemainderOnly, TruncatedPrefix,
};
pub use gcd::{Gcd, GcdDispatch, HgcdMatrix, HgcdWorkspace};
pub use modular::{
    BarrettDomain, BarrettScratch, InlineMontgomery, LimbMontgomery, Modular, ModularDispatch,
    MontgomeryDomain, MontgomeryScratch, SlidingWindowPlan,
};
pub use mul::{
    HighProduct, Karatsuba, LimbOutput, Lopsided, LowProduct, MulDispatch, MulScratch, MulShape,
    Schoolbook, TOOM8_BALANCED_PARTS, TOOM8_HALF_LARGE_PARTS, TOOM8_HALF_SMALL_PARTS, TierCeiling,
    Toom3, Toom4, Toom6, Toom8, Toom32, Toom43, Widths,
};
#[cfg(not(target_pointer_width = "16"))]
pub use mul::{Ssa, SsaMultiplicationPlan, SsaSquaringPlan, TransformChoice};
pub use scratch::{LimbSink, ScratchBuffer};

#[cfg(test)]
mod tests;
