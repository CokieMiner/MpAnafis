//! Target-selection macros, cached x86-64 feature detection, and kernel pointer signatures.

#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
mod runtime;
#[macro_use]
mod selection;
mod signatures;

#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
))]
pub use runtime::{X86Backend, selected_x86_backend, selected_x86_ifma};
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
pub use runtime::{X86SimdTier, selected_x86_simd_tier};
#[cfg(not(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
)))]
pub use signatures::{AddMul2Kernel, Mul2Kernel};
pub use signatures::{
    AddMulKernel, LshiftIntoKernel, LshiftKernel, MontyKernel, MontyRedc2Kernel, RshiftIntoKernel,
    RshiftKernel, SubMulKernel,
};
#[cfg(not(target_pointer_width = "16"))]
pub use signatures::{AddSubFromKernel, LshiftOverlappingKernel, SubShiftedHighKernel};
