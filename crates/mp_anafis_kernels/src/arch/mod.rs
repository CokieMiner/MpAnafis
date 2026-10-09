//! Limb-kernel facade, target selection, and CPU-feature detection.
//!
//! Domain modules (`add`, `mul`, `shift`, `div`) select a compiled backend or
//! cached runtime backend via `dispatch`. Arithmetic algorithms call
//! [`ArchKernels`] without target-specific branches.

#[macro_use]
mod dispatch;
mod add;
mod div;
mod facade;
mod mul;
mod shift;

#[cfg(not(target_pointer_width = "16"))]
use add::selected_add_sub_from_kernel;
use add::{
    add_limbs_3_unchecked, add_limbs_unchecked, add_reverse_sub_limbs_unchecked,
    add_sub_limbs_unchecked, add_two_limbs_unchecked, propagate_borrow_unchecked,
    propagate_carry_unchecked, sub_limbs_3_unchecked, sub_limbs_unchecked,
};
#[cfg(not(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
)))]
use dispatch::{AddMul2Kernel, Mul2Kernel};
use dispatch::{
    AddMulKernel, LshiftIntoKernel, LshiftKernel, MontyKernel, MontyRedc2Kernel, RshiftIntoKernel,
    RshiftKernel, SubMulKernel,
};
#[cfg(not(target_pointer_width = "16"))]
use dispatch::{LshiftOverlappingKernel, SubShiftedHighKernel};
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
))]
use dispatch::{X86Backend, selected_x86_backend, selected_x86_ifma};
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
use dispatch::{X86SimdTier, selected_x86_simd_tier};
use div::{
    MontyFixed, divrem_1_unchecked, selected_monty_redc_2_kernel, selected_monty_redc_kernel,
};
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
))]
use mul::{add_mul_2_limbs_bmi2_backend, add_mul_2_limbs_vanilla_backend};
use mul::{
    add_mul_limbs_unchecked, mul_2x2_portable_unchecked, mul_3x3_portable_unchecked,
    mul_4x4_unchecked, mul_8x8_unchecked, mul_basecase_unchecked, selected_add_mul_kernel,
    selected_sub_mul_kernel, sqr_2_unchecked, sqr_3_unchecked, sqr_4_unchecked,
    sqr_basecase_unchecked, sub_mul_limbs_unchecked,
};
#[cfg(not(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
)))]
use mul::{selected_add_mul_2_kernel, selected_mul_2_kernel};
use shift::{
    selected_lshift_into_kernel, selected_lshift_into_small_kernel, selected_lshift_kernel,
    selected_rshift_into_kernel, selected_rshift_into_small_kernel, selected_rshift_kernel,
};
#[cfg(not(target_pointer_width = "16"))]
use shift::{selected_lshift_overlapping_kernel, selected_sub_shifted_high_kernel};

#[cfg(not(target_pointer_width = "16"))]
pub use dispatch::AddSubFromKernel;
pub use facade::ArchKernels;

#[cfg(test)]
mod tests;
