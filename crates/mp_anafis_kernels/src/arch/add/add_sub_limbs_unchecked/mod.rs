//! Simultaneous fixed-width addition and subtraction kernel.

#![expect(
    unsafe_code,
    reason = "Raw limb kernels and x86-64 ADX assembly require unsafe operations"
)]

use super::ArchKernels;

mod availability;

select_arch_kernel! {
    function: add_sub_limbs_unchecked;
    surface: direct;
    backends: [
        powerpc64_p9 => all(not(miri), target_arch = "powerpc64", target_feature = "power9-vector"),
        riscv64 => all(not(miri), target_arch = "riscv64", target_pointer_width = "64"),
        loongarch64 => all(not(miri), target_arch = "loongarch64", target_pointer_width = "64"),
    ];
    x86_64: [adx];
    powerpc64: [];
    special_coverage: [
        all(target_arch = "x86_64", target_pointer_width = "64"),
    ];
}

#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(target_feature = "adx")
))]
pub use runtime_dispatch::runtime_fast_add_sub_limbs_available;

#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(target_feature = "adx")
))]
pub use self::{
    fallback::add_sub_limbs_unchecked as fallback_kernel,
    x86_64_adx::add_sub_limbs_unchecked as adx_kernel,
};

#[cfg(test)]
mod tests;
