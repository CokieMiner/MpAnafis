//! Single-limb division and Montgomery reduction step kernels.

#[cfg(not(any(
    all(
        not(miri),
        target_arch = "x86_64",
        target_pointer_width = "64",
        target_feature = "adx",
        target_feature = "bmi2"
    ),
    all(not(miri), target_arch = "aarch64", target_pointer_width = "64"),
    all(not(miri), target_arch = "powerpc64", target_feature = "power9-vector"),
    all(
        not(miri),
        target_arch = "riscv64",
        target_pointer_width = "64",
        target_feature = "m"
    ),
    all(not(miri), target_arch = "loongarch64", target_pointer_width = "64"),
    all(
        not(miri),
        target_arch = "arm",
        target_feature = "v6",
        not(target_feature = "thumb-mode")
    )
)))]
use super::ArchKernels;
#[cfg(not(all(
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(feature = "std", all(target_feature = "adx", target_feature = "bmi2"))
)))]
use super::selected_add_mul_2_kernel;
use super::{MontyKernel, MontyRedc2Kernel};
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
))]
use super::{
    X86Backend, add_mul_2_limbs_bmi2_backend, add_mul_2_limbs_vanilla_backend, selected_x86_backend,
};

mod divrem_1_unchecked;
mod monty_fixed_unchecked;
mod monty_redc_2_unchecked;
mod monty_redc_unchecked;

pub use divrem_1_unchecked::divrem_1_unchecked;
pub use monty_fixed_unchecked::MontyFixed;
pub use monty_redc_2_unchecked::selected_monty_redc_2_kernel;
pub use monty_redc_unchecked::selected_monty_redc_kernel;
