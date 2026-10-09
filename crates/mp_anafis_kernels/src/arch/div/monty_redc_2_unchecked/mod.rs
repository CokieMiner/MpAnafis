//! Two-limb Montgomery REDC (`redc_2`) step kernels.
//!
//! Cancels two low limbs per pass by accumulating `m[0..len] * (q0 + q1 * B)`
//! and the deferred carry bit `pending` at weight `B^len` into `dst[0..len + 2]`,
//! returning the carry bit out of `dst[len + 1]`.

#![expect(
    unsafe_code,
    reason = "Hardware inline assembly and raw pointer manipulation require unsafe code"
)]

#[cfg(not(all(
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(feature = "std", all(target_feature = "adx", target_feature = "bmi2"))
)))]
use super::selected_add_mul_2_kernel;
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
))]
use super::{add_mul_2_limbs_bmi2_backend, add_mul_2_limbs_vanilla_backend};

select_arch_kernel! {
    function: monty_redc_2_step_unchecked;
    kernel: MontyRedc2Kernel;
    selector: selected_monty_redc_2_kernel;
    surface: selector;
    backends: [];
    x86_64: [fallback, bmi2, adx_bmi2];
    powerpc64: [];
    special_coverage: [
        all(target_arch = "x86_64", target_pointer_width = "64"),
    ];
}

#[cfg(test)]
mod tests;
