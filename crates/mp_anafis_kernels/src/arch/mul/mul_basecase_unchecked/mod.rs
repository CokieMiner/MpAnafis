//! Architecture-selected complete schoolbook multiplication kernel.
//!
//! Runtime-selected x86-64 builds dispatch once for the whole quadratic
//! product, keeping both initialization and accumulation as direct calls
//! inside the selected backend.

#![expect(
    unsafe_code,
    reason = "The kernel operates on caller-validated raw product spans"
)]

select_arch_kernel! {
    function: mul_basecase_unchecked;
    surface: composite;
    x86_64: [bmi2, adx_bmi2];
}

#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
))]
pub use self::{
    portable::{mul_4x4_portable_unchecked, mul_8x8_portable_unchecked},
    x86_64_adx::{
        mul_4x4_adx_unchecked as mul_4x4_adx, mul_8x8_adx_unchecked as mul_8x8_adx,
        mul_basecase_adx_bmi2, mul_basecase_ifma,
    },
};

#[cfg(test)]
mod tests;
