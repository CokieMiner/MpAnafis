//! Write-only dual-row multiplication kernels for basecase initialization.

#![expect(
    unsafe_code,
    reason = "The kernels use raw pointers and inline assembly after callers validate their buffers"
)]

select_arch_kernel! {
    function: mul_2_limbs_unchecked;
    kernel: Mul2Kernel;
    selector: selected_mul_2_kernel;
    surface: provider;
    backends: [
        x86 => all(not(miri), target_arch = "x86", target_pointer_width = "32"),
        aarch64 => all(not(miri), target_arch = "aarch64", target_pointer_width = "64"),
        arm => all(not(miri), target_arch = "arm", target_feature = "v6", not(target_feature = "thumb-mode")),
        riscv64 => all(not(miri), target_arch = "riscv64", target_pointer_width = "64", target_feature = "m"),
        s390x => all(not(miri), target_arch = "s390x", target_pointer_width = "64"),
    ];
    x86_64: [bmi2];
    powerpc64: [baseline];
    special_coverage: [
        all(target_arch = "x86_64", target_pointer_width = "64"),
        all(target_arch = "powerpc64", target_pointer_width = "64"),
    ];
    runtime_backends: [
        mul_2_limbs_vanilla_backend => x86_64,
        mul_2_limbs_bmi2_backend => x86_64_bmi2,
    ];
}

#[cfg(all(
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_feature = "adx",
    target_feature = "bmi2"
))]
pub use x86_64_bmi2::mul_2_limbs_unchecked as mul_2_limbs_bmi2_backend;

#[cfg(test)]
mod tests;
