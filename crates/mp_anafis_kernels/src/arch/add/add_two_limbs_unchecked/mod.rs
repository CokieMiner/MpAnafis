//! Two independent same-width addition kernels.

#![expect(
    unsafe_code,
    reason = "Raw limb kernels and x86-64 ADX assembly require unsafe operations"
)]

select_arch_kernel! {
    function: add_two_limbs_unchecked;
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

#[cfg(test)]
mod tests;
