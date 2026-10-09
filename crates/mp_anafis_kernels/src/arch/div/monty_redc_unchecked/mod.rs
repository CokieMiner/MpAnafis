//! Coarsely Integrated Operand Scanning (CIOS) Montgomery reduction kernels.

#![expect(
    unsafe_code,
    reason = "Hardware inline assembly and raw pointer manipulation require unsafe code"
)]

select_arch_kernel! {
    function: monty_redc_step_unchecked;
    kernel: MontyKernel;
    selector: selected_monty_redc_kernel;
    surface: selector;
    backends: [
        aarch64 => all(not(miri), target_arch = "aarch64", target_pointer_width = "64"),
        arm => all(not(miri), target_arch = "arm", target_feature = "v6", not(target_feature = "thumb-mode")),
        loongarch64 => all(not(miri), target_arch = "loongarch64", target_pointer_width = "64"),
        riscv64 => all(not(miri), target_arch = "riscv64", target_pointer_width = "64", target_feature = "m"),
        s390x => all(not(miri), target_arch = "s390x"),
    ];
    x86_64: [fallback, bmi2, adx_bmi2];
    powerpc64: [baseline];
    special_coverage: [
        all(target_arch = "x86_64", target_pointer_width = "64"),
        target_arch = "powerpc64",
    ];
}

#[cfg(test)]
mod tests;
