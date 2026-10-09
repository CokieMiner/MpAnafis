//! Simultaneous addition and reverse-subtraction kernel.
//!
//! With base `B = 2^LIMB_BITS`, the outputs satisfy
//! `sum_new + carry * B^len = sum_old + difference_old` and
//! `difference_new - borrow * B^len = difference_old - sum_old`.
//! Both returned flags are binary.

#![expect(
    unsafe_code,
    reason = "Raw limb kernels and x86-64 ADX assembly require unsafe operations"
)]

select_arch_kernel! {
    function: add_reverse_sub_limbs_unchecked;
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
