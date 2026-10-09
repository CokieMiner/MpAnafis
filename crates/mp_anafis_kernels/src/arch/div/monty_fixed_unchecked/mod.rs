//! Fixed-width (`N = 2, 3, 4`) register-resident Montgomery multiplication and squaring kernels.

#![expect(
    unsafe_code,
    reason = "Hardware inline assembly and fixed-width pointer reads require unsafe code"
)]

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
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
))]
use super::{X86Backend, selected_x86_backend};

#[cfg(all(not(miri), target_arch = "aarch64", target_pointer_width = "64"))]
mod aarch64;
#[cfg(all(
    not(miri),
    target_arch = "arm",
    target_feature = "v6",
    not(target_feature = "thumb-mode")
))]
mod arm;
mod dispatch;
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
mod fallback;
#[cfg(all(not(miri), target_arch = "loongarch64", target_pointer_width = "64"))]
mod loongarch64;
#[cfg(all(not(miri), target_arch = "powerpc64", target_feature = "power9-vector"))]
mod powerpc64_p9;
#[cfg(all(
    not(miri),
    target_arch = "riscv64",
    target_pointer_width = "64",
    target_feature = "m"
))]
mod riscv64;
#[cfg(all(
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(feature = "std", all(target_feature = "adx", target_feature = "bmi2"))
))]
mod x86_64_adx;

#[cfg(all(not(miri), target_arch = "aarch64", target_pointer_width = "64"))]
use aarch64::AArch64MontyFixed;
#[cfg(all(
    not(miri),
    target_arch = "arm",
    target_feature = "v6",
    not(target_feature = "thumb-mode")
))]
use arm::ArmMontyFixed;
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
use fallback::FallbackMontyFixed;
#[cfg(all(not(miri), target_arch = "loongarch64", target_pointer_width = "64"))]
use loongarch64::LoongArch64MontyFixed;
#[cfg(all(not(miri), target_arch = "powerpc64", target_feature = "power9-vector"))]
use powerpc64_p9::Power9MontyFixed;
#[cfg(all(
    not(miri),
    target_arch = "riscv64",
    target_pointer_width = "64",
    target_feature = "m"
))]
use riscv64::Riscv64MontyFixed;
#[cfg(all(
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(feature = "std", all(target_feature = "adx", target_feature = "bmi2"))
))]
use x86_64_adx::AdxMontyFixed;

pub use dispatch::MontyFixed;

#[cfg(test)]
mod tests;
