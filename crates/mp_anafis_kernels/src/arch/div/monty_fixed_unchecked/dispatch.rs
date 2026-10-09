//! Compile-time and runtime CPU-feature dispatch for fixed-width (`N = 2, 3, 4`)
//! Montgomery multiplication and squaring kernels.

use core_anafis::Limb;

#[cfg(all(not(miri), target_arch = "aarch64", target_pointer_width = "64"))]
use super::AArch64MontyFixed;
#[cfg(all(
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(feature = "std", all(target_feature = "adx", target_feature = "bmi2"))
))]
use super::AdxMontyFixed;
#[cfg(all(
    not(miri),
    target_arch = "arm",
    target_feature = "v6",
    not(target_feature = "thumb-mode")
))]
use super::ArmMontyFixed;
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
use super::FallbackMontyFixed;
#[cfg(all(not(miri), target_arch = "loongarch64", target_pointer_width = "64"))]
use super::LoongArch64MontyFixed;
#[cfg(all(not(miri), target_arch = "powerpc64", target_feature = "power9-vector"))]
use super::Power9MontyFixed;
#[cfg(all(
    not(miri),
    target_arch = "riscv64",
    target_pointer_width = "64",
    target_feature = "m"
))]
use super::Riscv64MontyFixed;
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
))]
use super::{X86Backend, selected_x86_backend};

/// Architecture-selected fixed-width (`N = 2, 3, 4`) Montgomery kernel namespace.
pub struct MontyFixed;

macro_rules! dispatch_monty_fixed {
    (mul $fn_name:ident, $n:literal) => {
        #[inline]
        #[must_use]
        pub unsafe fn $fn_name(
            a: &[Limb; $n],
            b: &[Limb; $n],
            m: &[Limb; $n],
            m_inv: Limb,
        ) -> [Limb; $n] {
            #[cfg(all(
                not(miri),
                target_arch = "x86_64",
                target_pointer_width = "64",
                target_feature = "adx",
                target_feature = "bmi2"
            ))]
            {
                // SAFETY: compile-time target features prove ADX + BMI2; caller holds domain preconditions.
                unsafe { AdxMontyFixed::$fn_name(a, b, m, m_inv) }
            }
            #[cfg(all(
                feature = "std",
                not(miri),
                target_arch = "x86_64",
                target_pointer_width = "64",
                not(all(target_feature = "adx", target_feature = "bmi2"))
            ))]
            {
                if selected_x86_backend() == X86Backend::AdxBmi2 {
                    // SAFETY: runtime detection proved ADX + BMI2; caller holds domain preconditions.
                    unsafe { AdxMontyFixed::$fn_name(a, b, m, m_inv) }
                } else {
                    // SAFETY: caller holds domain preconditions.
                    unsafe { FallbackMontyFixed::$fn_name(a, b, m, m_inv) }
                }
            }
            #[cfg(all(not(miri), target_arch = "aarch64", target_pointer_width = "64"))]
            {
                // SAFETY: AArch64 baseline provides mul/umulh/adds/adcs/csel; caller holds domain preconditions.
                unsafe { AArch64MontyFixed::$fn_name(a, b, m, m_inv) }
            }
            #[cfg(all(not(miri), target_arch = "powerpc64", target_feature = "power9-vector"))]
            {
                // SAFETY: target feature proves Power ISA 3.0 (`maddld`/`maddhdu`); caller holds domain preconditions.
                unsafe { Power9MontyFixed::$fn_name(a, b, m, m_inv) }
            }
            #[cfg(all(
                not(miri),
                target_arch = "riscv64",
                target_pointer_width = "64",
                target_feature = "m"
            ))]
            {
                // SAFETY: target feature proves RV64M (`mul`/`mulhu`); caller holds domain preconditions.
                unsafe { Riscv64MontyFixed::$fn_name(a, b, m, m_inv) }
            }
            #[cfg(all(not(miri), target_arch = "loongarch64", target_pointer_width = "64"))]
            {
                // SAFETY: LoongArch64 baseline provides mul.d/mulh.du/maskeqz; caller holds domain preconditions.
                unsafe { LoongArch64MontyFixed::$fn_name(a, b, m, m_inv) }
            }
            #[cfg(all(
                not(miri),
                target_arch = "arm",
                target_feature = "v6",
                not(target_feature = "thumb-mode")
            ))]
            {
                // SAFETY: ARMv6+ non-Thumb provides `umaal`; caller holds domain preconditions.
                unsafe { ArmMontyFixed::$fn_name(a, b, m, m_inv) }
            }
            #[cfg(not(any(
                all(
                    not(miri),
                    target_arch = "x86_64",
                    target_pointer_width = "64",
                    any(feature = "std", all(target_feature = "adx", target_feature = "bmi2"))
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
            {
                // SAFETY: caller holds domain preconditions.
                unsafe { FallbackMontyFixed::$fn_name(a, b, m, m_inv) }
            }
        }
    };
    (sqr $fn_name:ident, $n:literal) => {
        #[inline]
        #[must_use]
        pub unsafe fn $fn_name(a: &[Limb; $n], m: &[Limb; $n], m_inv: Limb) -> [Limb; $n] {
            #[cfg(all(
                not(miri),
                target_arch = "x86_64",
                target_pointer_width = "64",
                target_feature = "adx",
                target_feature = "bmi2"
            ))]
            {
                // SAFETY: compile-time target features prove ADX + BMI2; caller holds domain preconditions.
                unsafe { AdxMontyFixed::$fn_name(a, m, m_inv) }
            }
            #[cfg(all(
                feature = "std",
                not(miri),
                target_arch = "x86_64",
                target_pointer_width = "64",
                not(all(target_feature = "adx", target_feature = "bmi2"))
            ))]
            {
                if selected_x86_backend() == X86Backend::AdxBmi2 {
                    // SAFETY: runtime detection proved ADX + BMI2; caller holds domain preconditions.
                    unsafe { AdxMontyFixed::$fn_name(a, m, m_inv) }
                } else {
                    // SAFETY: caller holds domain preconditions.
                    unsafe { FallbackMontyFixed::$fn_name(a, m, m_inv) }
                }
            }
            #[cfg(all(not(miri), target_arch = "aarch64", target_pointer_width = "64"))]
            {
                // SAFETY: AArch64 baseline provides mul/umulh/adds/adcs/csel; caller holds domain preconditions.
                unsafe { AArch64MontyFixed::$fn_name(a, m, m_inv) }
            }
            #[cfg(all(not(miri), target_arch = "powerpc64", target_feature = "power9-vector"))]
            {
                // SAFETY: target feature proves Power ISA 3.0 (`maddld`/`maddhdu`); caller holds domain preconditions.
                unsafe { Power9MontyFixed::$fn_name(a, m, m_inv) }
            }
            #[cfg(all(
                not(miri),
                target_arch = "riscv64",
                target_pointer_width = "64",
                target_feature = "m"
            ))]
            {
                // SAFETY: target feature proves RV64M (`mul`/`mulhu`); caller holds domain preconditions.
                unsafe { Riscv64MontyFixed::$fn_name(a, m, m_inv) }
            }
            #[cfg(all(not(miri), target_arch = "loongarch64", target_pointer_width = "64"))]
            {
                // SAFETY: LoongArch64 baseline provides mul.d/mulh.du/maskeqz; caller holds domain preconditions.
                unsafe { LoongArch64MontyFixed::$fn_name(a, m, m_inv) }
            }
            #[cfg(all(
                not(miri),
                target_arch = "arm",
                target_feature = "v6",
                not(target_feature = "thumb-mode")
            ))]
            {
                // SAFETY: ARMv6+ non-Thumb provides `umaal`; caller holds domain preconditions.
                unsafe { ArmMontyFixed::$fn_name(a, m, m_inv) }
            }
            #[cfg(not(any(
                all(
                    not(miri),
                    target_arch = "x86_64",
                    target_pointer_width = "64",
                    any(feature = "std", all(target_feature = "adx", target_feature = "bmi2"))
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
            {
                // SAFETY: caller holds domain preconditions.
                unsafe { FallbackMontyFixed::$fn_name(a, m, m_inv) }
            }
        }
    };
}

impl MontyFixed {
    dispatch_monty_fixed!(mul mul_2_unchecked, 2);
    dispatch_monty_fixed!(sqr sqr_2_unchecked, 2);
    dispatch_monty_fixed!(mul mul_3_unchecked, 3);
    dispatch_monty_fixed!(sqr sqr_3_unchecked, 3);
    dispatch_monty_fixed!(mul mul_4_unchecked, 4);
    dispatch_monty_fixed!(sqr sqr_4_unchecked, 4);
}
