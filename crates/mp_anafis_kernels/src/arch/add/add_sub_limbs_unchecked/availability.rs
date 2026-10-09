//! Selected add/subtract carry-chain capability.

use super::ArchKernels;
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(target_feature = "adx")
))]
use super::runtime_fast_add_sub_limbs_available;

#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(target_feature = "adx")
))]
impl ArchKernels {
    /// Returns whether the selected backend has independent carry chains.
    #[must_use]
    #[inline]
    pub fn fast_add_sub_limbs_available() -> bool {
        runtime_fast_add_sub_limbs_available()
    }
}

#[cfg(not(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(target_feature = "adx")
)))]
impl ArchKernels {
    /// Returns whether the selected backend has independent carry chains.
    #[must_use]
    #[inline]
    pub const fn fast_add_sub_limbs_available() -> bool {
        cfg!(any(
            all(
                not(miri),
                target_arch = "x86_64",
                target_pointer_width = "64",
                target_feature = "adx"
            ),
            all(
                not(miri),
                target_arch = "powerpc64",
                target_feature = "power9-vector"
            ),
            all(
                not(miri),
                target_arch = "riscv64",
                target_pointer_width = "64"
            ),
            all(
                not(miri),
                target_arch = "loongarch64",
                target_pointer_width = "64"
            ),
        ))
    }
}
