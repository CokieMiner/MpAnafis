//! Architecture selection contracts and limb-product tests.

#[cfg(all(
    feature = "std",
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(miri),
    not(all(target_feature = "adx", target_feature = "bmi2")),
))]
use super::{X86Backend, selected_x86_backend, selected_x86_ifma};
#[cfg(all(
    feature = "std",
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(miri),
))]
use super::{X86SimdTier, selected_x86_simd_tier};

mod limb_product;
#[cfg(all(
    feature = "std",
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(miri),
))]
mod runtime;
