//! Complete products, fixed geometries, and specialized row contracts.

#[cfg(all(
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(feature = "std", all(target_feature = "adx", target_feature = "bmi2"))
))]
use super::x86_64_adx;
use super::{mul_4x4_unchecked, mul_8x8_unchecked, portable};

mod fixed;
mod products;
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
))]
mod rows;
