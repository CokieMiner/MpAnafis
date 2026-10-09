//! Shared-source arithmetic contracts and the four-lane carry model.

use super::AddSubFromKernel;
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(target_feature = "adx")
))]
use super::fallback;
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
use super::x86_64_adx;

mod contracts;
mod prefix;
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
mod vector;
