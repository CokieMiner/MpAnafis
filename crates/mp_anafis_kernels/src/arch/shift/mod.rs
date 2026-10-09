//! Bit-shift and shifted-high subtraction kernels.

use super::{LshiftIntoKernel, LshiftKernel, RshiftIntoKernel, RshiftKernel};
#[cfg(not(target_pointer_width = "16"))]
use super::{LshiftOverlappingKernel, SubShiftedHighKernel};
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(target_feature = "bmi2")
))]
use super::{X86Backend, selected_x86_backend};
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
use super::{X86SimdTier, selected_x86_simd_tier};

mod lshift_into_unchecked;
#[cfg(not(target_pointer_width = "16"))]
mod lshift_overlapping_unchecked;
mod lshift_unchecked;
mod rshift_into_unchecked;
mod rshift_unchecked;
#[cfg(not(target_pointer_width = "16"))]
mod sub_shifted_high_limbs_unchecked;

pub use lshift_into_unchecked::{selected_lshift_into_kernel, selected_lshift_into_small_kernel};
#[cfg(not(target_pointer_width = "16"))]
pub use lshift_overlapping_unchecked::selected_lshift_overlapping_kernel;
pub use lshift_unchecked::selected_lshift_kernel;
pub use rshift_into_unchecked::{selected_rshift_into_kernel, selected_rshift_into_small_kernel};
pub use rshift_unchecked::selected_rshift_kernel;
#[cfg(not(target_pointer_width = "16"))]
pub use sub_shifted_high_limbs_unchecked::selected_sub_shifted_high_kernel;
