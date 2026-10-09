//! Public architecture-neutral [`ArchKernels`] facade.

use super::{
    MontyFixed, add_limbs_3_unchecked, add_limbs_unchecked, add_mul_limbs_unchecked,
    add_reverse_sub_limbs_unchecked, add_sub_limbs_unchecked, add_two_limbs_unchecked,
    divrem_1_unchecked, mul_2x2_portable_unchecked, mul_3x3_portable_unchecked, mul_4x4_unchecked,
    mul_8x8_unchecked, mul_basecase_unchecked, propagate_borrow_unchecked,
    propagate_carry_unchecked, selected_add_mul_kernel, selected_lshift_into_kernel,
    selected_lshift_into_small_kernel, selected_lshift_kernel, selected_monty_redc_2_kernel,
    selected_monty_redc_kernel, selected_rshift_into_kernel, selected_rshift_into_small_kernel,
    selected_rshift_kernel, selected_sub_mul_kernel, sqr_2_unchecked, sqr_3_unchecked,
    sqr_4_unchecked, sqr_basecase_unchecked, sub_limbs_3_unchecked, sub_limbs_unchecked,
    sub_mul_limbs_unchecked,
};
#[cfg(not(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
)))]
use super::{selected_add_mul_2_kernel, selected_mul_2_kernel};
#[cfg(not(target_pointer_width = "16"))]
use super::{
    selected_add_sub_from_kernel, selected_lshift_overlapping_kernel,
    selected_sub_shifted_high_kernel,
};

mod arithmetic;
mod shifts;

pub use arithmetic::ArchKernels;
