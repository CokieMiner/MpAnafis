//! Additive, subtractive, butterfly, and carry/borrow propagation kernels.

#[cfg(not(target_pointer_width = "16"))]
use super::AddSubFromKernel;
use super::ArchKernels;
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(target_feature = "adx")
))]
use super::{X86Backend, selected_x86_backend};

mod add_limbs_3_unchecked;
mod add_limbs_unchecked;
mod add_reverse_sub_limbs_unchecked;
#[cfg(not(target_pointer_width = "16"))]
mod add_sub_from_limbs_unchecked;
mod add_sub_limbs_unchecked;
mod add_two_limbs_unchecked;
mod propagate_borrow_unchecked;
mod propagate_carry_unchecked;
mod sub_limbs_3_unchecked;
mod sub_limbs_unchecked;

pub use add_limbs_3_unchecked::add_limbs_3_unchecked;
pub use add_limbs_unchecked::add_limbs_unchecked;
pub use add_reverse_sub_limbs_unchecked::add_reverse_sub_limbs_unchecked;
#[cfg(not(target_pointer_width = "16"))]
pub use add_sub_from_limbs_unchecked::selected_add_sub_from_kernel;
pub use add_sub_limbs_unchecked::add_sub_limbs_unchecked;
pub use add_two_limbs_unchecked::add_two_limbs_unchecked;
pub use propagate_borrow_unchecked::propagate_borrow_unchecked;
pub use propagate_carry_unchecked::propagate_carry_unchecked;
pub use sub_limbs_3_unchecked::sub_limbs_3_unchecked;
pub use sub_limbs_unchecked::sub_limbs_unchecked;
