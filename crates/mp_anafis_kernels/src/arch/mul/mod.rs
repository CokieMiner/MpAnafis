//! Row-multiplication, multiply-subtract, IFMA, and complete basecase kernels.

#[cfg(not(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
)))]
use super::{AddMul2Kernel, Mul2Kernel};
use super::{AddMulKernel, ArchKernels, SubMulKernel};
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
))]
use super::{X86Backend, selected_x86_backend, selected_x86_ifma};

mod add_mul_2_limbs_unchecked;
mod add_mul_limbs_unchecked;
mod mul_2_limbs_unchecked;
mod mul_basecase_unchecked;
mod sqr_basecase_unchecked;
mod sub_mul_limbs_unchecked;
#[cfg(all(
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(
        all(
            target_feature = "adx",
            target_feature = "bmi2",
            target_feature = "avx512ifma",
            target_feature = "avx512f"
        ),
        all(
            feature = "std",
            not(all(target_feature = "adx", target_feature = "bmi2"))
        )
    )
))]
mod x86_64_ifma;

#[cfg(all(
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(feature = "std", all(target_feature = "adx", target_feature = "bmi2"))
))]
use add_mul_limbs_unchecked::add_mul_limbs_adx_backend;
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
))]
use add_mul_limbs_unchecked::{add_mul_limbs_bmi2_backend, add_mul_limbs_vanilla_backend};
#[cfg(all(
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(feature = "std", all(target_feature = "adx", target_feature = "bmi2"))
))]
use mul_2_limbs_unchecked::mul_2_limbs_bmi2_backend;
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
))]
use mul_2_limbs_unchecked::mul_2_limbs_vanilla_backend;
#[cfg(all(
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(
        all(
            target_feature = "adx",
            target_feature = "bmi2",
            target_feature = "avx512ifma",
            target_feature = "avx512f"
        ),
        all(
            feature = "std",
            not(all(target_feature = "adx", target_feature = "bmi2"))
        )
    )
))]
use x86_64_ifma::{IFMA_MAX_LIMBS, IFMA_MUL_MIN_LIMBS, mul_block_ifma};
#[cfg(all(
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(
        all(
            target_feature = "adx",
            target_feature = "bmi2",
            target_feature = "avx512ifma",
            target_feature = "avx512f"
        ),
        all(feature = "std", not(target_feature = "bmi2"))
    )
))]
use x86_64_ifma::{IFMA_SQR_MIN_LIMBS, sqr_block_ifma};

#[cfg(not(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
)))]
pub use add_mul_2_limbs_unchecked::selected_add_mul_2_kernel;
#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
))]
pub use add_mul_2_limbs_unchecked::{
    add_mul_2_limbs_bmi2_backend, add_mul_2_limbs_vanilla_backend,
};
pub use add_mul_limbs_unchecked::{add_mul_limbs_unchecked, selected_add_mul_kernel};
#[cfg(not(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
)))]
pub use mul_2_limbs_unchecked::selected_mul_2_kernel;
pub use mul_basecase_unchecked::{
    mul_2x2_portable_unchecked, mul_3x3_portable_unchecked, mul_4x4_unchecked, mul_8x8_unchecked,
    mul_basecase_unchecked,
};
pub use sqr_basecase_unchecked::{
    sqr_2_unchecked, sqr_3_unchecked, sqr_4_unchecked, sqr_basecase_unchecked,
};
pub use sub_mul_limbs_unchecked::{selected_sub_mul_kernel, sub_mul_limbs_unchecked};
