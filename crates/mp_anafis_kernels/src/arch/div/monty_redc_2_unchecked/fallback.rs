//! Multi-architecture two-limb Montgomery REDC (`redc_2`) step kernel backed by
//! the architecture-selected `add_mul_2_limbs_unchecked` kernel.
//!
//! Automatically accelerates `redc_2` with hand-tuned assembly on `AArch64`, ARM,
//! PowerPC (32/64 + POWER9), RISC-V (32/64), `LoongArch` (32/64), MIPS (32/64),
//! s390x, x86, and baseline/BMI2 x86-64, falling back to the portable dual-row
//! loop on 16-bit, WebAssembly, Thumbv6m, and Miri.

use core_anafis::Limb;

#[cfg(all(
    feature = "std",
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    not(all(target_feature = "adx", target_feature = "bmi2"))
))]
use super::add_mul_2_limbs_vanilla_backend;
#[cfg(not(all(
    not(miri),
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(feature = "std", all(target_feature = "adx", target_feature = "bmi2"))
)))]
use super::selected_add_mul_2_kernel;

/// Adds `m[0..len] * (q0 + q1 * B) + pending * B^len` into `dst[0..len + 2]`
/// and returns the resulting carry bit out of `dst[len + 1]`.
///
/// # Safety
///
/// - `len >= 2`, `pending <= 1`.
/// - `dst` must cover `len + 2` aligned, initialized, writable limbs within `isize::MAX` bytes.
/// - `m` must cover `len` aligned, initialized limbs disjoint from `dst`.
#[expect(
    clippy::inline_always,
    reason = "Forwards straight to the architecture-selected dual-row multiply-add kernel"
)]
#[inline(always)]
pub unsafe fn monty_redc_2_step_unchecked(
    dst: *mut Limb,
    m: *const Limb,
    len: usize,
    q0: Limb,
    q1: Limb,
    pending: Limb,
) -> Limb {
    debug_assert!(len >= 2, "two-limb REDC requires len >= 2");
    debug_assert!(pending <= 1, "deferred REDC carry is binary");
    #[cfg(all(
        feature = "std",
        not(miri),
        target_arch = "x86_64",
        target_pointer_width = "64",
        not(all(target_feature = "adx", target_feature = "bmi2"))
    ))]
    // SAFETY: `dst` covers `len + 2 > len + 1` initialized writable limbs disjoint from `m[0..len]`.
    let (carry0, carry1) = unsafe { add_mul_2_limbs_vanilla_backend(dst, m, len, q0, q1) };
    #[cfg(not(all(
        not(miri),
        target_arch = "x86_64",
        target_pointer_width = "64",
        any(feature = "std", all(target_feature = "adx", target_feature = "bmi2"))
    )))]
    let (carry0, carry1) = {
        let add_mul_2 = selected_add_mul_2_kernel();
        // SAFETY: `dst` covers `len + 2 > len + 1` initialized writable limbs disjoint from `m[0..len]`.
        unsafe { add_mul_2(dst, m, len, q0, q1) }
    };

    // SAFETY: `dst` covers `len + 2` initialized limbs (`len` and `len + 1`).
    unsafe {
        let top0 = dst.add(len);
        let top1 = dst.add(len.unchecked_add(1));
        let (sum0, mid_carry) = (*top0).carrying_add(carry0, pending != 0);
        *top0 = sum0;
        let (sum1, next_pending) = (*top1).carrying_add(carry1, mid_carry);
        *top1 = sum1;
        Limb::from(next_pending)
    }
}
