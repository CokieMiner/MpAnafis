//! BMI2-only x86-64 two-limb Montgomery REDC (`redc_2`) step kernel backed by
//! the BMI2 `add_mul_2_limbs_unchecked` assembly kernel.

use core_anafis::Limb;

#[cfg(feature = "std")]
use super::add_mul_2_limbs_bmi2_backend;
#[cfg(not(feature = "std"))]
use super::selected_add_mul_2_kernel;

/// Adds `m[0..len] * (q0 + q1 * B) + pending * B^len` into `dst[0..len + 2]`
/// and returns the resulting carry bit out of `dst[len + 1]`.
///
/// # Safety
///
/// - `len >= 2`, `pending <= 1`.
/// - `dst` must cover `len + 2` aligned, initialized, writable limbs within `isize::MAX` bytes.
/// - `m` must cover `len` aligned, initialized limbs disjoint from `dst`.
/// - The executing CPU must support BMI2.
#[expect(
    clippy::inline_always,
    reason = "Forwards straight to the BMI2 dual-row multiply-add assembly kernel"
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
    #[cfg(feature = "std")]
    // SAFETY: `dst` covers `len + 2 > len + 1` initialized writable limbs disjoint from `m[0..len]`,
    // and dispatch proved BMI2 support.
    let (carry0, carry1) = unsafe { add_mul_2_limbs_bmi2_backend(dst, m, len, q0, q1) };
    #[cfg(not(feature = "std"))]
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
