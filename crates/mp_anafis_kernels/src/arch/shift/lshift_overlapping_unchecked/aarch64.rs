//! `AArch64` NEON overlap-safe left shift kernel.
//!
//! Processes two 64-bit limbs per iteration in descending order using NEON
//! `vshlq_u64`/`vorrq_u64`, reading both overlapping source pairs before
//! storing the shifted pair at `limbs[offset + index..offset + index + 2]`.

use core::arch::aarch64::{vdupq_n_s64, vld1q_u64, vorrq_u64, vshlq_u64, vst1q_u64};

use core_anafis::Limb;

/// Evaluates `limbs[offset..offset + len] <- (limbs[0..len] << shift) mod B^len`.
///
/// Returns `limbs[len - 1] >> (64 - shift)`.
///
/// # Safety
///
/// - For nonzero `len`, `limbs` must cover `offset + len` aligned, initialized,
///   writable limbs within `isize::MAX` bytes.
/// - `offset + len` must not overflow `usize`.
/// - `0 < shift < 64`, and the target must enable NEON.
#[expect(
    clippy::inline_always,
    reason = "Inlining keeps the descending NEON shift loop at its SSA caller"
)]
#[inline(always)]
pub unsafe fn lshift_overlapping_unchecked(
    limbs: *mut Limb,
    len: usize,
    offset: usize,
    shift: u32,
) -> Limb {
    if len == 0 {
        return 0;
    }
    // SAFETY: `len > 0` and `0 < shift < 64` make `64 - shift` and `len - 1` exact.
    // Every descending pair step reads `limbs[index - 1..index + 2]` strictly before
    // storing to `limbs[offset + index..offset + index + 2]` (`offset >= 0`), so no
    // unread lower limb is ever overwritten. NEON is enabled by the target gate.
    unsafe {
        let drop = 64_u32.unchecked_sub(shift);
        let carry = *limbs.add(len.unchecked_sub(1)) >> drop;
        let left = vdupq_n_s64(i64::from(shift));
        let right = vdupq_n_s64(0_i64.unchecked_sub(i64::from(drop)));

        let mut index = len;
        while index >= 3 {
            index = index.unchecked_sub(2);
            let upper = vld1q_u64(limbs.add(index).cast::<u64>());
            let lower = vld1q_u64(limbs.add(index.unchecked_sub(1)).cast::<u64>());
            let merged = vorrq_u64(vshlq_u64(upper, left), vshlq_u64(lower, right));
            vst1q_u64(limbs.add(offset.unchecked_add(index)).cast::<u64>(), merged);
        }
        if index == 2 {
            *limbs.add(offset.unchecked_add(1)) = (*limbs.add(1) << shift) | (*limbs >> drop);
        }
        *limbs.add(offset) = *limbs << shift;
        carry
    }
}
