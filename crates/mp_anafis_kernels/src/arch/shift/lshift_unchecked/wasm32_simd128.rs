//! WebAssembly SIMD128 (`+simd128`) in-place left-shift kernel.
//!
//! Shifts four 32-bit limbs per iteration in descending order using `u32x4_shl`,
//! `u32x4_shr`, and `v128_or`.

use core::arch::wasm32::{u32x4_shl, u32x4_shr, v128, v128_load, v128_or, v128_store};

use core_anafis::Limb;

/// Left-shifts `len` limbs in place by `shift` bits (`0 < shift < 32`) and
/// returns the bits shifted out of the top limb.
///
/// # Safety
///
/// - For nonzero `len`, `limbs` must cover `len` aligned, initialized, writable
///   limbs within `isize::MAX` bytes.
/// - `0 < shift < 32`, and the target must enable `simd128`.
#[expect(
    clippy::inline_always,
    clippy::cast_ptr_alignment,
    reason = "Inlining keeps the 4-limb SIMD128 shift loop at its caller; WebAssembly v128_load/v128_store accept unaligned addresses"
)]
#[inline(always)]
pub unsafe fn lshift_unchecked(limbs: *mut Limb, len: usize, shift: u32) -> Limb {
    if len == 0 {
        return 0;
    }
    // SAFETY: `len > 0` and `0 < shift < 32` make `32 - shift` and `len - 1` exact.
    // Every descending 4-limb step loads both `index..index + 4` and `index - 1..index + 3`
    // before storing `index..index + 4`, leaving `0..index` untouched for lower steps.
    unsafe {
        let drop = 32_u32.unchecked_sub(shift);
        let carry = *limbs.add(len.unchecked_sub(1)) >> drop;
        let mut index = len;
        while index >= 5 {
            index = index.unchecked_sub(4);
            let upper = v128_load(limbs.add(index).cast::<v128>());
            let lower = v128_load(limbs.add(index.unchecked_sub(1)).cast::<v128>());
            let merged = v128_or(u32x4_shl(upper, shift), u32x4_shr(lower, drop));
            v128_store(limbs.add(index).cast::<v128>(), merged);
        }
        while index > 1 {
            index = index.unchecked_sub(1);
            *limbs.add(index) =
                (*limbs.add(index) << shift) | (*limbs.add(index.unchecked_sub(1)) >> drop);
        }
        *limbs <<= shift;
        carry
    }
}
