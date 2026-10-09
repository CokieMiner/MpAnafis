//! WebAssembly SIMD128 (`+simd128`) in-place right-shift kernel.
//!
//! Shifts four 32-bit limbs per iteration in ascending order using `u32x4_shr`,
//! `u32x4_shl`, and `v128_or`.

use core::arch::wasm32::{u32x4_shl, u32x4_shr, v128, v128_load, v128_or, v128_store};

use core_anafis::Limb;

/// Right-shifts `len` limbs in place by `shift` bits (`0 < shift < 32`) and
/// returns the bits shifted out of the bottom limb.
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
pub unsafe fn rshift_unchecked(limbs: *mut Limb, len: usize, shift: u32) -> Limb {
    if len == 0 {
        return 0;
    }
    // SAFETY: `len > 0` and `0 < shift < 32` make `32 - shift` and `len - 1` exact.
    // Every ascending 4-limb step loads `index..index + 4` and `index + 1..index + 5`
    // before storing `index..index + 4`, leaving `index + 4..len` untouched.
    unsafe {
        let drop = 32_u32.unchecked_sub(shift);
        let carry = *limbs << drop;
        let last = len.unchecked_sub(1);
        let mut index = 0_usize;
        while len.unchecked_sub(index) >= 5 {
            let lower = v128_load(limbs.add(index).cast::<v128>());
            let upper = v128_load(limbs.add(index.unchecked_add(1)).cast::<v128>());
            let merged = v128_or(u32x4_shr(lower, shift), u32x4_shl(upper, drop));
            v128_store(limbs.add(index).cast::<v128>(), merged);
            index = index.unchecked_add(4);
        }
        while index < last {
            *limbs.add(index) =
                (*limbs.add(index) >> shift) | (*limbs.add(index.unchecked_add(1)) << drop);
            index = index.unchecked_add(1);
        }
        *limbs.add(last) >>= shift;
        carry
    }
}
