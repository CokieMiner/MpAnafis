//! WebAssembly SIMD128 (`+simd128`) out-of-place left-shift kernel.
//!
//! Writes four 32-bit limbs per iteration using `u32x4_shl`, `u32x4_shr`, and `v128_or`.

use core::arch::wasm32::{u32x4_shl, u32x4_shr, v128, v128_load, v128_or, v128_store};

use core_anafis::Limb;

/// Writes `dst[0..len] = src[0..len] << shift` (`0 < shift < 32`) and returns
/// `src[len - 1] >> (32 - shift)`.
///
/// # Safety
///
/// - For nonzero `len`, `src` covers `len` aligned initialized limbs and `dst`
///   covers `len` disjoint aligned writable limbs within `isize::MAX` bytes.
/// - `0 < shift < 32`, and the target must enable `simd128`.
#[expect(
    clippy::inline_always,
    clippy::cast_ptr_alignment,
    reason = "Inlining keeps the 4-limb SIMD128 shift loop at its caller; WebAssembly v128_load/v128_store accept unaligned addresses"
)]
#[inline(always)]
pub unsafe fn lshift_into_unchecked(
    dst: *mut Limb,
    src: *const Limb,
    len: usize,
    shift: u32,
) -> Limb {
    if len == 0 {
        return 0;
    }
    // SAFETY: `src` and `dst` are disjoint `len`-limb spans, `len > 0`, and `0 < shift < 32`.
    // Each vector step requires `index >= 1` and `index + 4 <= len`, bounding both loads and the store.
    unsafe {
        let drop = 32_u32.unchecked_sub(shift);
        let carry = *src.add(len.unchecked_sub(1)) >> drop;
        *dst = *src << shift;
        let mut index = 1_usize;
        while len.unchecked_sub(index) >= 4 {
            let upper = v128_load(src.add(index).cast::<v128>());
            let lower = v128_load(src.add(index.unchecked_sub(1)).cast::<v128>());
            let merged = v128_or(u32x4_shl(upper, shift), u32x4_shr(lower, drop));
            v128_store(dst.add(index).cast::<v128>(), merged);
            index = index.unchecked_add(4);
        }
        while index < len {
            *dst.add(index) =
                (*src.add(index) << shift) | (*src.add(index.unchecked_sub(1)) >> drop);
            index = index.unchecked_add(1);
        }
        carry
    }
}
