//! WebAssembly SIMD128 (`+simd128`) overlap-safe left-shift kernel.
//!
//! Processes four 32-bit limbs per iteration in descending order so every source
//! limb is loaded before any overlapping higher store can overwrite it.

use core::arch::wasm32::{u32x4_shl, u32x4_shr, v128, v128_load, v128_or, v128_store};

use core_anafis::Limb;

/// Evaluates `limbs[offset..offset + len] <- (limbs[0..len] << shift) mod B^len`.
///
/// Returns `limbs[len - 1] >> (32 - shift)`.
///
/// # Safety
///
/// - For nonzero `len`, `limbs` must cover `offset + len` aligned, initialized,
///   writable limbs within `isize::MAX` bytes.
/// - `offset + len` must not overflow `usize`.
/// - `0 < shift < 32`, and the target must enable `simd128`.
#[expect(
    clippy::inline_always,
    clippy::cast_ptr_alignment,
    reason = "Inlining keeps the descending 4-limb SIMD128 shift loop at its caller; WebAssembly v128_load/v128_store accept unaligned addresses"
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
    // SAFETY: `len > 0`, `0 < shift < 32`, and `limbs` covers `offset + len` limbs.
    // Descending order loads `index - 1..index + 4` strictly before storing at
    // `offset + index..offset + index + 4` (`offset + index >= index`), leaving `0..index` intact.
    unsafe {
        let drop = 32_u32.unchecked_sub(shift);
        let carry = *limbs.add(len.unchecked_sub(1)) >> drop;
        let mut index = len;
        while index >= 5 {
            index = index.unchecked_sub(4);
            let upper = v128_load(limbs.add(index).cast::<v128>());
            let lower = v128_load(limbs.add(index.unchecked_sub(1)).cast::<v128>());
            let merged = v128_or(u32x4_shl(upper, shift), u32x4_shr(lower, drop));
            v128_store(
                limbs.add(offset.unchecked_add(index)).cast::<v128>(),
                merged,
            );
        }
        while index > 1 {
            index = index.unchecked_sub(1);
            *limbs.add(offset.unchecked_add(index)) =
                (*limbs.add(index) << shift) | (*limbs.add(index.unchecked_sub(1)) >> drop);
        }
        *limbs.add(offset) = *limbs << shift;
        carry
    }
}
