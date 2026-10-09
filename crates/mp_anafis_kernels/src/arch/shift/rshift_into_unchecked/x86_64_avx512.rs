//! `x86_64` AVX-512 out-of-place right-shift kernel.
//!
//! 512-bit loop (`vpsrlq`/`vpsllq`/`vpor`/`valignq`) processing eight limbs
//! per iteration from the top of the span down, selected at runtime only when
//! the host reports `avx512f` via CPUID. One `valignq` supplies each block's
//! incoming cross-lane bits from the block above, so the loop loads each
//! source block once instead of reloading an overlapping window, using
//! cross-iteration register forwarding to eliminate redundant cache loads.
//! A scalar tail covers the lowest at most seven limbs.

#![expect(
    clippy::cast_ptr_alignment,
    reason = "loadu/storeu intrinsics require typed `__m512i` pointers while guaranteeing unaligned access; the cast from `Limb` pointers is the intrinsic API itself and asserts no alignment."
)]

use core::arch::x86_64::{
    __m512i, _mm_set1_epi64x, _mm512_alignr_epi64, _mm512_loadu_si512, _mm512_or_si512,
    _mm512_setzero_si512, _mm512_sll_epi64, _mm512_srl_epi64, _mm512_storeu_si512,
};

use core_anafis::Limb;

/// Writes `dst[0..len] = src[0..len] >> shift` (merged across limb
/// boundaries, `0 < shift < LIMB_BITS`). Returns `src[0] << (64-shift)`, the
/// bits shifted out of the bottom limb.
///
/// # Safety
///
/// The CPU must support AVX-512F. For nonzero `len`, aligned, disjoint spans
/// cover `len` limbs within `isize::MAX` bytes. Source limbs are initialized;
/// destination limbs are writable and may be uninitialized. `0 < shift < 64`.
#[target_feature(enable = "avx512f")]
pub unsafe fn rshift_into_unchecked(
    dst: *mut Limb,
    src: *const Limb,
    len: usize,
    shift: u32,
) -> Limb {
    // SAFETY: the caller establishes readable/writable disjoint spans and
    // AVX-512F. 0 < shift < 64 gives the complementary count. Each block
    // subtracts eight only while index >= 8, then accesses index..index+8.
    // The scalar tail descends below len-1, reading index+1 within source.
    // len > 0 permits the single-limb path and every subtraction is exact.
    unsafe {
        if len == 0 {
            return 0;
        }
        // Kernel contract: 0 < shift < LIMB_BITS, so 64 - shift cannot
        // underflow.
        let drop = 64_u32.unchecked_sub(shift);
        let carry_out = *src << drop;
        let left = _mm_set1_epi64x(i64::from(drop));
        let right = _mm_set1_epi64x(i64::from(shift));

        // Each output block at `index` is
        // (src[index..index + 8] >> shift) | (src[index + 1..index + 9] << drop):
        // lanes 0..6 take their incoming bits from this block's own `lifted`
        // register shifted down one lane, and lane 7 takes lane 0 of the
        // block above: exactly `valignq(above_lifted, lifted, 1)`. Blocks
        // run from the top down so the block above is always already
        // computed. Bound: index >= 8 keeps the load's eight limbs in
        // bounds.
        let mut index = len;
        let mut above_lifted = _mm512_setzero_si512();
        while index >= 8 {
            index = index.unchecked_sub(8);
            let current = _mm512_loadu_si512(src.add(index).cast::<__m512i>());
            let lifted = _mm512_sll_epi64(current, left);
            let incoming = _mm512_alignr_epi64(above_lifted, lifted, 1);
            let merged = _mm512_or_si512(_mm512_srl_epi64(current, right), incoming);
            _mm512_storeu_si512(dst.add(index).cast::<__m512i>(), merged);
            above_lifted = lifted;
        }
        if index == len {
            // No full block ran, so the top limb has no incoming bits and
            // the scalar tail below may not read src[len].
            index = index.unchecked_sub(1);
            *dst.add(index) = *src.add(index) >> shift;
        }
        // Scalar tail over the lowest limbs. Bound: index <= len - 1 here,
        // and every limb reads src[index + 1] at most one below its block.
        for tail_index in (0..index).rev() {
            *dst.add(tail_index) =
                (*src.add(tail_index) >> shift) | (*src.add(tail_index).add(1) << drop);
        }
        carry_out
    }
}
