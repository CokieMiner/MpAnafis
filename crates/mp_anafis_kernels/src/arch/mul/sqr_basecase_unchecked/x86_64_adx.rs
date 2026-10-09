//! Hardware-accelerated x86-64 ADX schoolbook squaring kernels.
//!
//! Uses a 4-way unrolled BMI2 row-0 initializer, the 8-way/4-way ADX
//! [`add_mul_limbs_adx_backend`] row kernel for the off-diagonal triangle,
//! and a 2-way unrolled dual-chain `adcx`/`adox` sweep that doubles the
//! triangle on `CF` while folding diagonal squares on `OF` in a single pass.

#![expect(
    clippy::inline_always,
    reason = "Inlining removes call boundaries between the square's fixed assembly stages"
)]

use core::arch::asm;
#[cfg(any(
    all(
        target_feature = "adx",
        target_feature = "bmi2",
        target_feature = "avx512ifma",
        target_feature = "avx512f"
    ),
    all(feature = "std", not(target_feature = "bmi2"))
))]
use core::mem::MaybeUninit;

use core_anafis::Limb;

use super::add_mul_limbs_adx_backend;
#[cfg(any(
    all(
        target_feature = "adx",
        target_feature = "bmi2",
        target_feature = "avx512ifma",
        target_feature = "avx512f"
    ),
    all(feature = "std", not(target_feature = "bmi2"))
))]
use super::{ArchKernels, IFMA_MAX_LIMBS, IFMA_SQR_MIN_LIMBS, mul_block_ifma, sqr_block_ifma};

/// Writes the complete square using AVX-512 IFMA for wide operands and
/// delegating smaller widths (`9..IFMA_SQR_MIN_LIMBS`) to [`sqr_basecase_unchecked`].
///
/// # Safety
///
/// ADX, BMI2, AVX-512F, and AVX-512 IFMA must be available, and `len > 8`.
/// `a` must cover `len` aligned initialized readable limbs. `dst` must cover
/// `2 * len` aligned writable limbs, disjoint from `a`; its contents may be
/// uninitialized. The complete output byte span must fit in `isize::MAX`.
#[cfg(any(
    all(
        target_feature = "adx",
        target_feature = "bmi2",
        target_feature = "avx512ifma",
        target_feature = "avx512f"
    ),
    all(feature = "std", not(target_feature = "bmi2"))
))]
pub unsafe fn sqr_basecase_ifma(dst: *mut Limb, a: *const Limb, len: usize) {
    debug_assert!(len > 8, "small widths use the portable fixed kernels");

    // SAFETY: caller guarantees complete disjoint spans and ADX+BMI2+AVX512F+IFMA.
    // Separating the cold tiled fallback keeps this dispatcher stack-frame-free so
    // narrow ADX and single-block IFMA compile to zero-overhead tail calls.
    unsafe {
        if len < IFMA_SQR_MIN_LIMBS {
            sqr_basecase_unchecked(dst, a, len);
        } else if len <= IFMA_MAX_LIMBS {
            sqr_block_ifma(dst, a, len);
        } else {
            sqr_tiled_ifma(dst, a, len);
        }
    }
}

#[cfg(any(
    all(
        target_feature = "adx",
        target_feature = "bmi2",
        target_feature = "avx512ifma",
        target_feature = "avx512f"
    ),
    all(feature = "std", not(target_feature = "bmi2"))
))]
#[cold]
#[inline(never)]
unsafe fn sqr_tiled_ifma(dst: *mut Limb, a: *const Limb, len: usize) {
    // SAFETY: caller guarantees complete disjoint spans, len > IFMA_MAX_LIMBS, and
    // AVX-512 IFMA+F. Diagonal blocks partition dst[0..2*len] disjointly without
    // pre-zeroing; each off-diagonal block 2 * a[row..row+ni] * a[col..col+nj]
    // satisfies row + col + ni + nj < 2 * (col + nj) <= 2 * len.
    unsafe {
        let total = len.unchecked_mul(2);
        let mut i = 0_usize;
        while i < len {
            let ni = len.unchecked_sub(i).min(IFMA_MAX_LIMBS);
            sqr_block_ifma(dst.add(i.unchecked_mul(2)), a.add(i), ni);
            i = i.unchecked_add(ni);
        }
        let mut tile = MaybeUninit::<[Limb; 2 * IFMA_MAX_LIMBS]>::uninit();
        let tile_ptr = tile.as_mut_ptr().cast::<Limb>();
        let mut row = 0_usize;
        while row < len {
            let ni = len.unchecked_sub(row).min(IFMA_MAX_LIMBS);
            let mut col = row.unchecked_add(ni);
            while col < len {
                let nj = len.unchecked_sub(col).min(IFMA_MAX_LIMBS);
                let tile_len = ni.unchecked_add(nj);
                mul_block_ifma(tile_ptr, a.add(row), ni, a.add(col), nj);
                let mut top_bit: Limb = 0;
                for index in 0..tile_len {
                    let limb = *tile_ptr.add(index);
                    *tile_ptr.add(index) = (limb << 1) | top_bit;
                    top_bit = limb >> 63;
                }
                let pos = row.unchecked_add(col);
                let add_carry = ArchKernels::add_limbs_unchecked(dst.add(pos), tile_ptr, tile_len);
                let top_pos = pos.unchecked_add(tile_len);
                let (mid_lo, o0) = (*dst.add(top_pos)).overflowing_add(top_bit);
                let (mid, o1) = mid_lo.overflowing_add(add_carry);
                *dst.add(top_pos) = mid;
                if o0 || o1 {
                    let next_pos = top_pos.unchecked_add(1);
                    let tail_len = total.unchecked_sub(next_pos);
                    let residual =
                        ArchKernels::propagate_carry_unchecked(dst.add(next_pos), tail_len, 1);
                    debug_assert_eq!(residual, 0, "tiled square cannot exceed 2*len limbs");
                }
                col = col.unchecked_add(nj);
            }
            row = row.unchecked_add(ni);
        }
    }
}

/// Writes the complete square using paired triangle rows and an ADX sweep.
///
/// # Safety
///
/// ADX and BMI2 must be available, and `len > 8`. `a` must cover `len` aligned
/// initialized readable limbs. `dst` must cover `2 * len` aligned writable
/// limbs, disjoint from `a`; its contents may be uninitialized. The complete
/// output byte span must fit in `isize::MAX`.
pub unsafe fn sqr_basecase_unchecked(dst: *mut Limb, a: *const Limb, len: usize) {
    debug_assert!(len > 8, "small widths use the portable fixed kernels");

    // SAFETY: len > 8 implies count = len - 1 >= 8 and chunks = count >> 2 >= 2.
    // Row 0 initializes dst[0] = 0 and dst[1..=len] = a[0] * a[1..len].
    // For B = 2^64, hi(a[0] * a[k]) <= B - 2, so hi + lo + CF <= 2B - 2 never
    // overflows two limbs and closing adcq $0, %r8 leaves r8 <= B - 1.
    // leaq, decq, jnz, and jrcxz preserve CF across loop boundaries.
    unsafe {
        *dst = 0;
        let count = len.unchecked_sub(1);
        let chunks = count >> 2;
        let rem = count & 3;
        asm!(
            "xorl %r8d, %r8d",
            "1:",
            "mulxq 0({src}), %rax, %r9",
            "adcq %r8, %rax",
            "movq %rax, 0({dst})",
            "mulxq 8({src}), %rax, %r10",
            "adcq %r9, %rax",
            "movq %rax, 8({dst})",
            "mulxq 16({src}), %rax, %r11",
            "adcq %r10, %rax",
            "movq %rax, 16({dst})",
            "mulxq 24({src}), %rax, %r8",
            "adcq %r11, %rax",
            "movq %rax, 24({dst})",
            "leaq 32({src}), {src}",
            "leaq 32({dst}), {dst}",
            "decq {chunks}",
            "jnz 1b",
            "jrcxz 3f",
            "2:",
            "mulxq 0({src}), %rax, %r9",
            "adcq %r8, %rax",
            "movq %rax, 0({dst})",
            "movq %r9, %r8",
            "leaq 8({src}), {src}",
            "leaq 8({dst}), {dst}",
            "decq %rcx",
            "jnz 2b",
            "3:",
            "adcq $0, %r8",
            "movq %r8, 0({dst})",
            dst = inout(reg) dst.add(1) => _,
            src = inout(reg) a.add(1) => _,
            chunks = inout(reg) chunks => _,
            inout("rcx") rem => _,
            in("rdx") *a,
            out("rax") _,
            out("r8") _,
            out("r9") _,
            out("r10") _,
            out("r11") _,
            options(nostack, att_syntax)
        );
    }

    // Accumulate strict upper triangle T = sum_{0 < i < j < len} a[i]*a[j]*B^(i+j).
    // SAFETY: len > 8 and complete 2*len span fits in isize::MAX. Row 0 already
    // initialized dst[0..=len]; each row `row` in 1..len-1 reads initialized
    // dst[2*row+1..len+row] and extends initialization through dst[len+row].
    // All spans are aligned, disjoint, and ADX+BMI2 is available.
    unsafe {
        let last = len.unchecked_sub(1);
        for row in 1..last {
            let column = row.unchecked_mul(2).unchecked_add(1);
            let remaining = last.unchecked_sub(row);
            let carry = add_mul_limbs_adx_backend(
                dst.add(column),
                a.add(row.unchecked_add(1)),
                remaining,
                *a.add(row),
            );
            *dst.add(row.unchecked_add(len)) = carry;
        }
    }

    // SAFETY: the rows establish dst[0]=0 and the complete initialized strict
    // triangle through 2*len-2. Original disjoint spans and CPU features hold.
    unsafe {
        double_triangle_and_diagonals_adx(dst, a, len);
    }
}

/// Doubles the off-diagonal triangle in place and accumulates the diagonal
/// squares in a single 2-way unrolled dual-chain `adcx`/`adox` sweep.
///
/// On entry `dst[0]` is zero and `dst[1..=2*len-2]` holds the strict upper
/// triangle. Each unrolled iteration absorbs `OF` into `hi(a[2k+2]^2) <= B - 2`,
/// guaranteeing `OF = 0` before `decq`/`jnz` while preserving `CF`.
///
/// # Safety
///
/// - ADX and BMI2 must be available.
/// - `dst` must cover `2 * len` aligned writable limbs. The triangle prefix
///   through `2*len-2` must be initialized; the final limb is never read.
/// - `a` must cover `len` aligned initialized readable limbs, disjoint from `dst`.
/// - `len >= 9` (shorter lengths are handled by the portable fixed kernels).
/// - The complete output byte span must fit in `isize::MAX`.
#[inline(always)]
unsafe fn double_triangle_and_diagonals_adx(dst: *mut Limb, a: *const Limb, len: usize) {
    // SAFETY: len >= 9 implies pairs = len - 1 >= 8 and two_pairs >= 4.
    let pairs = unsafe { len.unchecked_sub(1) };
    let two_pairs = pairs >> 1;
    let odd = pairs & 1;

    // SAFETY: caller guarantees complete aligned disjoint spans, ADX+BMI2, and
    // len >= 9. Every hi(a[i]^2) <= B - 2, so `adoxq %r12, %r9` (with r12 = 0)
    // absorbs OF without overflow, leaving OF = 0 and CF intact across `decq`/`jnz`
    // and `jrcxz`. Final dst[2*len - 1] = hi(a[len-1]^2) + CF + OF < B because
    // a < B^len implies a^2 < B^(2*len).
    unsafe {
        asm!(
            "xorl %r12d, %r12d",
            "movq 0({a_ptr}), %rdx",
            "mulxq %rdx, %r8, %r9",
            "movq %r8, 0({ptr})",
            "leaq 8({ptr}), {ptr}",
            "leaq 8({a_ptr}), {a_ptr}",

            "1:",
            "movq 0({a_ptr}), %rdx",
            "mulxq %rdx, %r10, %r11",
            "movq 0({ptr}), %rax",
            "adcxq %rax, %rax",
            "adoxq %r9, %rax",
            "movq %rax, 0({ptr})",
            "movq 8({ptr}), %rax",
            "adcxq %rax, %rax",
            "adoxq %r10, %rax",
            "movq %rax, 8({ptr})",

            "movq 8({a_ptr}), %rdx",
            "mulxq %rdx, %r8, %r9",
            "movq 16({ptr}), %rax",
            "adcxq %rax, %rax",
            "adoxq %r11, %rax",
            "movq %rax, 16({ptr})",
            "movq 24({ptr}), %rax",
            "adcxq %rax, %rax",
            "adoxq %r8, %rax",
            "movq %rax, 24({ptr})",

            "adoxq %r12, %r9",
            "leaq 32({ptr}), {ptr}",
            "leaq 16({a_ptr}), {a_ptr}",
            "decq {two_pairs}",
            "jnz 1b",

            "jrcxz 2f",
            "movq 0({a_ptr}), %rdx",
            "mulxq %rdx, %r10, %r11",
            "movq 0({ptr}), %rax",
            "adcxq %rax, %rax",
            "adoxq %r9, %rax",
            "movq %rax, 0({ptr})",
            "movq 8({ptr}), %rax",
            "adcxq %rax, %rax",
            "adoxq %r10, %rax",
            "movq %rax, 8({ptr})",
            "movq %r11, %r9",
            "leaq 16({ptr}), {ptr}",

            "2:",
            "movl $0, %eax",
            "adcxq %rax, %r9",
            "adoxq %rax, %r9",
            "movq %r9, 0({ptr})",

            ptr = inout(reg) dst => _,
            a_ptr = inout(reg) a => _,
            two_pairs = inout(reg) two_pairs => _,
            inout("rcx") odd => _,
            out("rax") _,
            out("rdx") _,
            out("r8") _,
            out("r9") _,
            out("r10") _,
            out("r11") _,
            out("r12") _,
            options(nostack, att_syntax)
        );
    }
}
