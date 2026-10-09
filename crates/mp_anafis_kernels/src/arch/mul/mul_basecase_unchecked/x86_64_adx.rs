//! ADX+BMI2 x86-64 complete schoolbook multiplication and row kernels.
//!
//! Provides one unified ADX+BMI2 basecase driver shared by both compile-time
//! (`target_feature = "adx,bmi2"`) and runtime-dispatched x86-64 builds:
//! - Register-resident `4x4` and `8x8` complete products with zero destination reloads
//!   (`4x4`) or one destination reload per row (`8x8`).
//! - Pipelined fixed-width row kernels for inner widths `4..=17` and zero-reload
//!   two-row initializers for `4..=13`.
//! - Direct `add_mul_limbs_adx_backend` 8-way/4-way accumulation for wider operands.

use core::arch::asm;
#[cfg(any(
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
))]
use core::mem::MaybeUninit;

use core_anafis::Limb;

#[cfg(any(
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
))]
use super::{ArchKernels, IFMA_MAX_LIMBS, IFMA_MUL_MIN_LIMBS, mul_block_ifma};
use super::{add_mul_limbs_adx_backend, mul_2_limbs_bmi2_backend};
#[cfg(all(target_feature = "adx", target_feature = "bmi2"))]
use super::{mul_2x2_portable_unchecked, mul_3x3_portable_unchecked};

/// Dispatches directly to specialized small kernels or [`mul_basecase_adx_bmi2`].
///
/// # Safety
///
/// Aligned initialized inputs cover `len_a >= 2` and `len_b > 0` limbs.
/// Aligned exclusive `dst` covers `len_a + len_b` writable limbs, which may be
/// uninitialized, and does not overlap either input. The length sum fits
/// `usize` and all byte spans fit `isize::MAX`. ADX and BMI2 must be available.
#[cfg(all(target_feature = "adx", target_feature = "bmi2"))]
#[inline]
pub unsafe fn mul_basecase_unchecked(
    dst: *mut Limb,
    a: *const Limb,
    len_a: usize,
    b: *const Limb,
    len_b: usize,
) {
    debug_assert!(len_a >= 2, "basecase outer operand needs two limbs");
    debug_assert!(len_b > 0, "basecase inner operand must be nonempty");
    // SAFETY: every arm inherits the caller's complete disjoint-span and
    // ADX+BMI2 contracts and fixes the specialized widths before calling.
    unsafe {
        if len_a == 2 && len_b == 2 {
            mul_2x2_portable_unchecked(dst, a, b);
            return;
        }
        if len_a == 3 && len_b == 3 {
            mul_3x3_portable_unchecked(dst, a, b);
            return;
        }
        if len_a == 4 && len_b == 4 {
            mul_4x4_adx_unchecked(dst, a, b);
            return;
        }
        if len_a == 8 && len_b == 8 {
            mul_8x8_adx_unchecked(dst, a, b);
            return;
        }
        #[cfg(all(target_feature = "avx512ifma", target_feature = "avx512f"))]
        {
            mul_basecase_ifma(dst, a, len_a, b, len_b);
        }
        #[cfg(not(all(target_feature = "avx512ifma", target_feature = "avx512f")))]
        {
            mul_basecase_adx_bmi2(dst, a, len_a, b, len_b);
        }
    }
}

/// Computes the complete product `dst[0..len_a + len_b] = a[0..len_a] * b[0..len_b]`
/// using AVX-512 IFMA for wide operands and delegating narrower shapes to ADX+BMI2.
///
/// # Safety
///
/// Aligned initialized inputs cover `len_a >= 2` and `len_b > 0` limbs.
/// Aligned exclusive `dst` covers `len_a + len_b` writable limbs, which may be
/// uninitialized, and does not overlap either input. The length sum fits
/// `usize` and all byte spans fit `isize::MAX`. ADX, BMI2, AVX-512F, and
/// AVX-512 IFMA must be available.
#[cfg(any(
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
))]
pub unsafe fn mul_basecase_ifma(
    dst: *mut Limb,
    a: *const Limb,
    len_a: usize,
    b: *const Limb,
    len_b: usize,
) {
    // SAFETY: caller guarantees complete disjoint spans and ADX+BMI2+AVX512F+IFMA.
    // Separating the cold tiled fallback keeps this dispatcher stack-frame-free so
    // both narrow ADX and single-block IFMA arms compile to zero-overhead tail calls.
    unsafe {
        if len_a < IFMA_MUL_MIN_LIMBS || len_b < IFMA_MUL_MIN_LIMBS {
            mul_basecase_adx_bmi2(dst, a, len_a, b, len_b);
        } else if len_a <= IFMA_MAX_LIMBS && len_b <= IFMA_MAX_LIMBS {
            mul_block_ifma(dst, a, len_a, b, len_b);
        } else {
            mul_tiled_ifma(dst, a, len_a, b, len_b);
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
    all(
        feature = "std",
        not(all(target_feature = "adx", target_feature = "bmi2"))
    )
))]
#[cold]
#[inline(never)]
unsafe fn mul_tiled_ifma(
    dst: *mut Limb,
    a: *const Limb,
    len_a: usize,
    b: *const Limb,
    len_b: usize,
) {
    // SAFETY: caller guarantees complete disjoint spans, len_a >= IFMA_MUL_MIN_LIMBS,
    // len_b >= IFMA_MUL_MIN_LIMBS, and AVX-512 IFMA+F. Each tile satisfies
    // 1 <= na, nb <= IFMA_MAX_LIMBS and total product fits len_a + len_b limbs.
    unsafe {
        let total = len_a.unchecked_add(len_b);
        dst.write_bytes(0, total);
        let mut tile = MaybeUninit::<[Limb; 2 * IFMA_MAX_LIMBS]>::uninit();
        let tile_ptr = tile.as_mut_ptr().cast::<Limb>();
        let mut a_off = 0_usize;
        while a_off < len_a {
            let na = len_a.unchecked_sub(a_off).min(IFMA_MAX_LIMBS);
            let mut b_off = 0_usize;
            while b_off < len_b {
                let nb = len_b.unchecked_sub(b_off).min(IFMA_MAX_LIMBS);
                let tile_len = na.unchecked_add(nb);
                let pos = a_off.unchecked_add(b_off);
                mul_block_ifma(tile_ptr, a.add(a_off), na, b.add(b_off), nb);
                let carry = ArchKernels::add_limbs_unchecked(dst.add(pos), tile_ptr, tile_len);
                if carry != 0 {
                    let tail_pos = pos.unchecked_add(tile_len);
                    let tail_len = total.unchecked_sub(tail_pos);
                    let residual =
                        ArchKernels::propagate_carry_unchecked(dst.add(tail_pos), tail_len, 1);
                    debug_assert_eq!(residual, 0, "tiled product cannot exceed total width");
                }
                b_off = b_off.unchecked_add(nb);
            }
            a_off = a_off.unchecked_add(na);
        }
    }
}

/// Complete fixed-width basecase with specialized two-row initializer and row kernel.
macro_rules! define_fixed_width_basecase_init {
    ($name:ident, $len:literal, $init:ident, $add_mul:ident) => {
        unsafe fn $name(dst: *mut Limb, a: *const Limb, len_a: usize, b: *const Limb) {
            // SAFETY: caller guarantees len_a >= 2, complete disjoint product
            // span, ADX+BMI2, and the exact inner width selected by the match.
            unsafe {
                $init(dst, b, *a, *a.add(1));
                for index in 2..len_a {
                    let carry = $add_mul(dst.add(index), b, *a.add(index));
                    *dst.add(index.unchecked_add($len)) = carry;
                }
            }
        }
    };
}

/// Complete fixed-width basecase with generic BMI2 two-row initializer and fixed row kernel.
macro_rules! define_fixed_width_basecase {
    ($name:ident, $len:literal, $add_mul:ident) => {
        unsafe fn $name(dst: *mut Limb, a: *const Limb, len_a: usize, b: *const Limb) {
            // SAFETY: caller guarantees len_a >= 2, complete disjoint product
            // span, ADX+BMI2, and the exact inner width selected by the match.
            unsafe {
                mul_2_limbs_bmi2_backend(dst, b, $len, *a, *a.add(1));
                for index in 2..len_a {
                    let carry = $add_mul(dst.add(index), b, *a.add(index));
                    *dst.add(index.unchecked_add($len)) = carry;
                }
            }
        }
    };
}

define_fixed_width_basecase_init!(
    basecase_adx_bmi2_4,
    4,
    mul_2x4_limbs_unchecked,
    add_mul_4_limbs_unchecked
);
define_fixed_width_basecase_init!(
    basecase_adx_bmi2_5,
    5,
    mul_2x5_limbs_unchecked,
    add_mul_5_limbs_unchecked
);
define_fixed_width_basecase_init!(
    basecase_adx_bmi2_6,
    6,
    mul_2x6_limbs_unchecked,
    add_mul_6_limbs_unchecked
);
define_fixed_width_basecase_init!(
    basecase_adx_bmi2_7,
    7,
    mul_2x7_limbs_unchecked,
    add_mul_7_limbs_unchecked
);
define_fixed_width_basecase_init!(
    basecase_adx_bmi2_8,
    8,
    mul_2x8_limbs_unchecked,
    add_mul_8_limbs_unchecked
);
define_fixed_width_basecase_init!(
    basecase_adx_bmi2_9,
    9,
    mul_2x9_limbs_unchecked,
    add_mul_9_limbs_unchecked
);
define_fixed_width_basecase_init!(
    basecase_adx_bmi2_10,
    10,
    mul_2x10_limbs_unchecked,
    add_mul_10_limbs_unchecked
);
define_fixed_width_basecase_init!(
    basecase_adx_bmi2_11,
    11,
    mul_2x11_limbs_unchecked,
    add_mul_11_limbs_unchecked
);
define_fixed_width_basecase_init!(
    basecase_adx_bmi2_12,
    12,
    mul_2x12_limbs_unchecked,
    add_mul_12_limbs_unchecked
);
define_fixed_width_basecase_init!(
    basecase_adx_bmi2_13,
    13,
    mul_2x13_limbs_unchecked,
    add_mul_13_limbs_unchecked
);
define_fixed_width_basecase!(basecase_adx_bmi2_14, 14, add_mul_14_limbs_unchecked);
define_fixed_width_basecase!(basecase_adx_bmi2_15, 15, add_mul_15_limbs_unchecked);
define_fixed_width_basecase!(basecase_adx_bmi2_16, 16, add_mul_16_limbs_unchecked);
define_fixed_width_basecase!(basecase_adx_bmi2_17, 17, add_mul_17_limbs_unchecked);

/// Computes the complete product `dst[0..len_a + len_b] = a[0..len_a] * b[0..len_b]`
/// using ADX+BMI2 kernels.
///
/// # Safety
///
/// Aligned initialized inputs cover `len_a >= 2` and `len_b > 0` limbs.
/// Aligned exclusive `dst` covers `len_a + len_b` writable limbs, which may be
/// uninitialized, and does not overlap either input. The length sum fits
/// `usize` and all byte spans fit `isize::MAX`. ADX and BMI2 must be available.
pub unsafe fn mul_basecase_adx_bmi2(
    dst: *mut Limb,
    a: *const Limb,
    len_a: usize,
    b: *const Limb,
    len_b: usize,
) {
    // SAFETY: fixed-width branches encode the matched inner width; the general
    // branch initializes two rows and accumulates each remaining row with the
    // 8-way/4-way ADX row kernel. Every shifted span and closing carry lies
    // inside the caller-proven len_a + len_b destination.
    unsafe {
        match len_b {
            4 => basecase_adx_bmi2_4(dst, a, len_a, b),
            5 => basecase_adx_bmi2_5(dst, a, len_a, b),
            6 => basecase_adx_bmi2_6(dst, a, len_a, b),
            7 => basecase_adx_bmi2_7(dst, a, len_a, b),
            8 => basecase_adx_bmi2_8(dst, a, len_a, b),
            9 => basecase_adx_bmi2_9(dst, a, len_a, b),
            10 => basecase_adx_bmi2_10(dst, a, len_a, b),
            11 => basecase_adx_bmi2_11(dst, a, len_a, b),
            12 => basecase_adx_bmi2_12(dst, a, len_a, b),
            13 => basecase_adx_bmi2_13(dst, a, len_a, b),
            14 => basecase_adx_bmi2_14(dst, a, len_a, b),
            15 => basecase_adx_bmi2_15(dst, a, len_a, b),
            16 => basecase_adx_bmi2_16(dst, a, len_a, b),
            17 => basecase_adx_bmi2_17(dst, a, len_a, b),
            _ => {
                mul_2_limbs_bmi2_backend(dst, b, len_b, *a, *a.add(1));
                for index in 2..len_a {
                    let carry = add_mul_limbs_adx_backend(dst.add(index), b, len_b, *a.add(index));
                    *dst.add(index.unchecked_add(len_b)) = carry;
                }
            }
        }
    }
}

/// Emits one register-resident 4-limb ADX row accumulating `a[row] * b[0..4]`
/// into `(w0, w1, w2, w3)`, storing final `dst[row]`, and leaving the rotated
/// window `(w1, w2, w3, w0)` with `CF = 0` and `OF = 0`.
macro_rules! adx_4x4_row {
    ($row_off:literal, $w0:literal, $w1:literal, $w2:literal, $w3:literal) => {
        concat!(
            "movq ",
            $row_off,
            "({a}), %rdx\n",
            "mulxq 0({b}), %rax, {hi}\n",
            "adcxq %rax, ",
            $w0,
            "\n",
            "movq ",
            $w0,
            ", ",
            $row_off,
            "({dst})\n",
            "mulxq 8({b}), %rax, ",
            $w0,
            "\n",
            "adoxq {hi}, ",
            $w1,
            "\n",
            "adcxq %rax, ",
            $w1,
            "\n",
            "mulxq 16({b}), %rax, {hi}\n",
            "adoxq ",
            $w0,
            ", ",
            $w2,
            "\n",
            "adcxq %rax, ",
            $w2,
            "\n",
            "mulxq 24({b}), %rax, ",
            $w0,
            "\n",
            "adoxq {hi}, ",
            $w3,
            "\n",
            "adcxq %rax, ",
            $w3,
            "\n",
            "movl $0, %eax\n",
            "adoxq %rax, ",
            $w0,
            "\n",
            "adcxq %rax, ",
            $w0,
            "\n",
        )
    };
}

/// Write the exact product of two four-limb operands in registers with ADX+BMI2.
///
/// Holds the active four-limb window in `%r8..=%r11` across all four rows,
/// storing each output limb exactly once with zero destination reloads.
///
/// # Safety
///
/// `a` and `b` must each be readable for four aligned initialized limbs, `dst`
/// must be writable for eight aligned limbs disjoint from both inputs, and the
/// executing CPU must support ADX and BMI2.
#[expect(
    clippy::inline_always,
    reason = "Inlining keeps the call-free register-resident four-by-four kernel inline"
)]
#[inline(always)]
pub unsafe fn mul_4x4_adx_unchecked(dst: *mut Limb, a: *const Limb, b: *const Limb) {
    // SAFETY: caller guarantees aligned 4-limb inputs, disjoint 8-limb output,
    // and ADX+BMI2. In each row k >= 1, col[k..k+4] + a[k]*b <= (B^4-1) +
    // (B-1)*(B^4-1) = B^5 - B < B^5, so flushing OF and CF into hi3 cannot wrap
    // and leaves CF = OF = 0 for the next row. Every modified register is listed.
    unsafe {
        asm!(
            // Row 0: a[0] * b[0..4] -> dst[0], (r8..r11) = col[1..5].
            "movq 0({a}), %rdx",
            "mulxq 0({b}), %rax, %r8",
            "movq %rax, 0({dst})",
            "mulxq 8({b}), %rax, %r9",
            "addq %rax, %r8",
            "mulxq 16({b}), %rax, %r10",
            "adcq %rax, %r9",
            "mulxq 24({b}), %rax, %r11",
            "adcq %rax, %r10",
            "adcq $0, %r11",
            "xorl %eax, %eax",
            adx_4x4_row!("8", "%r8", "%r9", "%r10", "%r11"),
            adx_4x4_row!("16", "%r9", "%r10", "%r11", "%r8"),
            adx_4x4_row!("24", "%r10", "%r11", "%r8", "%r9"),
            "movq %r11, 32({dst})",
            "movq %r8, 40({dst})",
            "movq %r9, 48({dst})",
            "movq %r10, 56({dst})",
            dst = in(reg) dst,
            a = in(reg) a,
            b = in(reg) b,
            hi = out(reg) _,
            out("rax") _,
            out("rdx") _,
            out("r8") _,
            out("r9") _,
            out("r10") _,
            out("r11") _,
            options(nostack, att_syntax)
        );
    }
}

/// Emits one 7-register-window + 1-memory-limb 8-limb ADX row accumulating
/// `a[row] * b[0..8]`, storing `dst[row]` and `dst[row + 8]`, and rotating
/// `$hi` into the 7-limb window while freeing `$w0` as the next `$hi`.
macro_rules! adx_8x8_row {
    (
        $row_off:literal, $top_in:literal, $top_out:literal,
        $w0:literal, $w1:literal, $w2:literal, $w3:literal,
        $w4:literal, $w5:literal, $w6:literal, $hi:literal
    ) => {
        concat!(
            "movq ",
            $row_off,
            "({a}), %rdx\n",
            "mulxq 0({b}), %rax, ",
            $hi,
            "\n",
            "adcxq %rax, ",
            $w0,
            "\n",
            "movq ",
            $w0,
            ", ",
            $row_off,
            "({dst})\n",
            "mulxq 8({b}), %rax, ",
            $w0,
            "\n",
            "adoxq ",
            $hi,
            ", ",
            $w1,
            "\n",
            "adcxq %rax, ",
            $w1,
            "\n",
            "mulxq 16({b}), %rax, ",
            $hi,
            "\n",
            "adoxq ",
            $w0,
            ", ",
            $w2,
            "\n",
            "adcxq %rax, ",
            $w2,
            "\n",
            "mulxq 24({b}), %rax, ",
            $w0,
            "\n",
            "adoxq ",
            $hi,
            ", ",
            $w3,
            "\n",
            "adcxq %rax, ",
            $w3,
            "\n",
            "mulxq 32({b}), %rax, ",
            $hi,
            "\n",
            "adoxq ",
            $w0,
            ", ",
            $w4,
            "\n",
            "adcxq %rax, ",
            $w4,
            "\n",
            "mulxq 40({b}), %rax, ",
            $w0,
            "\n",
            "adoxq ",
            $hi,
            ", ",
            $w5,
            "\n",
            "adcxq %rax, ",
            $w5,
            "\n",
            "mulxq 48({b}), %rax, ",
            $hi,
            "\n",
            "adoxq ",
            $w0,
            ", ",
            $w6,
            "\n",
            "adcxq %rax, ",
            $w6,
            "\n",
            "mulxq 56({b}), %rax, ",
            $w0,
            "\n",
            "adoxq ",
            $top_in,
            "({dst}), ",
            $hi,
            "\n",
            "adcxq %rax, ",
            $hi,
            "\n",
            "movl $0, %eax\n",
            "adoxq %rax, ",
            $w0,
            "\n",
            "adcxq %rax, ",
            $w0,
            "\n",
            "movq ",
            $w0,
            ", ",
            $top_out,
            "({dst})\n",
        )
    };
}

/// Write the exact product of two eight-limb operands with a 7-register rotating
/// ADX window (`%r8..=%r15`), eliminating 49 of 56 destination reloads.
///
/// # Safety
///
/// `a` and `b` must each be readable for eight aligned initialized limbs, `dst`
/// must be writable for sixteen aligned limbs disjoint from both inputs, and the
/// executing CPU must support ADX and BMI2.
#[expect(
    clippy::inline_always,
    reason = "Inlining keeps the call-free register-window eight-by-eight kernel inline"
)]
#[inline(always)]
pub unsafe fn mul_8x8_adx_unchecked(dst: *mut Limb, a: *const Limb, b: *const Limb) {
    // SAFETY: caller guarantees aligned 8-limb inputs, disjoint 16-limb output,
    // and ADX+BMI2. Each row k >= 1 computes col[k..k+8] + a[k]*b <= (B^8-1) +
    // (B-1)*(B^8-1) = B^9 - B < B^9, so flushing OF and CF into hi7 cannot wrap
    // and leaves CF = OF = 0. Row 0 initializes dst[8]; each subsequent row reads
    // dst[k+7] initialized by row k-1 and writes dst[k] and dst[k+8].
    unsafe {
        asm!(
            // Row 0: a[0] * b[0..8] -> dst[0], (r8..r14) = col[1..8], dst[8] = col[8].
            "movq 0({a}), %rdx",
            "mulxq 0({b}), %rax, %r8",
            "movq %rax, 0({dst})",
            "mulxq 8({b}), %rax, %r9",
            "addq %rax, %r8",
            "mulxq 16({b}), %rax, %r10",
            "adcq %rax, %r9",
            "mulxq 24({b}), %rax, %r11",
            "adcq %rax, %r10",
            "mulxq 32({b}), %rax, %r12",
            "adcq %rax, %r11",
            "mulxq 40({b}), %rax, %r13",
            "adcq %rax, %r12",
            "mulxq 48({b}), %rax, %r14",
            "adcq %rax, %r13",
            "mulxq 56({b}), %rax, %r15",
            "adcq %rax, %r14",
            "adcq $0, %r15",
            "movq %r15, 64({dst})",
            "xorl %eax, %eax",
            adx_8x8_row!("8", "64", "72", "%r8", "%r9", "%r10", "%r11", "%r12", "%r13", "%r14", "%r15"),
            adx_8x8_row!("16", "72", "80", "%r9", "%r10", "%r11", "%r12", "%r13", "%r14", "%r15", "%r8"),
            adx_8x8_row!("24", "80", "88", "%r10", "%r11", "%r12", "%r13", "%r14", "%r15", "%r8", "%r9"),
            adx_8x8_row!("32", "88", "96", "%r11", "%r12", "%r13", "%r14", "%r15", "%r8", "%r9", "%r10"),
            adx_8x8_row!("40", "96", "104", "%r12", "%r13", "%r14", "%r15", "%r8", "%r9", "%r10", "%r11"),
            adx_8x8_row!("48", "104", "112", "%r13", "%r14", "%r15", "%r8", "%r9", "%r10", "%r11", "%r12"),
            adx_8x8_row!("56", "112", "120", "%r14", "%r15", "%r8", "%r9", "%r10", "%r11", "%r12", "%r13"),
            "movq %r15, 64({dst})",
            "movq %r8, 72({dst})",
            "movq %r9, 80({dst})",
            "movq %r10, 88({dst})",
            "movq %r11, 96({dst})",
            "movq %r12, 104({dst})",
            "movq %r13, 112({dst})",
            dst = in(reg) dst,
            a = in(reg) a,
            b = in(reg) b,
            out("rax") _,
            out("rdx") _,
            out("r8") _,
            out("r9") _,
            out("r10") _,
            out("r11") _,
            out("r12") _,
            out("r13") _,
            out("r14") _,
            out("r15") _,
            options(nostack, att_syntax)
        );
    }
}

/// Pipelined alternating-register ADX fixed-width row accumulation (even lengths).
macro_rules! define_pipelined_fixed_add_mul {
    ($name:ident, $len:literal, $(($even:literal, $odd:literal)),+ $(,)?) => {
        #[doc = concat!(
            "Multiply exactly ",
            stringify!($len),
            " source limbs by one scalar and add into the destination."
        )]
        ///
        /// # Safety
        ///
        #[doc = concat!(
            "`src` and `dst` must cover exactly ",
            stringify!($len),
            " aligned initialized source and writable destination limbs. ",
            "The spans must not overlap; the CPU must support ADX and BMI2."
        )]
        #[inline(always)]
        pub unsafe fn $name(dst: *mut Limb, src: *const Limb, scalar: Limb) -> Limb {
            let carry_hi: Limb;
            // SAFETY: aligned initialized disjoint spans cover every literal
            // offset, and the caller guarantees ADX/BMI2. Products plus two
            // limbs are <= B^2-1. Each output consumes both incoming carries;
            // flushing CF and OF gives the high limb. All clobbers are outputs.
            unsafe {
                asm!(
                    "xorl %r10d, %r10d",
                    $(
                        concat!("mulxq ", stringify!($even), "({src}), %r8, %r9"),
                        "adcxq %r10, %r8",
                        concat!("adoxq ", stringify!($even), "({dst}), %r8"),
                        concat!("mulxq ", stringify!($odd), "({src}), %r11, %r10"),
                        concat!("movq %r8, ", stringify!($even), "({dst})"),
                        "adcxq %r9, %r11",
                        concat!("adoxq ", stringify!($odd), "({dst}), %r11"),
                        concat!("movq %r11, ", stringify!($odd), "({dst})"),
                    )+
                    "movl $0, %r11d",
                    "adcxq %r11, %r10",
                    "adoxq %r11, %r10",
                    "movq %r10, {carry_hi}",
                    carry_hi = out(reg) carry_hi,
                    src = in(reg) src,
                    dst = in(reg) dst,
                    in("rdx") scalar,
                    out("r8") _,
                    out("r9") _,
                    out("r10") _,
                    out("r11") _,
                    options(nostack, att_syntax)
                );
            }
            carry_hi
        }
    };
}

/// Pipelined alternating-register ADX fixed-width row accumulation (odd lengths).
macro_rules! define_pipelined_fixed_add_mul_odd {
    ($name:ident, $len:literal, $(($even:literal, $odd:literal)),+; $last:literal $(,)?) => {
        #[doc = concat!(
            "Multiply exactly ",
            stringify!($len),
            " source limbs by one scalar and add into the destination."
        )]
        ///
        /// # Safety
        ///
        #[doc = concat!(
            "`src` and `dst` must cover exactly ",
            stringify!($len),
            " aligned initialized source and writable destination limbs. ",
            "The spans must not overlap; the CPU must support ADX and BMI2."
        )]
        #[inline(always)]
        pub unsafe fn $name(dst: *mut Limb, src: *const Limb, scalar: Limb) -> Limb {
            let carry_hi: Limb;
            // SAFETY: aligned initialized disjoint spans cover every literal
            // offset, and the caller guarantees ADX/BMI2. Products plus two
            // limbs are <= B^2-1. The odd tail consumes the preceding high limb;
            // flushing CF and OF gives the high limb. All clobbers are outputs.
            unsafe {
                asm!(
                    "xorl %r10d, %r10d",
                    $(
                        concat!("mulxq ", stringify!($even), "({src}), %r8, %r9"),
                        "adcxq %r10, %r8",
                        concat!("adoxq ", stringify!($even), "({dst}), %r8"),
                        concat!("mulxq ", stringify!($odd), "({src}), %r11, %r10"),
                        concat!("movq %r8, ", stringify!($even), "({dst})"),
                        "adcxq %r9, %r11",
                        concat!("adoxq ", stringify!($odd), "({dst}), %r11"),
                        concat!("movq %r11, ", stringify!($odd), "({dst})"),
                    )+
                    concat!("mulxq ", stringify!($last), "({src}), %r8, %r9"),
                    "adcxq %r10, %r8",
                    concat!("adoxq ", stringify!($last), "({dst}), %r8"),
                    concat!("movq %r8, ", stringify!($last), "({dst})"),
                    "movl $0, %r11d",
                    "adcxq %r11, %r9",
                    "adoxq %r11, %r9",
                    "movq %r9, {carry_hi}",
                    carry_hi = out(reg) carry_hi,
                    src = in(reg) src,
                    dst = in(reg) dst,
                    in("rdx") scalar,
                    out("r8") _,
                    out("r9") _,
                    out("r10") _,
                    out("r11") _,
                    options(nostack, att_syntax)
                );
            }
            carry_hi
        }
    };
}

define_pipelined_fixed_add_mul!(add_mul_4_limbs_unchecked, 4, (0, 8), (16, 24));
define_pipelined_fixed_add_mul_odd!(add_mul_5_limbs_unchecked, 5, (0, 8), (16, 24); 32);
define_pipelined_fixed_add_mul!(add_mul_6_limbs_unchecked, 6, (0, 8), (16, 24), (32, 40));
define_pipelined_fixed_add_mul_odd!(
    add_mul_7_limbs_unchecked,
    7,
    (0, 8),
    (16, 24),
    (32, 40);
    48
);
define_pipelined_fixed_add_mul!(
    add_mul_8_limbs_unchecked,
    8,
    (0, 8),
    (16, 24),
    (32, 40),
    (48, 56)
);
define_pipelined_fixed_add_mul_odd!(
    add_mul_9_limbs_unchecked,
    9,
    (0, 8),
    (16, 24),
    (32, 40),
    (48, 56);
    64
);
define_pipelined_fixed_add_mul!(
    add_mul_10_limbs_unchecked,
    10,
    (0, 8),
    (16, 24),
    (32, 40),
    (48, 56),
    (64, 72)
);
define_pipelined_fixed_add_mul_odd!(
    add_mul_11_limbs_unchecked,
    11,
    (0, 8),
    (16, 24),
    (32, 40),
    (48, 56),
    (64, 72);
    80
);
define_pipelined_fixed_add_mul!(
    add_mul_12_limbs_unchecked,
    12,
    (0, 8),
    (16, 24),
    (32, 40),
    (48, 56),
    (64, 72),
    (80, 88)
);
define_pipelined_fixed_add_mul_odd!(
    add_mul_13_limbs_unchecked,
    13,
    (0, 8),
    (16, 24),
    (32, 40),
    (48, 56),
    (64, 72),
    (80, 88);
    96
);
define_pipelined_fixed_add_mul!(
    add_mul_14_limbs_unchecked,
    14,
    (0, 8),
    (16, 24),
    (32, 40),
    (48, 56),
    (64, 72),
    (80, 88),
    (96, 104)
);
define_pipelined_fixed_add_mul_odd!(
    add_mul_15_limbs_unchecked,
    15,
    (0, 8),
    (16, 24),
    (32, 40),
    (48, 56),
    (64, 72),
    (80, 88),
    (96, 104);
    112
);
define_pipelined_fixed_add_mul!(
    add_mul_16_limbs_unchecked,
    16,
    (0, 8),
    (16, 24),
    (32, 40),
    (48, 56),
    (64, 72),
    (80, 88),
    (96, 104),
    (112, 120)
);
define_pipelined_fixed_add_mul_odd!(
    add_mul_17_limbs_unchecked,
    17,
    (0, 8),
    (16, 24),
    (32, 40),
    (48, 56),
    (64, 72),
    (80, 88),
    (96, 104),
    (112, 120);
    128
);

/// Write-only fixed two-row initializer keeping the previous row-1 low limb in `%rcx`
/// so destination memory is never reloaded.
macro_rules! define_fixed_mul_two {
    ($name:ident, $len:literal, $close0:literal, $close1:literal, $($offset:literal),+ $(,)?) => {
        #[doc = concat!(
            "Write the first two rows of a basecase product with an exactly ",
            stringify!($len),
            "-limb inner operand."
        )]
        ///
        /// # Safety
        ///
        #[doc = concat!(
            "`src` must cover ",
            stringify!($len),
            " aligned initialized limbs and `dst` must cover ",
            stringify!($len),
            " + 2 aligned writable limbs, which may be uninitialized. ",
            "The spans must not overlap; the CPU must support BMI2."
        )]
        #[inline(always)]
        pub unsafe fn $name(
            dst: *mut Limb,
            src: *const Limb,
            low_scalar: Limb,
            high_scalar: Limb,
        ) {
            // SAFETY: caller provides disjoint aligned spans and BMI2. %r8 and
            // %r9 hold row-0 and row-1 carries (<= low_scalar and <= high_scalar);
            // %rcx holds the previous row-1 low limb so dst is write-only. Each
            // limb sum is <= (scalar+1)*B-1 < B^2 and the total fits width+2 limbs.
            unsafe {
                asm!(
                    "movq 0({src}), %rdx",
                    "mulxq {low_scalar}, %r10, %r8",
                    "movq %r10, 0({dst})",
                    "mulxq {high_scalar}, %rcx, %r9",
                    $(
                        concat!("movq ", stringify!($offset), "({src}), %rdx"),
                        "mulxq {low_scalar}, %r10, %r11",
                        "addq %r8, %r10",
                        "adcq $0, %r11",
                        "addq %rcx, %r10",
                        "adcq $0, %r11",
                        concat!("movq %r10, ", stringify!($offset), "({dst})"),
                        "movq %r11, %r8",
                        "mulxq {high_scalar}, %rcx, %r11",
                        "addq %r9, %rcx",
                        "adcq $0, %r11",
                        "movq %r11, %r9",
                    )+
                    "addq %r8, %rcx",
                    "adcq $0, %r9",
                    concat!("movq %rcx, ", stringify!($close0), "({dst})"),
                    concat!("movq %r9, ", stringify!($close1), "({dst})"),
                    src = in(reg) src,
                    dst = in(reg) dst,
                    low_scalar = in(reg) low_scalar,
                    high_scalar = in(reg) high_scalar,
                    out("rcx") _,
                    out("rdx") _,
                    out("r8") _,
                    out("r9") _,
                    out("r10") _,
                    out("r11") _,
                    options(nostack, att_syntax)
                );
            }
        }
    };
}

define_fixed_mul_two!(mul_2x4_limbs_unchecked, 4, 32, 40, 8, 16, 24);
define_fixed_mul_two!(mul_2x5_limbs_unchecked, 5, 40, 48, 8, 16, 24, 32);
define_fixed_mul_two!(mul_2x6_limbs_unchecked, 6, 48, 56, 8, 16, 24, 32, 40);
define_fixed_mul_two!(mul_2x7_limbs_unchecked, 7, 56, 64, 8, 16, 24, 32, 40, 48);
define_fixed_mul_two!(
    mul_2x8_limbs_unchecked,
    8,
    64,
    72,
    8,
    16,
    24,
    32,
    40,
    48,
    56
);
define_fixed_mul_two!(
    mul_2x9_limbs_unchecked,
    9,
    72,
    80,
    8,
    16,
    24,
    32,
    40,
    48,
    56,
    64
);
define_fixed_mul_two!(
    mul_2x10_limbs_unchecked,
    10,
    80,
    88,
    8,
    16,
    24,
    32,
    40,
    48,
    56,
    64,
    72
);
define_fixed_mul_two!(
    mul_2x11_limbs_unchecked,
    11,
    88,
    96,
    8,
    16,
    24,
    32,
    40,
    48,
    56,
    64,
    72,
    80
);
define_fixed_mul_two!(
    mul_2x12_limbs_unchecked,
    12,
    96,
    104,
    8,
    16,
    24,
    32,
    40,
    48,
    56,
    64,
    72,
    80,
    88
);
define_fixed_mul_two!(
    mul_2x13_limbs_unchecked,
    13,
    104,
    112,
    8,
    16,
    24,
    32,
    40,
    48,
    56,
    64,
    72,
    80,
    88,
    96
);
