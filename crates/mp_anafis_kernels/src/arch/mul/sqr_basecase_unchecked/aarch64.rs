//! `AArch64` register-resident fixed-width (`N = 2, 3, 4`) and basecase squaring kernels.
//!
//! Fixed widths `2, 3, 4` stay 100% register-resident using `mul`/`umulh`,
//! `adds`/`adcs`, and pair loads/stores (`ldp`/`stp`). Larger widths (`>= 9`)
//! use the `AArch64` assembly `add_mul_limbs_unchecked` triangle pass followed
//! by an `AArch64` assembly fused doubling + diagonal addition loop using
//! single-cycle `extr` and an unbroken `adcs` carry chain.

use core::arch::asm;

use core_anafis::Limb;

use super::ArchKernels;

/// Writes the four-limb square of a two-limb operand.
///
/// # Safety
///
/// `a` must cover 2 aligned, initialized readable limbs, `dst` must cover 4
/// aligned writable limbs, and they must not overlap.
#[expect(
    clippy::inline_always,
    reason = "Inlining exposes the fixed 2-limb square at schoolbook callers"
)]
#[inline(always)]
pub unsafe fn sqr_2_unchecked(dst: *mut Limb, a: *const Limb) {
    // SAFETY: caller provides 2 initialized limbs at `a` and 4 disjoint writable limbs at `dst`.
    unsafe {
        asm!(
            "ldp {a0}, {a1}, [{a}]",
            "mul {t1}, {a0}, {a1}",
            "umulh {t2}, {a0}, {a1}",
            "adds {t1}, {t1}, {t1}",
            "adcs {t2}, {t2}, {t2}",
            "adc {t3}, xzr, xzr",
            "mul {t0}, {a0}, {a0}",
            "umulh {l0}, {a0}, {a0}",
            "mul {l1}, {a1}, {a1}",
            "umulh {h1}, {a1}, {a1}",
            "adds {t1}, {t1}, {l0}",
            "adcs {t2}, {t2}, {l1}",
            "adc {t3}, {t3}, {h1}",
            "stp {t0}, {t1}, [{dst}]",
            "stp {t2}, {t3}, [{dst}, #16]",
            dst = in(reg) dst,
            a = in(reg) a,
            a0 = out(reg) _,
            a1 = out(reg) _,
            t0 = out(reg) _,
            t1 = out(reg) _,
            t2 = out(reg) _,
            t3 = out(reg) _,
            l0 = out(reg) _,
            l1 = out(reg) _,
            h1 = out(reg) _,
            options(nostack)
        );
    }
}

/// Writes the six-limb square of a three-limb operand.
///
/// # Safety
///
/// `a` must cover 3 aligned, initialized readable limbs, `dst` must cover 6
/// aligned writable limbs, and they must not overlap.
#[expect(
    clippy::inline_always,
    reason = "Inlining exposes the fixed 3-limb square at schoolbook callers"
)]
#[inline(always)]
pub unsafe fn sqr_3_unchecked(dst: *mut Limb, a: *const Limb) {
    // SAFETY: caller provides 3 initialized limbs at `a` and 6 disjoint writable limbs at `dst`.
    unsafe {
        asm!(
            "ldp {a0}, {a1}, [{a}]",
            "ldr {a2}, [{a}, #16]",
            "mul {t1}, {a0}, {a1}",
            "umulh {t2}, {a0}, {a1}",
            "mul {l0}, {a0}, {a2}",
            "umulh {t3}, {a0}, {a2}",
            "mul {l1}, {a1}, {a2}",
            "umulh {t4}, {a1}, {a2}",
            "adds {t2}, {t2}, {l0}",
            "adcs {t3}, {t3}, {l1}",
            "adc {t4}, {t4}, xzr",
            "adds {t1}, {t1}, {t1}",
            "adcs {t2}, {t2}, {t2}",
            "adcs {t3}, {t3}, {t3}",
            "adcs {t4}, {t4}, {t4}",
            "adc {t5}, xzr, xzr",
            "mul {t0}, {a0}, {a0}",
            "umulh {l0}, {a0}, {a0}",
            "mul {l1}, {a1}, {a1}",
            "umulh {l2}, {a1}, {a1}",
            "mul {h0}, {a2}, {a2}",
            "umulh {h1}, {a2}, {a2}",
            "adds {t1}, {t1}, {l0}",
            "adcs {t2}, {t2}, {l1}",
            "adcs {t3}, {t3}, {l2}",
            "adcs {t4}, {t4}, {h0}",
            "adc {t5}, {t5}, {h1}",
            "stp {t0}, {t1}, [{dst}]",
            "stp {t2}, {t3}, [{dst}, #16]",
            "stp {t4}, {t5}, [{dst}, #32]",
            dst = in(reg) dst,
            a = in(reg) a,
            a0 = out(reg) _,
            a1 = out(reg) _,
            a2 = out(reg) _,
            t0 = out(reg) _,
            t1 = out(reg) _,
            t2 = out(reg) _,
            t3 = out(reg) _,
            t4 = out(reg) _,
            t5 = out(reg) _,
            l0 = out(reg) _,
            l1 = out(reg) _,
            l2 = out(reg) _,
            h0 = out(reg) _,
            h1 = out(reg) _,
            options(nostack)
        );
    }
}

/// Writes the eight-limb square of a four-limb operand.
///
/// # Safety
///
/// `a` must cover 4 aligned, initialized readable limbs, `dst` must cover 8
/// aligned writable limbs, and they must not overlap.
#[expect(
    clippy::inline_always,
    reason = "Inlining exposes the fixed 4-limb square at schoolbook callers"
)]
#[inline(always)]
pub unsafe fn sqr_4_unchecked(dst: *mut Limb, a: *const Limb) {
    // SAFETY: caller provides 4 initialized limbs at `a` and 8 disjoint writable limbs at `dst`.
    unsafe {
        asm!(
            "ldp {a0}, {a1}, [{a}]",
            "ldp {a2}, {a3}, [{a}, #16]",

            // Off-diagonals a0*(a1, a2, a3) -> (t1..t4).
            "mul {t1}, {a0}, {a1}",
            "umulh {t2}, {a0}, {a1}",
            "mul {l0}, {a0}, {a2}",
            "umulh {t3}, {a0}, {a2}",
            "mul {l1}, {a0}, {a3}",
            "umulh {t4}, {a0}, {a3}",
            "adds {t2}, {t2}, {l0}",
            "adcs {t3}, {t3}, {l1}",
            "adc {t4}, {t4}, xzr",

            // Off-diagonals a1*(a2, a3) -> add into (t3, t4, t5).
            "mul {l0}, {a1}, {a2}",
            "umulh {l1}, {a1}, {a2}",
            "mul {l2}, {a1}, {a3}",
            "umulh {t5}, {a1}, {a3}",
            "adds {l1}, {l1}, {l2}",
            "adc {t5}, {t5}, xzr",
            "adds {t3}, {t3}, {l0}",
            "adcs {t4}, {t4}, {l1}",
            "adc {t5}, {t5}, xzr",

            // Off-diagonal a2*a3 -> add into (t5, t6).
            "mul {l0}, {a2}, {a3}",
            "umulh {t6}, {a2}, {a3}",
            "adds {t5}, {t5}, {l0}",
            "adc {t6}, {t6}, xzr",

            // Double off-diagonals into (t1..t7).
            "adds {t1}, {t1}, {t1}",
            "adcs {t2}, {t2}, {t2}",
            "adcs {t3}, {t3}, {t3}",
            "adcs {t4}, {t4}, {t4}",
            "adcs {t5}, {t5}, {t5}",
            "adcs {t6}, {t6}, {t6}",
            "adc {t7}, xzr, xzr",

            // Add diagonal squares a0^2..a3^2 into (t0..t7).
            "mul {t0}, {a0}, {a0}",
            "umulh {l0}, {a0}, {a0}",
            "mul {l1}, {a1}, {a1}",
            "umulh {l2}, {a1}, {a1}",
            "mul {l3}, {a2}, {a2}",
            "umulh {h2}, {a2}, {a2}",
            "mul {h3}, {a3}, {a3}",
            "umulh {a0}, {a3}, {a3}",
            "adds {t1}, {t1}, {l0}",
            "adcs {t2}, {t2}, {l1}",
            "adcs {t3}, {t3}, {l2}",
            "adcs {t4}, {t4}, {l3}",
            "adcs {t5}, {t5}, {h2}",
            "adcs {t6}, {t6}, {h3}",
            "adc {t7}, {t7}, {a0}",

            "stp {t0}, {t1}, [{dst}]",
            "stp {t2}, {t3}, [{dst}, #16]",
            "stp {t4}, {t5}, [{dst}, #32]",
            "stp {t6}, {t7}, [{dst}, #48]",

            dst = in(reg) dst,
            a = in(reg) a,
            a0 = out(reg) _,
            a1 = out(reg) _,
            a2 = out(reg) _,
            a3 = out(reg) _,
            t0 = out(reg) _,
            t1 = out(reg) _,
            t2 = out(reg) _,
            t3 = out(reg) _,
            t4 = out(reg) _,
            t5 = out(reg) _,
            t6 = out(reg) _,
            t7 = out(reg) _,
            l0 = out(reg) _,
            l1 = out(reg) _,
            l2 = out(reg) _,
            l3 = out(reg) _,
            h2 = out(reg) _,
            h3 = out(reg) _,
            options(nostack)
        );
    }
}

/// Writes the complete square `a^2` into `2 * len` limbs on `AArch64`.
///
/// # Safety
///
/// `a` must cover `len` aligned initialized readable limbs. `dst` must cover
/// `2 * len` aligned writable limbs, disjoint from `a`; its contents may be
/// uninitialized. The complete output byte span must fit in `isize::MAX`.
/// `len == 0` performs no pointer access.
pub unsafe fn sqr_basecase_unchecked(dst: *mut Limb, a: *const Limb, len: usize) {
    // SAFETY: each width arm reads `len` initialized limbs and writes `2 * len` disjoint limbs.
    unsafe {
        match len {
            0 => return,
            1 => {
                let limb = *a;
                let (low, high) = ArchKernels::mul_limb_lo_hi(limb, limb);
                *dst = low;
                *dst.add(1) = high;
                return;
            }
            2 => return sqr_2_unchecked(dst, a),
            3 => return sqr_3_unchecked(dst, a),
            4 => return sqr_4_unchecked(dst, a),
            _ => {}
        }
    }

    let add_mul_limbs = ArchKernels::selected_add_mul_limbs_unchecked();
    // SAFETY: `len >= 9`, `2 * len` limbs fit `isize::MAX`, and `dst` is disjoint from `a`.
    // The triangle pass initializes `dst[0..2*len - 1]`; the fused ASM doubling + diagonal
    // loop reads `dst[0..2*len - 1]` and `a[0..len]` and writes all `2 * len` final limbs.
    unsafe {
        let last = len.unchecked_sub(1);
        *dst = 0;
        let mut carry = 0;
        let scalar = *a;
        for column in 1..len {
            let (low, high) = ArchKernels::mul_limb_lo_hi(*a.add(column), scalar);
            let (sum, overflow) = low.overflowing_add(carry);
            *dst.add(column) = sum;
            carry = high.unchecked_add(Limb::from(overflow));
        }
        *dst.add(len) = carry;

        for row in 1..last {
            let column = row.unchecked_mul(2).unchecked_add(1);
            let remaining = last.unchecked_sub(row);
            let row_carry = add_mul_limbs(
                dst.add(column),
                a.add(row.unchecked_add(1)),
                remaining,
                *a.add(row),
            );
            *dst.add(row.unchecked_add(len)) = row_carry;
        }

        // Fused `a^2 = 2 * T + sum_i a[i]^2 * B^(2i)` in one unbroken `adcs` pass.
        asm!(
            "mov {shift_c}, xzr",
            "adds xzr, xzr, xzr",                        // Clear C flag before loop
            "1:",
            "ldp {t_lo}, {t_hi}, [{dst_r}], #16",
            "ldr {ai}, [{a}], #8",
            "orr {d_lo}, {shift_c}, {t_lo}, lsl #1",
            "extr {d_hi}, {t_hi}, {t_lo}, #63",
            "lsr {shift_c}, {t_hi}, #63",
            "mul {s_lo}, {ai}, {ai}",
            "umulh {s_hi}, {ai}, {ai}",
            "adcs {d_lo}, {d_lo}, {s_lo}",
            "adcs {d_hi}, {d_hi}, {s_hi}",
            "stp {d_lo}, {d_hi}, [{dst_w}], #16",
            "sub {count}, {count}, #1",
            "cbnz {count}, 1b",

            // Final diagonal `i = len - 1`: `dst[2*len - 1]` is uninitialized.
            "ldr {t_lo}, [{dst_r}]",
            "ldr {ai}, [{a}]",
            "orr {d_lo}, {shift_c}, {t_lo}, lsl #1",
            "lsr {d_hi}, {t_lo}, #63",
            "mul {s_lo}, {ai}, {ai}",
            "umulh {s_hi}, {ai}, {ai}",
            "adcs {d_lo}, {d_lo}, {s_lo}",
            "adc {d_hi}, {d_hi}, {s_hi}",
            "stp {d_lo}, {d_hi}, [{dst_w}]",

            dst_r = inout(reg) dst => _,
            dst_w = inout(reg) dst => _,
            a = inout(reg) a => _,
            count = inout(reg) last => _,
            shift_c = out(reg) _,
            t_lo = out(reg) _,
            t_hi = out(reg) _,
            ai = out(reg) _,
            d_lo = out(reg) _,
            d_hi = out(reg) _,
            s_lo = out(reg) _,
            s_hi = out(reg) _,
            options(nostack)
        );
    }
}
