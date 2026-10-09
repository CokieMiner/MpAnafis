//! `AArch64` register-resident fixed-width `4x4` and `8x8` multiplication kernels.
//!
//! `mul_4x4_unchecked` loads all 8 operand limbs once and keeps the entire
//! 16-product schoolbook accumulation in 18 caller-saved GPRs with zero stack
//! spills and zero memory reloads. `mul_8x8_unchecked` composes four `4x4`
//! products with one reusable 8-limb stack buffer.

use core::{arch::asm, mem::MaybeUninit};

use core_anafis::Limb;

use super::ArchKernels;

/// Writes the complete 8-limb product `a[0..4] * b[0..4]` into `dst[0..8]`.
///
/// # Safety
///
/// `a` and `b` must each cover 4 aligned, initialized readable limbs; `dst` must
/// cover 8 aligned writable limbs disjoint from both inputs.
#[expect(
    clippy::inline_always,
    reason = "Inlining keeps the 18-GPR zero-spill 4x4 product directly inside schoolbook, Karatsuba, and 8x8 callers"
)]
#[inline(always)]
pub unsafe fn mul_4x4_unchecked(dst: *mut Limb, a: *const Limb, b: *const Limb) {
    // SAFETY: caller provides 4 initialized limbs at `a` and `b` and 8 disjoint
    // writable limbs at `dst`. Each row preserves `(sum_{j<=k} a[j]*B^j) * b < B^(k+5)`,
    // proving the closing `adc` of every row cannot overflow.
    unsafe {
        asm!(
            "ldp {a0}, {a1}, [{a}]",
            "ldp {a2}, {a3}, [{a}, #16]",
            "ldp {b0}, {b1}, [{b}]",
            "ldp {b2}, {b3}, [{b}, #16]",

            // Row 0: (t0, t1, t2, t3, t4) = a0 * (b0..b3)
            "mul {t0}, {a0}, {b0}",
            "umulh {t1}, {a0}, {b0}",
            "mul {l0}, {a0}, {b1}",
            "umulh {t2}, {a0}, {b1}",
            "mul {l1}, {a0}, {b2}",
            "umulh {t3}, {a0}, {b2}",
            "mul {l2}, {a0}, {b3}",
            "umulh {t4}, {a0}, {b3}",
            "adds {t1}, {t1}, {l0}",
            "adcs {t2}, {t2}, {l1}",
            "adcs {t3}, {t3}, {l2}",
            "adc {t4}, {t4}, xzr",
            "str {t0}, [{dst}]",

            // Row 1: (t1, t2, t3, t4, t0) += a1 * (b0..b3) (t0 reused as limb 5)
            "mul {l0}, {a1}, {b0}",
            "mul {l1}, {a1}, {b1}",
            "mul {l2}, {a1}, {b2}",
            "mul {l3}, {a1}, {b3}",
            "adds {t1}, {t1}, {l0}",
            "adcs {t2}, {t2}, {l1}",
            "adcs {t3}, {t3}, {l2}",
            "adcs {t4}, {t4}, {l3}",
            "adc {t0}, xzr, xzr",
            "umulh {l0}, {a1}, {b0}",
            "umulh {l1}, {a1}, {b1}",
            "umulh {l2}, {a1}, {b2}",
            "umulh {l3}, {a1}, {b3}",
            "adds {t2}, {t2}, {l0}",
            "adcs {t3}, {t3}, {l1}",
            "adcs {t4}, {t4}, {l2}",
            "adc {t0}, {t0}, {l3}",
            "str {t1}, [{dst}, #8]",

            // Row 2: (t2, t3, t4, t0, t1) += a2 * (b0..b3) (t1 reused as limb 6)
            "mul {l0}, {a2}, {b0}",
            "mul {l1}, {a2}, {b1}",
            "mul {l2}, {a2}, {b2}",
            "mul {l3}, {a2}, {b3}",
            "adds {t2}, {t2}, {l0}",
            "adcs {t3}, {t3}, {l1}",
            "adcs {t4}, {t4}, {l2}",
            "adcs {t0}, {t0}, {l3}",
            "adc {t1}, xzr, xzr",
            "umulh {l0}, {a2}, {b0}",
            "umulh {l1}, {a2}, {b1}",
            "umulh {l2}, {a2}, {b2}",
            "umulh {l3}, {a2}, {b3}",
            "adds {t3}, {t3}, {l0}",
            "adcs {t4}, {t4}, {l1}",
            "adcs {t0}, {t0}, {l2}",
            "adc {t1}, {t1}, {l3}",
            "str {t2}, [{dst}, #16]",

            // Row 3: (t3, t4, t0, t1, t2) += a3 * (b0..b3) (t2 reused as limb 7)
            "mul {l0}, {a3}, {b0}",
            "mul {l1}, {a3}, {b1}",
            "mul {l2}, {a3}, {b2}",
            "mul {l3}, {a3}, {b3}",
            "adds {t3}, {t3}, {l0}",
            "adcs {t4}, {t4}, {l1}",
            "adcs {t0}, {t0}, {l2}",
            "adcs {t1}, {t1}, {l3}",
            "adc {t2}, xzr, xzr",
            "umulh {l0}, {a3}, {b0}",
            "umulh {l1}, {a3}, {b1}",
            "umulh {l2}, {a3}, {b2}",
            "umulh {l3}, {a3}, {b3}",
            "adds {t4}, {t4}, {l0}",
            "adcs {t0}, {t0}, {l1}",
            "adcs {t1}, {t1}, {l2}",
            "adc {t2}, {t2}, {l3}",
            "str {t3}, [{dst}, #24]",
            "stp {t4}, {t0}, [{dst}, #32]",
            "stp {t1}, {t2}, [{dst}, #48]",

            dst = in(reg) dst,
            a = in(reg) a,
            b = in(reg) b,
            a0 = out(reg) _,
            a1 = out(reg) _,
            a2 = out(reg) _,
            a3 = out(reg) _,
            b0 = out(reg) _,
            b1 = out(reg) _,
            b2 = out(reg) _,
            b3 = out(reg) _,
            t0 = out(reg) _,
            t1 = out(reg) _,
            t2 = out(reg) _,
            t3 = out(reg) _,
            t4 = out(reg) _,
            l0 = out(reg) _,
            l1 = out(reg) _,
            l2 = out(reg) _,
            l3 = out(reg) _,
            options(nostack)
        );
    }
}

/// Writes the complete 16-limb product `a[0..8] * b[0..8]` into `dst[0..16]`.
///
/// # Safety
///
/// `a` and `b` must each cover 8 aligned, initialized readable limbs; `dst` must
/// cover 16 aligned writable limbs disjoint from both inputs.
#[inline]
pub unsafe fn mul_8x8_unchecked(dst: *mut Limb, a: *const Limb, b: *const Limb) {
    let mut cross = [MaybeUninit::<Limb>::uninit(); 8];
    let cross_ptr = cross.as_mut_ptr().cast::<Limb>();
    // SAFETY: `a` and `b` cover 8 initialized limbs and `dst` covers 16 disjoint
    // writable limbs. The two 4x4 diagonal products initialize `dst[0..16]`, then
    // each cross product initializes `cross[0..8]` and adds into `dst[4..12]` with
    // binary carry propagated into `dst[12..16]`.
    unsafe {
        mul_4x4_unchecked(dst, a, b);
        mul_4x4_unchecked(dst.add(8), a.add(4), b.add(4));

        mul_4x4_unchecked(cross_ptr, a, b.add(4));
        let carry0 = ArchKernels::add_limbs_unchecked(dst.add(4), cross_ptr, 8);
        let _ = ArchKernels::propagate_carry_unchecked(dst.add(12), 4, carry0);

        mul_4x4_unchecked(cross_ptr, a.add(4), b);
        let carry1 = ArchKernels::add_limbs_unchecked(dst.add(4), cross_ptr, 8);
        let overflow = ArchKernels::propagate_carry_unchecked(dst.add(12), 4, carry1);
        debug_assert_eq!(overflow, 0, "8x8 product fits 16 limbs");
    }
}
