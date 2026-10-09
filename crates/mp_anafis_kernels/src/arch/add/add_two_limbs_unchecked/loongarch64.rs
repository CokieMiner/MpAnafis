//! `LoongArch64` dual independent addition kernel.
//!
//! Interleaves two independent flagless `sltu` carry chains (`carry_a`, `carry_b`)
//! across 31 GPRs to maximize instruction-level parallelism.

use core::arch::asm;

use core_anafis::Limb;

/// Computes `dst_a += src_a` and `dst_b += src_b` over `len` limbs and returns
/// `(carry_a, carry_b)`.
///
/// # Safety
///
/// For nonzero `len`, all four pointers cover `len` aligned initialized limbs
/// within `isize::MAX` bytes; destinations are writable and disjoint from each
/// other and from the opposite source (exact self-aliasing permitted).
#[expect(
    clippy::inline_always,
    reason = "Inlining keeps dual independent carry chains at Toom and SSA callers"
)]
#[inline(always)]
pub unsafe fn add_two_limbs_unchecked(
    dst_a: *mut Limb,
    src_a: *const Limb,
    dst_b: *mut Limb,
    src_b: *const Limb,
    len: usize,
) -> (Limb, Limb) {
    if len == 0 {
        return (0, 0);
    }
    let mut carry_a: Limb = 0;
    let mut carry_b: Limb = 0;
    let chunks = len >> 1;
    let rem = len & 1;
    // SAFETY: `2 * chunks + rem == len` bounds all accesses. Each limb's inputs
    // are read before either destination is written, preserving exact self-aliasing.
    unsafe {
        asm!(
            "beqz {chunks}, 1f",
            ".p2align 4",
            "2:",
            // Limb 0
            "ld.d {ta}, {sa}, 0",
            "ld.d {da0}, {da}, 0",
            "ld.d {tb}, {sb}, 0",
            "ld.d {db0}, {db}, 0",
            "add.d {da0}, {da0}, {ta}",
            "sltu {c0}, {da0}, {ta}",
            "add.d {db0}, {db0}, {tb}",
            "sltu {d0}, {db0}, {tb}",
            "add.d {da0}, {da0}, {carry_a}",
            "sltu {c1}, {da0}, {carry_a}",
            "add.d {db0}, {db0}, {carry_b}",
            "sltu {d1}, {db0}, {carry_b}",
            "or {carry_a}, {c0}, {c1}",
            "or {carry_b}, {d0}, {d1}",
            "st.d {da0}, {da}, 0",
            "st.d {db0}, {db}, 0",
            // Limb 1
            "ld.d {ta}, {sa}, 8",
            "ld.d {da0}, {da}, 8",
            "ld.d {tb}, {sb}, 8",
            "ld.d {db0}, {db}, 8",
            "add.d {da0}, {da0}, {ta}",
            "sltu {c0}, {da0}, {ta}",
            "add.d {db0}, {db0}, {tb}",
            "sltu {d0}, {db0}, {tb}",
            "add.d {da0}, {da0}, {carry_a}",
            "sltu {c1}, {da0}, {carry_a}",
            "add.d {db0}, {db0}, {carry_b}",
            "sltu {d1}, {db0}, {carry_b}",
            "or {carry_a}, {c0}, {c1}",
            "or {carry_b}, {d0}, {d1}",
            "st.d {da0}, {da}, 8",
            "st.d {db0}, {db}, 8",
            "addi.d {da}, {da}, 16",
            "addi.d {sa}, {sa}, 16",
            "addi.d {db}, {db}, 16",
            "addi.d {sb}, {sb}, 16",
            "addi.d {chunks}, {chunks}, -1",
            "bnez {chunks}, 2b",

            "1:",
            "beqz {rem}, 3f",
            "ld.d {ta}, {sa}, 0",
            "ld.d {da0}, {da}, 0",
            "ld.d {tb}, {sb}, 0",
            "ld.d {db0}, {db}, 0",
            "add.d {da0}, {da0}, {ta}",
            "sltu {c0}, {da0}, {ta}",
            "add.d {db0}, {db0}, {tb}",
            "sltu {d0}, {db0}, {tb}",
            "add.d {da0}, {da0}, {carry_a}",
            "sltu {c1}, {da0}, {carry_a}",
            "add.d {db0}, {db0}, {carry_b}",
            "sltu {d1}, {db0}, {carry_b}",
            "or {carry_a}, {c0}, {c1}",
            "or {carry_b}, {d0}, {d1}",
            "st.d {da0}, {da}, 0",
            "st.d {db0}, {db}, 0",
            "3:",

            da = inout(reg) dst_a => _,
            sa = inout(reg) src_a => _,
            db = inout(reg) dst_b => _,
            sb = inout(reg) src_b => _,
            chunks = inout(reg) chunks => _,
            rem = in(reg) rem,
            carry_a = inout(reg) carry_a,
            carry_b = inout(reg) carry_b,
            ta = out(reg) _,
            da0 = out(reg) _,
            tb = out(reg) _,
            db0 = out(reg) _,
            c0 = out(reg) _,
            c1 = out(reg) _,
            d0 = out(reg) _,
            d1 = out(reg) _,
            options(nostack)
        );
    }
    (carry_a, carry_b)
}
