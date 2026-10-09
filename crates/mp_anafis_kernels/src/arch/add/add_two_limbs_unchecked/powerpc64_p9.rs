//! `PowerPC64` POWER9/POWER10 dual-carry independent addition kernel.
//!
//! Runs `dst_a += src_a` along `XER[CA]` (`adde`) and `dst_b += src_b` along
//! `XER[OV]` (`addex`) simultaneously in a single 4-way unrolled CTR loop.

use core::arch::asm;

use core_anafis::Limb;

/// Computes `dst_a += src_a` and `dst_b += src_b` over `len` limbs and returns
/// `(carry_a, carry_b)`.
///
/// # Safety
///
/// - For nonzero `len`, all four pointers cover `len` aligned initialized limbs
///   within `isize::MAX` bytes; destinations are writable and disjoint from each
///   other and from the opposite source (exact self-aliasing permitted).
/// - The executing CPU must support Power ISA 3.0 (`addex`).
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
    let chunks = len >> 2;
    let rem = len & 3;
    let carry_a: Limb;
    let carry_b: Limb;
    // SAFETY: `4 * chunks + rem == len` bounds all accesses. Every limb in a
    // 4-limb block is loaded before stores execute, preserving exact self-aliasing.
    // `addic` clears `XER[CA]` and `addo` clears `XER[OV]`; `CTR` preserves both.
    unsafe {
        asm!(
            "li {zero}, 0",
            "addic {t0}, {zero}, 0",                // XER[CA] = 0
            "addo {t1}, {zero}, {zero}",            // XER[OV] = 0
            "cmpldi {chunks}, 0",
            "beq 1f",
            "mtctr {chunks}",
            ".p2align 4",
            "2:",
            "ld {a0}, 0({da})",
            "ld {a1}, 8({da})",
            "ld {a2}, 16({da})",
            "ld {a3}, 24({da})",
            "ld {t0}, 0({sa})",
            "ld {t1}, 8({sa})",
            "ld {t2}, 16({sa})",
            "ld {t3}, 24({sa})",
            "adde {a0}, {a0}, {t0}",
            "adde {a1}, {a1}, {t1}",
            "adde {a2}, {a2}, {t2}",
            "adde {a3}, {a3}, {t3}",
            "ld {b0}, 0({db})",
            "ld {b1}, 8({db})",
            "ld {b2}, 16({db})",
            "ld {b3}, 24({db})",
            "ld {t0}, 0({sb})",
            "ld {t1}, 8({sb})",
            "ld {t2}, 16({sb})",
            "ld {t3}, 24({sb})",
            "addex {b0}, {b0}, {t0}, 0",
            "addex {b1}, {b1}, {t1}, 0",
            "addex {b2}, {b2}, {t2}, 0",
            "addex {b3}, {b3}, {t3}, 0",
            "std {a0}, 0({da})",
            "std {a1}, 8({da})",
            "std {a2}, 16({da})",
            "std {a3}, 24({da})",
            "std {b0}, 0({db})",
            "std {b1}, 8({db})",
            "std {b2}, 16({db})",
            "std {b3}, 24({db})",
            "addi {da}, {da}, 32",
            "addi {sa}, {sa}, 32",
            "addi {db}, {db}, 32",
            "addi {sb}, {sb}, 32",
            "bdnz 2b",

            "1:",
            "cmpldi {rem}, 0",
            "beq 3f",
            "mtctr {rem}",
            "4:",
            "ld {a0}, 0({da})",
            "ld {t0}, 0({sa})",
            "ld {b0}, 0({db})",
            "ld {t1}, 0({sb})",
            "adde {a0}, {a0}, {t0}",
            "addex {b0}, {b0}, {t1}, 0",
            "std {a0}, 0({da})",
            "std {b0}, 0({db})",
            "addi {da}, {da}, 8",
            "addi {sa}, {sa}, 8",
            "addi {db}, {db}, 8",
            "addi {sb}, {sb}, 8",
            "bdnz 4b",

            "3:",
            "addze {carry_a}, {zero}",
            "addex {carry_b}, {zero}, {zero}, 0",

            da = inout(reg_nonzero) dst_a => _,
            sa = inout(reg_nonzero) src_a => _,
            db = inout(reg_nonzero) dst_b => _,
            sb = inout(reg_nonzero) src_b => _,
            chunks = in(reg) chunks,
            rem = in(reg) rem,
            carry_a = out(reg) carry_a,
            carry_b = out(reg) carry_b,
            zero = out(reg) _,
            a0 = out(reg) _, a1 = out(reg) _, a2 = out(reg) _, a3 = out(reg) _,
            b0 = out(reg) _, b1 = out(reg) _, b2 = out(reg) _, b3 = out(reg) _,
            t0 = out(reg) _, t1 = out(reg) _, t2 = out(reg) _, t3 = out(reg) _,
            out("ctr") _,
            out("xer") _,
            out("cr0") _,
            options(nostack)
        );
    }
    (carry_a, carry_b)
}
