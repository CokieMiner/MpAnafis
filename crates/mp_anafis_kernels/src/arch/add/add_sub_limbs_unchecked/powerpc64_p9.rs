//! `PowerPC64` POWER9/POWER10 dual-carry simultaneous addition and subtraction kernel.
//!
//! Runs addition along `XER[OV]` (`addex`) and subtraction along `XER[CA]` (`subfe`)
//! in a single pass with zero carry-flag contention.

use core::arch::asm;

use core_anafis::Limb;

/// Replaces `(sum, difference)` with `(sum + difference, sum - difference)` over
/// `len` limbs and returns `(carry, borrow)`.
///
/// # Safety
///
/// - For nonzero `len`, `sum` and `difference` must cover `len` aligned,
///   initialized, writable disjoint limbs within `isize::MAX` bytes.
/// - The executing CPU must support Power ISA 3.0 (`addex`).
#[expect(
    clippy::inline_always,
    reason = "Inlining keeps the dual-carry butterfly at Toom and SSA callers"
)]
#[inline(always)]
pub unsafe fn add_sub_limbs_unchecked(
    sum: *mut Limb,
    difference: *mut Limb,
    len: usize,
) -> (Limb, Limb) {
    if len == 0 {
        return (0, 0);
    }
    let chunks = len >> 2;
    let rem = len & 3;
    let carry: Limb;
    let borrow: Limb;
    // SAFETY: `4 * chunks + rem == len` bounds every load and store inside the
    // disjoint writable spans. `addo` clears `XER[OV]` (carry = 0) and `subfc`
    // sets `XER[CA] = 1` (borrow = 0); `CTR` loops preserve both flags.
    unsafe {
        asm!(
            "li {zero}, 0",
            "addo {s0}, {zero}, {zero}",            // XER[OV] = 0 (add carry-in = 0)
            "subfc {d0}, {zero}, {zero}",           // XER[CA] = 1 (sub borrow-in = 0)
            "cmpldi {chunks}, 0",
            "beq 1f",
            "mtctr {chunks}",
            ".p2align 4",
            "2:",
            "ld {a0}, 0({sum})",
            "ld {a1}, 8({sum})",
            "ld {a2}, 16({sum})",
            "ld {a3}, 24({sum})",
            "ld {b0}, 0({diff})",
            "ld {b1}, 8({diff})",
            "ld {b2}, 16({diff})",
            "ld {b3}, 24({diff})",
            "addex {s0}, {a0}, {b0}, 0",
            "subfe {d0}, {b0}, {a0}",
            "addex {s1}, {a1}, {b1}, 0",
            "subfe {d1}, {b1}, {a1}",
            "addex {s2}, {a2}, {b2}, 0",
            "subfe {d2}, {b2}, {a2}",
            "addex {s3}, {a3}, {b3}, 0",
            "subfe {d3}, {b3}, {a3}",
            "std {s0}, 0({sum})",
            "std {s1}, 8({sum})",
            "std {s2}, 16({sum})",
            "std {s3}, 24({sum})",
            "std {d0}, 0({diff})",
            "std {d1}, 8({diff})",
            "std {d2}, 16({diff})",
            "std {d3}, 24({diff})",
            "addi {sum}, {sum}, 32",
            "addi {diff}, {diff}, 32",
            "bdnz 2b",

            "1:",
            "cmpldi {rem}, 0",
            "beq 3f",
            "mtctr {rem}",
            "4:",
            "ld {a0}, 0({sum})",
            "ld {b0}, 0({diff})",
            "addex {s0}, {a0}, {b0}, 0",
            "subfe {d0}, {b0}, {a0}",
            "std {s0}, 0({sum})",
            "std {d0}, 0({diff})",
            "addi {sum}, {sum}, 8",
            "addi {diff}, {diff}, 8",
            "bdnz 4b",

            "3:",
            "addex {carry}, {zero}, {zero}, 0",     // carry = XER[OV]
            "addze {borrow}, {zero}",               // borrow_n = XER[CA]
            "xori {borrow}, {borrow}, 1",           // borrow = 1 - XER[CA]

            sum = inout(reg_nonzero) sum => _,
            diff = inout(reg_nonzero) difference => _,
            chunks = in(reg) chunks,
            rem = in(reg) rem,
            carry = out(reg) carry,
            borrow = out(reg) borrow,
            zero = out(reg) _,
            a0 = out(reg) _, a1 = out(reg) _, a2 = out(reg) _, a3 = out(reg) _,
            b0 = out(reg) _, b1 = out(reg) _, b2 = out(reg) _, b3 = out(reg) _,
            s0 = out(reg) _, s1 = out(reg) _, s2 = out(reg) _, s3 = out(reg) _,
            d0 = out(reg) _, d1 = out(reg) _, d2 = out(reg) _, d3 = out(reg) _,
            out("ctr") _,
            out("xer") _,
            out("cr0") _,
            options(nostack)
        );
    }
    (carry, borrow)
}
